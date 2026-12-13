import argparse
import gc
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from threadpoolctl import threadpool_limits

from memesearch.ivf import IVFIndex, select_topk
from memesearch.metrics import latency_stats
from memesearch.retrieval import BM25, rrf
from run_search import fingerprint, load_jsonl, score_runs, write_json


def encode(model, texts, path, batch_size):
    start = time.perf_counter()
    cached = path.exists()
    metadata_path = path.with_suffix('.encoding.json')
    if not cached:
        shape = (len(texts), model.get_sentence_embedding_dimension())
        partial = path.with_suffix('.part.npy')
        progress = path.with_suffix('.progress')
        completed = int(progress.read_text()) if progress.exists() else 0
        vectors = np.lib.format.open_memmap(partial, mode='r+' if completed else 'w+', dtype='float32', shape=shape)
        for start_row in range(completed, len(texts), 8192):
            end = min(start_row + 8192, len(texts))
            block = model.encode(texts[start_row:end], batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True)
            vectors[start_row:end] = block
            vectors.flush()
            progress.write_text(str(end))
            print(f'encoded {path.stem}: {end}/{len(texts)}', flush=True)
        del vectors
        partial.replace(path)
        progress.unlink()
        write_json(metadata_path, {'device': str(model.device), 'torch': torch.__version__,
                                  'shape': shape, 'dtype': 'float32', 'resumed_rows': completed, 'first_encoding_seconds': time.perf_counter() - start})
    return np.load(path, mmap_mode='r'), {'seconds': time.perf_counter() - start, 'cached': cached,
                                           'original_encoding': json.loads(metadata_path.read_text())}


def benchmark(vectors, query_vectors, ivf, grid, repeats):
    exact = [select_topk(vectors @ q, 10)[0] for q in query_vectors]
    exact_times = []
    for _ in range(repeats):
        for q in query_vectors:
            start = time.perf_counter()
            select_topk(vectors @ q, 10)
            exact_times.append(time.perf_counter() - start)
    rows = []
    for nprobe in grid:
        recall, work, times = [], [], []
        for i, query in enumerate(query_vectors):
            found, _, count = ivf.search(query, 10, nprobe)
            recall.append(len(set(found) & set(exact[i])) / 10)
            work.append(count)
        for _ in range(repeats):
            for query in query_vectors:
                start = time.perf_counter()
                ivf.search(query, 10, nprobe)
                times.append(time.perf_counter() - start)
        rows.append({'nlist': len(ivf.centroids), 'nprobe': nprobe,
                     'ann_recall@10': float(np.mean(recall)), 'mean_scanned_vectors': float(np.mean(work)),
                     'mean_vector_scores': float(np.mean(work) + len(ivf.centroids)),
                     'index_bytes': ivf.nbytes, 'exact_bytes': vectors.nbytes,
                     'exact_mean_ms': float(np.mean(exact_times) * 1000),
                     'speedup_vs_exact': float(np.mean(exact_times) / np.mean(times)),
                     **latency_stats(times)})
    return rows


def run(args):
    config = json.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    docs = load_jsonl(args.data / 'corpus.jsonl')
    queries = load_jsonl(args.queries)
    torch.manual_seed(config['seed'])
    torch.set_num_threads(4)
    model = SentenceTransformer(str(args.model_path) if args.model_path else config['model'], revision=config['model_revision'], device=args.device)
    model.max_seq_length = config['max_seq_length']
    model.encode(['warm up'], normalize_embeddings=True)
    key = hashlib.sha256((fingerprint(args.data / 'corpus.jsonl') + fingerprint(args.queries)
                          + config['model'] + config['model_revision'] + str(config['max_seq_length']) + 'full-v2').encode()).hexdigest()[:16]
    cache = args.data / 'embeddings' / key
    cache.mkdir(parents=True, exist_ok=True)
    qvectors, qbuild = encode(model, [q['query'] for q in queries], cache / 'queries.npy', config['batch_size'])
    encoder_times = []
    for q in queries:
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        start = time.perf_counter()
        model.encode(q['query'], normalize_embeddings=True)
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        encoder_times.append(time.perf_counter() - start)
    vectors = {}
    build = {'queries': qbuild}
    for mode in ['template', 'caption']:
        texts = [d['text'] if mode == 'caption' else d['template_name'] + ' | ' + d['text'] for d in docs]
        vectors[mode], build[mode] = encode(model, texts, cache / f'{mode}.npy', config['batch_size'])
    dev = np.array([i for i, q in enumerate(queries) if q['split'] == 'dev'])
    sweep = []
    candidates = config['nlist_grid'] if args.tune else [config['selected_nlist']]
    for nlist in candidates:
        folder = cache / f'ivf_template_{nlist}'
        start = time.perf_counter()
        if folder.exists():
            ivf = IVFIndex.load(folder)
        else:
            ivf = IVFIndex(vectors['template'], nlist=nlist, seed=config['seed'], train_size=config['train_size'])
            ivf.save(folder)
        seconds = time.perf_counter() - start
        grid = sorted(set([p for p in config['nprobe_grid'] if p <= nlist] + [nlist])) if args.tune else [config['selected_nprobe']]
        rows = benchmark(vectors['template'], qvectors[dev], ivf, grid, config['benchmark_repeats'])
        for row in rows:
            row['build_or_load_seconds'] = seconds
        sweep.extend(rows)
        write_json(args.out / 'ivf_dev.json', sweep)
        print(json.dumps({'ivf_nlist': nlist, 'best_recall_at_half': [r for r in rows if r['nprobe'] == nlist // 2]}), flush=True)
        del ivf
        gc.collect()
    eligible = [row for row in sweep if row['ann_recall@10'] >= 0.95]
    selected = min(eligible, key=lambda row: row['mean_ms']) if args.tune else sweep[0]
    config['selected_nlist'] = selected['nlist']
    config['selected_nprobe'] = selected['nprobe']
    config['nprobe_selection'] = 'dev-only latency selection among recall@10 >= 0.95 candidates' if args.tune else 'frozen parameters from dev tuning; this run does not select parameters'
    ivf = IVFIndex.load(cache / f"ivf_template_{selected['nlist']}")
    caption_folder = cache / f"ivf_caption_{selected['nlist']}"
    if caption_folder.exists():
        cap_ivf = IVFIndex.load(caption_folder)
    else:
        cap_ivf = IVFIndex(vectors['caption'], nlist=selected['nlist'], seed=config['seed'], train_size=config['train_size'])
        cap_ivf.save(caption_folder)
    start = time.perf_counter()
    sparse_index = BM25([d['template_name'] + ' | ' + d['text'] for d in docs], config['bm25_k1'], config['bm25_b'])
    caption_index = BM25([d['text'] for d in docs], config['bm25_k1'], config['bm25_b'])
    build['bm25_seconds'] = time.perf_counter() - start
    names = ['baseline', 'neural', 'hybrid', 'final', 'ablation_caption_only', 'ablation_no_bm25']
    runs = {name: {} for name in names}
    timings = {name: [] for name in names}
    ann_test = []
    depth = config['ranking_depth']
    for qi, query in enumerate(queries):
        qid = query['qid']
        vector = qvectors[qi]
        start = time.perf_counter()
        sparse, _ = select_topk(sparse_index.score(query['query']), depth)
        sparse_time = time.perf_counter() - start
        start = time.perf_counter()
        dense, _ = select_topk(vectors['template'] @ vector, depth)
        dense_time = time.perf_counter() - start
        start = time.perf_counter()
        approximate, _, work = ivf.search(vector, depth, config['selected_nprobe'])
        approximate_time = time.perf_counter() - start
        start = time.perf_counter()
        hybrid, _ = rrf([sparse, dense], k=depth, c=config['rrf_c'])
        hybrid_time = sparse_time + dense_time + time.perf_counter() - start
        start = time.perf_counter()
        final, _ = rrf([sparse, approximate], k=depth, c=config['rrf_c'])
        final_time = sparse_time + approximate_time + time.perf_counter() - start
        start = time.perf_counter()
        cap_sparse, _ = select_topk(caption_index.score(query['query']), depth)
        cap_dense, _, _ = cap_ivf.search(vector, depth, config['selected_nprobe'])
        cap_final, _ = rrf([cap_sparse, cap_dense], k=depth, c=config['rrf_c'])
        cap_time = time.perf_counter() - start
        for name, ranked, elapsed in zip(names, [sparse, dense, hybrid, final, cap_final, approximate],
                                         [sparse_time, dense_time, hybrid_time, final_time, cap_time, approximate_time]):
            runs[name][qid] = [docs[int(i)]['id'] for i in ranked]
            timings[name].append(elapsed)
        if query['split'] == 'test':
            ann_test.append({'qid': qid, 'recall@10': len(set(dense[:10]) & set(approximate[:10])) / 10,
                             'scanned_vectors': work, 'vector_scores_including_centroids': work + selected['nlist']})
    lookup = {d['id']: d for d in docs}
    rng = np.random.default_rng(config['seed'])
    pool = []
    for query in queries:
        qid = query['qid']
        ids = sorted(set(doc for run in runs.values() for doc in run[qid][:10]))
        rng.shuffle(ids)
        for doc in ids:
            pool.append({'qid': qid, 'split': query['split'], 'query': query['query'], **lookup[doc], 'grade': None})
    (args.out / 'pool.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in pool))
    (args.out / 'runs.json.gz').write_bytes(gzip.compress(json.dumps(runs, separators=(',', ':')).encode(), mtime=0))
    write_json(args.out / 'ivf_test.json', ann_test)
    write_json(args.out / 'latency.json', {'retrieval_without_encoder': {name: latency_stats(t) for name, t in timings.items()},
                                         'encoder': latency_stats(encoder_times), 'benchmark_repeats': config['benchmark_repeats'],
                                         'note': 'all vector search on CPU with four BLAS threads; query/document encoding uses specified device; quality runs top1000; separate IVF benchmark top10'})
    write_json(args.out / 'manifest.json', {'config': config, 'corpus': json.loads((args.data / 'corpus_manifest.json').read_text()),
         'queries_sha256': fingerprint(args.queries), 'config_file_sha256': fingerprint(args.config),
         'hardware': {'platform': platform.platform(), 'cpu': platform.processor(), 'logical_cores': os.cpu_count(),
                      'device': args.device, 'gpu': torch.cuda.get_device_name(0) if args.device.startswith('cuda') else None},
         'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'scikit-learn', 'torch', 'sentence-transformers', 'transformers']},
         'build': build, 'embedding_cache': key, 'selected_ivf': selected,
         'evaluation': 'all systems top1000; AP@1000/MRR@1000; graded pooled judgments; unjudged treated as 0',
         'code_sha256': {str(p): fingerprint(p) for p in sorted(Path('src/memesearch').glob('*.py')) + sorted(Path('scripts').glob('*.py'))},
         'status': 'rankings complete; full-corpus pool needs fresh relevance judgments'})
    print(json.dumps({'documents': len(docs), 'pool_pairs': len(pool), 'selected_ivf': selected}), flush=True)
    if args.qrels:
        score_runs(args.out, queries, args.qrels, config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/full.json'))
    parser.add_argument('--data', type=Path, default=Path('data/full'))
    parser.add_argument('--queries', type=Path, default=Path('eval/search_queries.jsonl'))
    parser.add_argument('--out', type=Path, default=Path('experiments/2026-12-11_full'))
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--qrels', type=Path)
    parser.add_argument('--tune', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args)
