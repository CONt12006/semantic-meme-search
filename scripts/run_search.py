import argparse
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

from memesearch.metrics import evaluate, latency_stats, load_qrels, paired_randomization
from memesearch.retrieval import BM25, Exact, IVF, rrf


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(model, texts, path, batch_size):
    if path.exists():
        return np.load(path), 0.0, True
    start = time.perf_counter()
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True).astype('float32')
    np.save(path, vectors)
    return vectors, time.perf_counter() - start, False


def score_runs(out, queries, qrels_path, config):
    runs = json.loads(gzip.decompress((out / 'runs.json.gz').read_bytes()))
    qrels = load_qrels(qrels_path)
    reports = {}
    per_query = {}
    for split in ['dev', 'test']:
        rel = {q['qid']: qrels[q['qid']] for q in queries if q['split'] == split}
        reports[split] = {name: evaluate(run, rel, ks=(10,)) for name, run in runs.items()}
        per_query[split] = {name: evaluate(run, rel, ks=(10,), per_query=True) for name, run in runs.items()}
    qids = list(per_query['test']['baseline'])
    significance = paired_randomization(
        [per_query['test']['baseline'][q]['ndcg@10'] for q in qids],
        [per_query['test']['final'][q]['ndcg@10'] for q in qids],
        seed=config['seed'], permutations=config['permutations'])
    significance['alpha'] = config['alpha']
    significance['metric'] = 'ndcg@10'
    write_json(out / 'metrics.json', reports)
    write_json(out / 'per_query.json', per_query)
    write_json(out / 'significance.json', significance)
    manifest = json.loads((out / 'manifest.json').read_text())
    manifest['qrels_sha256'] = fingerprint(qrels_path)
    manifest['status'] = 'evaluated with supplied pooled qrels'
    manifest['qrels_path'] = str(qrels_path)
    manifest['retrieval_code_sha256'] = manifest.get('retrieval_code_sha256', manifest.get('code_sha256', {}))
    manifest['code_sha256'] = {str(p): fingerprint(p) for p in sorted(Path('src/memesearch').glob('*.py')) + sorted(Path('scripts').glob('*.py'))}
    manifest['evaluation_code_sha256'] = manifest['code_sha256']
    write_json(out / 'manifest.json', manifest)
    depth = f"@{config['ranking_depth']}" if 'ranking_depth' in config else ''
    lines = [f'| метод | nDCG@10 | MAP{depth} | MRR{depth} |', '| --- | --- | --- | --- |']
    for name, row in reports['test'].items():
        lines.append(f"| {name} | {row['ndcg@10']:.4f} | {row['map']:.4f} | {row['mrr']:.4f} |")
    (out / 'table.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f"delta nDCG@10 = {significance['delta']:.4f}, p = {significance['p_value']:.6f}")


def run(args):
    config = json.loads(args.config.read_text())
    docs = load_jsonl(args.data / 'corpus.jsonl')
    queries = load_jsonl(args.queries)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config['seed'])
    torch.set_num_threads(4)
    np.random.seed(config['seed'])
    model = SentenceTransformer(config['model'], revision=config['model_revision'], device=args.device)
    model.max_seq_length = config['max_seq_length']
    model.encode(['warm up'], normalize_embeddings=True)
    cache_key = hashlib.sha256((fingerprint(args.data / 'corpus.jsonl') + fingerprint(args.queries)
                               + config['model'] + config['model_revision']
                               + str(config['max_seq_length'])).encode()).hexdigest()[:16]
    cache = args.data / 'embeddings' / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    query_vectors, query_seconds, query_cached = encode(model, [q['query'] for q in queries],
                                                       cache / 'queries.npy', config['batch_size'])
    encoder_times = []
    for q in queries:
        start = time.perf_counter()
        model.encode([q['query']], normalize_embeddings=True)
        encoder_times.append(time.perf_counter() - start)
    build = {'query_encoding_seconds': query_seconds, 'query_embeddings_cached': query_cached,
             'query_encoding_latency': latency_stats(encoder_times)}
    embeddings = {}
    indexes = {}
    for mode in ['caption', 'template']:
        texts = [d['text'] if mode == 'caption' else d['template_name'] + ' | ' + d['text'] for d in docs]
        vectors, seconds, cached = encode(model, texts, cache / f'{mode}.npy', config['batch_size'])
        embeddings[mode] = vectors
        start = time.perf_counter()
        bm25 = BM25(texts, k1=config['bm25_k1'], b=config['bm25_b'])
        bm_seconds = time.perf_counter() - start
        start = time.perf_counter()
        ivf = IVF(vectors, nlist=config['nlist'], seed=config['seed'])
        ivf_seconds = time.perf_counter() - start
        indexes[mode] = (bm25, Exact(vectors), ivf)
        np.savez(cache / f'ivf_{mode}.npz', centroids=ivf.centroids, **{f'cell_{i}': ids for i, ids in enumerate(ivf.lists)})
        build[mode] = {'encoding_seconds': seconds, 'embeddings_cached': cached,
                       'bm25_seconds': bm_seconds, 'ivf_seconds': ivf_seconds,
                       'bm25_array_bytes': bm25.nbytes, 'exact_bytes': vectors.nbytes,
                       'ivf_bytes': ivf.nbytes, 'dimension': vectors.shape[1]}
    dev = [i for i, q in enumerate(queries) if q['split'] == 'dev']
    exact, ivf = indexes['template'][1:]
    exact_dev = {i: exact.search(query_vectors[i], 10)[0] for i in dev}
    sweep = []
    for nprobe in config['nprobe_grid']:
        recalls, work, times = [], [], []
        for i in dev:
            start = time.perf_counter()
            ids, _, count = ivf.search(query_vectors[i], 10, nprobe=nprobe)
            times.append(time.perf_counter() - start)
            recalls.append(len(set(ids) & set(exact_dev[i])) / 10)
            work.append(count)
        sweep.append({'nprobe': nprobe, 'ann_recall@10': float(np.mean(recalls)),
                      'mean_scanned_vectors': float(np.mean(work)),
                      'mean_vector_scores_including_centroids': float(np.mean(work) + config['nlist']),
                      'index_bytes': ivf.nbytes, **latency_stats(times)})
    selected = next(row['nprobe'] for row in sweep if row['ann_recall@10'] >= 0.95)
    config['selected_nprobe'] = selected
    config['nprobe_selection'] = 'smallest nprobe with dev ANN recall@10 >= 0.95; no relevance labels used'
    names = ['baseline', 'neural', 'hybrid', 'final', 'ablation_caption_only', 'ablation_no_bm25']
    runs = {name: {} for name in names}
    timings = {name: [] for name in names}
    ann_test = []
    for qi, query in enumerate(queries):
        qid = query['qid']
        vector = query_vectors[qi]
        bm25, exact, ivf = indexes['template']
        start = time.perf_counter()
        sparse, _ = bm25.search(query['query'], len(docs))
        sparse_time = time.perf_counter() - start
        start = time.perf_counter()
        dense, _ = exact.search(vector, len(docs))
        dense_time = time.perf_counter() - start
        start = time.perf_counter()
        approximate, _, work = ivf.search(vector, len(docs), nprobe=selected)
        ivf_time = time.perf_counter() - start
        start = time.perf_counter()
        hybrid, _ = rrf([sparse[:config['fusion_depth']], dense[:config['fusion_depth']]], k=len(docs), c=config['rrf_c'])
        hybrid_time = sparse_time + dense_time + time.perf_counter() - start
        start = time.perf_counter()
        final, _ = rrf([sparse[:config['fusion_depth']], approximate[:config['fusion_depth']]], k=len(docs), c=config['rrf_c'])
        final_time = sparse_time + ivf_time + time.perf_counter() - start
        cap_bm, _, cap_ivf = indexes['caption']
        start = time.perf_counter()
        cap_sparse, _ = cap_bm.search(query['query'], len(docs))
        cap_dense, _, _ = cap_ivf.search(vector, len(docs), nprobe=selected)
        cap_final, _ = rrf([cap_sparse[:config['fusion_depth']], cap_dense[:config['fusion_depth']]], k=len(docs), c=config['rrf_c'])
        cap_time = time.perf_counter() - start
        rankings = [sparse, dense, hybrid, final, cap_final, approximate[:config['fusion_depth']]]
        seconds = [sparse_time, dense_time, hybrid_time, final_time, cap_time, ivf_time]
        for name, ranked, elapsed in zip(names, rankings, seconds):
            runs[name][qid] = [docs[int(i)]['id'] for i in ranked]
            timings[name].append(elapsed)
        if query['split'] == 'test':
            ann_test.append({'qid': qid, 'recall@10': len(set(dense[:10]) & set(approximate[:10])) / 10,
                             'scanned_vectors': work, 'vector_scores_including_centroids': work + config['nlist']})
    pool = []
    lookup = {d['id']: d for d in docs}
    rng = np.random.default_rng(config['seed'])
    for query in queries:
        qid = query['qid']
        ids = sorted(set(doc for run in runs.values() for doc in run[qid][:10]))
        rng.shuffle(ids)
        for doc_id in ids:
            pool.append({'qid': qid, 'split': query['split'], 'query': query['query'],
                         **lookup[doc_id], 'grade': None})
    (out / 'pool.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in pool))
    (out / 'runs.json.gz').write_bytes(gzip.compress(json.dumps(runs, separators=(',', ':')).encode(), mtime=0))
    write_json(out / 'ivf_dev.json', sweep)
    write_json(out / 'ivf_test.json', ann_test)
    write_json(out / 'latency.json', {'retrieval_without_encoder': {name: latency_stats(times) for name, times in timings.items()},
                                     'encoder': latency_stats(encoder_times), 'warmup': 1, 'repetitions': 1,
                                     'note': 'batched embeddings precomputed; retrieval includes sorting, excludes model and file loading; timings over all 40 queries'})
    write_json(out / 'manifest.json', {'config': config, 'corpus': json.loads((args.data / 'corpus_manifest.json').read_text()),
                                     'queries_sha256': fingerprint(args.queries), 'config_file_sha256': fingerprint(args.config),
                                     'hardware': {'platform': platform.platform(), 'cpu': platform.processor(),
                                                  'logical_cores': os.cpu_count(), 'device': args.device,
                                                  'gpu': torch.cuda.get_device_name(0) if args.device.startswith('cuda') else None},
                                     'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'scikit-learn', 'torch', 'sentence-transformers', 'transformers']},
                                     'build': build, 'embedding_cache': cache_key,
                                     'evaluation': 'AP over complete returned rankings; unjudged treated as 0; positive=grade>0; hybrid RRF only on top1000, unreturned positives contribute 0',
                                     'status': 'rankings ready; relevance metrics require pooled qrels'})
    print(json.dumps({'documents': len(docs), 'queries': len(queries), 'pool_pairs': len(pool), 'selected_nprobe': selected}))
    if args.qrels:
        score_runs(out, queries, args.qrels, config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data/mvp'))
    parser.add_argument('--queries', type=Path, default=Path('eval/search_queries.jsonl'))
    parser.add_argument('--config', type=Path, default=Path('configs/mvp.json'))
    parser.add_argument('--out', type=Path, default=Path('experiments/2026-12-11_mvp'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--qrels', type=Path)
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.score_only:
            score_runs(args.out, load_jsonl(args.queries), args.qrels, json.loads((args.out / 'manifest.json').read_text())['config'])
        else:
            run(args)
