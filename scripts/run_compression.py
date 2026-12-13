"""Compression study for the dense part of the search: PCA, int8 vectors and an int8 query encoder.

Uses the same corpus, query set, model and embedding cache as scripts/run_full.py.
Every variant is compared with exact fp32 search on the same queries.
"""
import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from threadpoolctl import threadpool_limits

from memesearch.compress import PCA, Int8, IVFInt8
from memesearch.ivf import IVFIndex, select_topk
from memesearch.metrics import evaluate, latency_stats, load_qrels, paired_randomization
from run_full import encode
from run_search import fingerprint, load_jsonl, write_json


def model_bytes(module):
    buffer = io.BytesIO()
    torch.save(module.state_dict(), buffer)
    return buffer.getbuffer().nbytes


def query_latency(model, queries, repeats):
    times = []
    for _ in range(repeats):
        for text in queries:
            start = time.perf_counter()
            model.encode(text, normalize_embeddings=True)
            times.append(time.perf_counter() - start)
    return times


def rank(search, query_vectors, depth):
    return [search(q, depth) for q in query_vectors]


def search_latency(search, query_vectors, repeats):
    times = []
    for _ in range(repeats):
        for q in query_vectors:
            start = time.perf_counter()
            search(q, 10)
            times.append(time.perf_counter() - start)
    return times


def scan(score_fn):
    return lambda q, k: select_topk(score_fn(q), k)[0]


def overlap(found, reference, k):
    return float(np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(found, reference)]))


def run(args):
    study = json.loads(args.config.read_text())
    config = json.loads(Path(study['base_config']).read_text())
    torch.manual_seed(config['seed'])
    torch.set_num_threads(study['threads'])
    args.out.mkdir(parents=True, exist_ok=True)
    docs = load_jsonl(args.data / 'corpus.jsonl')
    queries = load_jsonl(args.queries)
    qrels_path = Path(study['qrels'])
    qrels = load_qrels(qrels_path)
    texts = [q['query'] for q in queries]
    qids = [q['qid'] for q in queries]
    depth = config['ranking_depth']

    model = SentenceTransformer(config['model'], revision=config['model_revision'], device='cpu')
    model.max_seq_length = config['max_seq_length']
    model.encode(['warm up'], normalize_embeddings=True)
    key = hashlib.sha256((fingerprint(args.data / 'corpus.jsonl') + fingerprint(args.queries) + config['model']
                          + config['model_revision'] + str(config['max_seq_length']) + 'full-v2').encode()).hexdigest()[:16]
    cache = args.data / 'embeddings' / key
    cache.mkdir(parents=True, exist_ok=True)
    qvec, _ = encode(model, texts, cache / 'queries.npy', config['batch_size'])
    vectors, _ = encode(model, [d['template_name'] + ' | ' + d['text'] for d in docs], cache / 'template.npy', config['batch_size'])
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    qvec = np.ascontiguousarray(qvec, dtype=np.float32)

    # int8 query encoder: dynamic quantization of every Linear layer
    quantized = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    qvec_int8 = quantized.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    encoder = {
        'fp32': {'bytes': model_bytes(model), **latency_stats(query_latency(model, texts, study['latency_repeats']))},
        'int8': {'bytes': model_bytes(quantized), **latency_stats(query_latency(quantized, texts, study['latency_repeats']))},
        'query_cosine_fp32_vs_int8': latency_free_stats(np.sum(qvec * qvec_int8, axis=1)),
    }
    del quantized

    # vector variants; PCA is fitted on a document sample only, never on queries
    rng = np.random.default_rng(config['seed'])
    sample = vectors[rng.choice(len(vectors), study['pca_train_size'], replace=False)]
    variants = {}
    build = {}

    def add(name, score_fn, nbytes, query_map, seconds, info=None):
        variants[name] = {'search': score_fn if info and info.get('ivf') else scan(score_fn), 'bytes': int(nbytes), 'query_map': query_map}
        build[name] = {'seconds': seconds, **(info or {})}

    add('fp32', lambda q: vectors @ q, vectors.nbytes, lambda q: q, 0.0, {'dim': vectors.shape[1]})
    start = time.perf_counter()
    half = vectors.astype(np.float16)
    add('fp16', lambda q: block_scores(half, q), half.nbytes, lambda q: q, time.perf_counter() - start, {'dim': vectors.shape[1]})
    start = time.perf_counter()
    full_int8 = Int8(vectors)
    add('int8', full_int8.scores, full_int8.nbytes, lambda q: q, time.perf_counter() - start, {'dim': vectors.shape[1]})
    for dim in study['pca_dims']:
        start = time.perf_counter()
        pca = PCA(sample, dim)
        projected = pca.transform(vectors)
        seconds = time.perf_counter() - start
        mapper = (lambda p: (lambda q: p.transform(q)[0]))(pca)
        info = {'dim': dim, 'explained_variance_ratio': pca.explained_variance_ratio}
        add(f'pca{dim}', (lambda m: (lambda q: m @ q))(projected), projected.nbytes + pca.nbytes, mapper, seconds, info)
        if f'pca{dim}' in study['int8_on']:
            start = time.perf_counter()
            codes = Int8(projected)
            add(f'pca{dim}_int8', codes.scores, codes.nbytes + pca.nbytes, mapper, seconds + time.perf_counter() - start, info)

    # the selected IVF configuration of the full run, with fp32 and with int8 cell vectors
    nlist, nprobe = config['selected_nlist'], config['selected_nprobe']
    folder = cache / f'ivf_template_{nlist}'
    start = time.perf_counter()
    if folder.exists():
        ivf = IVFIndex.load(folder)
    else:
        ivf = IVFIndex(vectors, nlist=nlist, seed=config['seed'], train_size=config['train_size'])
        ivf.save(folder)
    ivf_seconds = time.perf_counter() - start
    info = {'ivf': True, 'nlist': nlist, 'nprobe': nprobe, 'dim': vectors.shape[1]}
    add('ivf', lambda q, k: ivf.search(q, k, nprobe)[0], ivf.nbytes, lambda q: q, ivf_seconds, info)
    start = time.perf_counter()
    ivf8 = IVFInt8(ivf)
    add('ivf_int8', lambda q, k: ivf8.search(q, k, nprobe)[0], ivf8.nbytes, lambda q: q, time.perf_counter() - start, info)

    runs, latency, ann = {}, {}, {}
    reference = None
    for name, v in variants.items():
        mapped = np.stack([v['query_map'](q) for q in qvec])
        ranked = rank(v['search'], mapped, depth)
        if name == 'fp32':
            reference = ranked
        runs[name] = {qid: [docs[int(i)]['id'] for i in r] for qid, r in zip(qids, ranked)}
        ann[name] = ranked
        latency[name] = latency_stats(search_latency(v['search'], mapped, study['latency_repeats']))
        print(f"{name}: {v['bytes'] / 2**20:.1f} MiB, p50 {latency[name]['p50_ms']:.1f} ms", flush=True)

    # dev-only selection, frozen before looking at test
    dev = [i for i, q in enumerate(queries) if q['split'] == 'dev']
    dev_rel = {qids[i]: qrels[qids[i]] for i in dev}
    dev_ndcg = {name: evaluate(run, dev_rel, ks=(10,))['ndcg@10'] for name, run in runs.items()}
    dev_recall = {name: overlap([ann[name][i] for i in dev], [reference[i] for i in dev], 10) for name in runs}
    eligible = [n for n in variants if n != 'fp32' and dev_recall[n] >= study['min_recall@10']
                and dev_ndcg['fp32'] - dev_ndcg[n] <= study['max_ndcg_drop']]
    selected = min(eligible, key=lambda n: variants[n]['bytes']) if eligible else 'fp32'
    write_json(args.out / 'selection.json', {'rule': study['selection_rule'], 'dev_ndcg@10': dev_ndcg,
                                             'dev_ann_recall@10': dev_recall, 'eligible': eligible, 'selected': selected})

    # the int8 query encoder on top of fp32 vectors and on top of the selected variant
    for name, base in [('encoder_int8', 'fp32'), (f'{selected}+encoder_int8', selected)]:
        v = variants[base]
        mapped = np.stack([v['query_map'](q) for q in qvec_int8])
        ranked = rank(v['search'], mapped, depth)
        runs[name] = {qid: [docs[int(i)]['id'] for i in r] for qid, r in zip(qids, ranked)}
        ann[name] = ranked
        variants[name] = {'bytes': v['bytes']}
        latency[name] = latency[base]

    report, per_query = {}, {}
    for split in ['dev', 'test']:
        idx = [i for i, q in enumerate(queries) if q['split'] == split]
        rel = {qids[i]: qrels[qids[i]] for i in idx}
        per_query[split] = {name: evaluate(run, rel, ks=(10,), per_query=True) for name, run in runs.items()}
        report[split] = {}
        for name, run in runs.items():
            row = evaluate(run, rel, ks=(10,))
            row['ann_recall@10'] = overlap([ann[name][i] for i in idx], [reference[i] for i in idx], 10)
            row['ann_recall@100'] = overlap([ann[name][i] for i in idx], [reference[i] for i in idx], 100)
            row['judged@10'] = float(np.mean([sum(d in qrels[qids[i]] for d in run[qids[i]][:10]) / 10 for i in idx]))
            report[split][name] = row
    test_ids = [q['qid'] for q in queries if q['split'] == 'test']
    significance = {name: paired_randomization([per_query['test']['fp32'][q]['ndcg@10'] for q in test_ids],
                                               [per_query['test'][name][q]['ndcg@10'] for q in test_ids],
                                               seed=config['seed'], permutations=config['permutations'])
                    for name in runs if name != 'fp32'}

    lines = ['| вариант | индекс, МиБ | сжатие | nDCG@10 test | Δ к fp32 | p | ANN recall@10 | judged@10 | p50 поиска, мс |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for name in runs:
        row = report['test'][name]
        size = variants[name]['bytes']
        sig = significance.get(name)
        lines.append(f"| {name} | {size / 2**20:.0f} | {vectors.nbytes / size:.1f}× | {row['ndcg@10']:.4f} | "
                     f"{'—' if sig is None else f'{sig['delta']:+.4f}'} | {'—' if sig is None else f'{sig['p_value']:.3f}'} | "
                     f"{row['ann_recall@10']:.3f} | {row['judged@10']:.2f} | {latency[name]['p50_ms']:.1f} |")
    lines += ['', '| энкодер запроса | размер, МиБ | p50, мс | p95, мс |', '| --- | --- | --- | --- |']
    for name in ['fp32', 'int8']:
        e = encoder[name]
        lines.append(f"| {name} | {e['bytes'] / 2**20:.1f} | {e['p50_ms']:.1f} | {e['p95_ms']:.1f} |")
    (args.out / 'table.md').write_text('\n'.join(lines) + '\n')

    write_json(args.out / 'metrics.json', report)
    write_json(args.out / 'per_query.json', per_query)
    write_json(args.out / 'significance.json', significance)
    write_json(args.out / 'latency.json', {'vector_search_top10': latency, 'encoder': encoder,
                                         'note': f"CPU, {study['threads']} threads; vector search excludes query encoding; "
                                                 f"{study['latency_repeats']} repeats over 40 queries"})
    (args.out / 'runs.json.gz').write_bytes(gzip.compress(json.dumps(runs, separators=(',', ':')).encode(), mtime=0))
    write_json(args.out / 'manifest.json', {
        'study': study, 'config': config, 'corpus': json.loads((args.data / 'corpus_manifest.json').read_text()),
        'embedding_cache': key, 'queries_sha256': fingerprint(args.queries), 'qrels_sha256': fingerprint(qrels_path),
        'config_file_sha256': fingerprint(args.config), 'build': build,
        'index_bytes': {name: v['bytes'] for name, v in variants.items()},
        'hardware': {'platform': platform.platform(), 'cpu': platform.processor(), 'logical_cores': os.cpu_count(), 'device': 'cpu'},
        'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'torch', 'sentence-transformers', 'transformers']},
        'evaluation': 'dense-only rankings top1000; graded pooled judgments from the extra study; unjudged treated as 0',
        'code_sha256': {str(p): fingerprint(p) for p in [Path('src/memesearch/compress.py'), Path('scripts/run_compression.py')]}})
    print('\n'.join(lines))


def block_scores(matrix, query, block=65536):
    q = np.asarray(query, dtype=np.float32)
    out = np.empty(len(matrix), dtype=np.float32)
    for start in range(0, len(matrix), block):
        out[start:start + block] = matrix[start:start + block].astype(np.float32) @ q
    return out


def latency_free_stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {'mean': float(values.mean()), 'min': float(values.min())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/compression.json'))
    parser.add_argument('--data', type=Path, default=Path('data/full'))
    parser.add_argument('--queries', type=Path, default=Path('eval/search_queries.jsonl'))
    parser.add_argument('--out', type=Path, default=Path('experiments/2026-12-14_compression'))
    args = parser.parse_args()
    with threadpool_limits(limits=json.loads(args.config.read_text())['threads']):
        run(args)
