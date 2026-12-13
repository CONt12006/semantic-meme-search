import argparse
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from memesearch.ivf import IVFIndex, select_topk
from memesearch.metrics import latency_stats
from memesearch.retrieval import Exact, IVF


def measure(search, queries, exact, repeats=5):
    recalls, times = [], []
    for i, query in enumerate(queries):
        ids = search(query)
        recalls.append(len(set(ids) & set(exact[i])) / 10)
    for _ in range(repeats):
        for query in queries:
            start = time.perf_counter()
            search(query)
            times.append(time.perf_counter() - start)
    return {'ann_recall@10': float(np.mean(recalls)), **latency_stats(times)}


def run(args):
    manifest = json.loads((args.experiment / 'manifest.json').read_text())
    cache = args.data / 'embeddings' / manifest['embedding_cache']
    vectors = np.load(cache / 'template.npy')
    queries = np.load(cache / 'queries.npy')[:20]
    exact = [select_topk(vectors @ q, 10)[0] for q in queries]
    stored = np.load(cache / 'ivf_template.npz')
    old = IVF.__new__(IVF)
    old.vectors = vectors
    old.centroids = stored['centroids']
    old.lists = [stored[f'cell_{i}'] for i in range(len(old.centroids))]
    ids = np.concatenate(old.lists)
    packed = vectors[ids]
    offsets = np.concatenate([[0], np.cumsum([len(x) for x in old.lists])])

    def same_partition_search(query, nprobe):
        cells = np.argsort(((old.centroids - query) ** 2).sum(axis=1), kind='stable')[:nprobe]
        scores, found = [], []
        for cell in cells:
            start, end = offsets[cell:cell + 2]
            scores.append(packed[start:end] @ query)
            found.append(ids[start:end])
        return select_topk(np.concatenate(scores), 10, np.concatenate(found))[0]

    result = {'documents': len(vectors), 'repeats': 5, 'queries': '20 dev only', 'threads': 4, 'rows': []}
    for name, search in [('exact_full_sort', lambda q: Exact(vectors).search(q, 10)[0]),
                          ('exact_partial_topk', lambda q: select_topk(vectors @ q, 10)[0])]:
        result['rows'].append({'method': name, **measure(search, queries, exact)})
    for nprobe in [16, 32, 64, 128]:
        for name, search in [('legacy_copy_full_sort', lambda q: old.search(q, 10, nprobe)[0]),
                             ('same_partition_contiguous_partial_topk', lambda q: same_partition_search(q, nprobe))]:
            result['rows'].append({'method': name, 'nlist': 128, 'nprobe': nprobe, **measure(search, queries, exact)})
    for nlist in [128, 512]:
        new = IVFIndex(vectors, nlist=nlist)
        for nprobe in [nlist // 8, nlist // 4, nlist // 2, nlist]:
            result['rows'].append({'method': 'cosine_contiguous_partial_topk', 'nlist': nlist, 'nprobe': nprobe,
                                   **measure(lambda q: new.search(q, 10, nprobe)[0], queries, exact)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    for row in result['rows']:
        print(row['method'], row.get('nlist'), row.get('nprobe'), round(row['ann_recall@10'], 3), round(row['mean_ms'], 3))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path('data/mvp'))
    p.add_argument('--experiment', type=Path, default=Path('experiments/2026-12-11_mvp'))
    p.add_argument('--out', type=Path, default=Path('experiments/2026-12-11_ivf_diagnosis/diagnosis.json'))
    with threadpool_limits(limits=4):
        run(p.parse_args())
