import argparse
import gzip
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from threadpoolctl import threadpool_limits

from memesearch.extra import linear_fusion, rerank, weighted_rrf
from memesearch.retrieval import BM25
from run_search import fingerprint, load_jsonl, write_json


def cross_scores(model, tokenizer, query, texts, batch_size, max_length):
    values = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            part = texts[start:start+batch_size]
            tokens = tokenizer([query] * len(part), part, padding=True, truncation=True,
                               max_length=max_length, return_tensors='pt').to(model.device)
            values.extend(model(**tokens).logits[:, 0].float().cpu().tolist())
    return values


def main(args):
    config = json.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    docs = load_jsonl(args.data / 'corpus.jsonl')
    queries = load_jsonl(args.queries)
    index = {d['id']: i for i, d in enumerate(docs)}
    lookup = {d['id']: d for d in docs}
    base = json.loads(gzip.decompress((args.base / 'runs.json.gz').read_bytes()))
    meta = json.loads((args.base / 'manifest.json').read_text())
    cache = args.data / 'embeddings' / meta['embedding_cache']
    vectors = np.load(cache / 'template.npy', mmap_mode='r')
    qvectors = np.load(cache / 'queries.npy')
    bm25 = BM25([d['template_name'] + ' | ' + d['text'] for d in docs], 1.2, 0.75)
    features = {}
    for i, q in enumerate(queries):
        ids = sorted(set(base['baseline'][q['qid']]) | set(base['neural'][q['qid']]))
        positions = [index[d] for d in ids]
        sparse = bm25.score(q['query'])
        dense = vectors @ qvectors[i]
        features[q['qid']] = {'ids': ids, 'sparse': sparse[positions].tolist(), 'dense': dense[positions].tolist()}
    (args.out / 'fusion_features.json.gz').write_bytes(gzip.compress(json.dumps(features).encode(), mtime=0))
    variants = {}
    settings = {}
    for alpha in config['alpha_grid']:
        name = f'linear_a{alpha:g}'
        variants[name] = {q['qid']: linear_fusion(features[q['qid']]['ids'], np.array(features[q['qid']]['sparse']),
                           np.array(features[q['qid']]['dense']), alpha) for q in queries}
        settings[name] = {'family': 'linear', 'alpha': alpha}
        for c in config['rrf_c_grid']:
            name = f'rrf_a{alpha:g}_c{c}'
            variants[name] = {q['qid']: weighted_rrf(base['baseline'][q['qid']], base['neural'][q['qid']], alpha, c) for q in queries}
            settings[name] = {'family': 'rrf', 'alpha': alpha, 'c': c}
    torch.manual_seed(config['seed'])
    torch.set_num_threads(4)
    model_path = str(args.model_path) if args.model_path else config['cross_encoder']
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=config['cross_revision'])
    model = AutoModelForSequenceClassification.from_pretrained(model_path, revision=config['cross_revision']).to(args.device).eval()
    cross_scores(model, tokenizer, 'warm up', ['warm up'], 1, config['cross_max_length'])
    pair_scores = {}
    depth = max(config['rerank_depth_grid'])
    for q in queries:
        ranked = base['neural'][q['qid']]
        texts = [lookup[d]['template_name'] + ' | ' + lookup[d]['text'] for d in ranked[:depth]]
        start = time.perf_counter()
        scores = cross_scores(model, tokenizer, q['query'], texts, config['cross_batch_size'], config['cross_max_length'])
        pair_scores[q['qid']] = {'docs': ranked[:depth], 'scores': scores, 'seconds': time.perf_counter() - start}
    for depth in config['rerank_depth_grid']:
        name = f'cross_top{depth}'
        variants[name] = {q['qid']: rerank(base['neural'][q['qid']], pair_scores[q['qid']]['scores'], depth) for q in queries}
        settings[name] = {'family': 'cross', 'depth': depth}
    latency = {}
    for depth in config['rerank_depth_grid']:
        seconds = []
        for _ in range(config['latency_repeats']):
            for q in queries:
                if q['split'] != 'dev':
                    continue
                texts = [lookup[d]['template_name'] + ' | ' + lookup[d]['text'] for d in base['neural'][q['qid']][:depth]]
                start = time.perf_counter()
                cross_scores(model, tokenizer, q['query'], texts, config['cross_batch_size'], config['cross_max_length'])
                seconds.append(time.perf_counter() - start)
        latency[str(depth)] = {'mean_ms': float(np.mean(seconds) * 1000), 'p95_ms': float(np.percentile(seconds, 95) * 1000), 'observations': len(seconds)}
    (args.out / 'variants.json.gz').write_bytes(gzip.compress(json.dumps(variants, separators=(',', ':')).encode(), mtime=0))
    write_json(args.out / 'settings.json', settings)
    write_json(args.out / 'cross_scores.json', pair_scores)
    write_json(args.out / 'cross_latency.json', latency)
    previous = {(x['qid'], x['id']) for x in load_jsonl(args.labels)}
    rng = np.random.default_rng(config['seed'])
    pool = []
    for q in queries:
        if q['split'] != 'dev':
            continue
        ids = sorted({d for run in variants.values() for d in run[q['qid']][:10]})
        rng.shuffle(ids)
        for doc in ids:
            pool.append({'qid': q['qid'], 'split': q['split'], 'type': q['type'], 'query': q['query'],
                         **lookup[doc], 'grade': None, 'previously_judged': (q['qid'], doc) in previous})
    (args.out / 'dev_pool.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in pool))
    write_json(args.out / 'manifest.json', {'config': config, 'config_sha256': fingerprint(args.config),
        'base_runs_sha256': fingerprint(args.base / 'runs.json.gz'), 'corpus': meta['corpus'],
        'queries_sha256': fingerprint(args.queries), 'prior_labels_sha256': fingerprint(args.labels),
        'hardware': {'platform': platform.platform(), 'device': args.device, 'gpu': torch.cuda.get_device_name(0) if args.device.startswith('cuda') else None},
        'packages': {p: importlib.metadata.version(p) for p in ['torch', 'numpy', 'transformers']},
        'code_sha256': {str(p): fingerprint(p) for p in [Path('scripts/prepare_extra.py'), Path('src/memesearch/extra.py')]},
        'status': 'scores generated; dev pool annotation required before dev selection; test has not been evaluated',
        'test_ranking_cache': 'all rankings cached to avoid repeated GPU work; no test judgments used for selection'})
    print(json.dumps({'variants': len(variants), 'dev_pool_pairs': len(pool), 'new_dev_pairs': sum(not x['previously_judged'] for x in pool)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/extra.json'))
    parser.add_argument('--data', type=Path, default=Path('data/full'))
    parser.add_argument('--base', type=Path, default=Path('experiments/2026-12-11_full'))
    parser.add_argument('--queries', type=Path, default=Path('eval/search_queries.jsonl'))
    parser.add_argument('--labels', type=Path, default=Path('eval/full_labels.jsonl'))
    parser.add_argument('--out', type=Path, default=Path('experiments/2026-12-11_extra'))
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--device', default='cuda')
    with threadpool_limits(limits=4):
        main(parser.parse_args())
