import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from memesearch.extra import bootstrap_difference, holm_adjust, strict_metrics
from memesearch.metrics import evaluate, paired_randomization
from run_search import fingerprint, load_jsonl, write_json


def qrels_from(rows, qids):
    qrels = {qid: {} for qid in qids}
    for row in rows:
        if row['qid'] in qrels:
            qrels[row['qid']][row['id']] = row['grade']
    return qrels


def select(args):
    queries = load_jsonl(args.queries)
    labels = load_jsonl(args.labels)
    qrels = qrels_from(labels, [q['qid'] for q in queries if q['split'] == 'dev'])
    variants = json.loads(gzip.decompress((args.out / 'variants.json.gz').read_bytes()))
    settings = json.loads((args.out / 'settings.json').read_text())
    grid = {name: {**setting, **evaluate(variants[name], qrels, ks=[10])} for name, setting in settings.items()}
    selected = {}
    for family in ['linear', 'rrf', 'cross']:
        names = [name for name in settings if settings[name]['family'] == family]
        selected[family] = max(names, key=lambda name: (grid[name]['ndcg@10'], settings[name].get('alpha', 0),
                            -abs(settings[name].get('c', 60) - 60), -settings[name].get('depth', 0)))
    write_json(args.out / 'dev_grid.json', grid)
    write_json(args.out / 'selection.json', {'selected': selected, 'settings': {f: settings[n] for f, n in selected.items()},
        'criterion': 'maximum dev nDCG@10 after dev pool expansion', 'dev_labels_sha256': fingerprint(args.labels),
        'variants_sha256': fingerprint(args.out / 'variants.json.gz'), 'test_status': 'selection frozen before new test labels'})
    docs = {d['id']: d for d in load_jsonl(args.data / 'corpus.jsonl')}
    previous = {(r['qid'], r['id']) for r in labels}
    rng = np.random.default_rng(20260605)
    pool = []
    for q in queries:
        if q['split'] != 'test':
            continue
        ids = sorted({doc for name in selected.values() for doc in variants[name][q['qid']][:10]})
        rng.shuffle(ids)
        for doc in ids:
            pool.append({'qid': q['qid'], 'split': q['split'], 'type': q['type'], 'query': q['query'],
                         **docs[doc], 'grade': None, 'previously_judged': (q['qid'], doc) in previous})
    (args.out / 'test_pool.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in pool))
    print(json.dumps({'selected': selected, 'new_test_pairs': sum(not r['previously_judged'] for r in pool)}))


def score(args):
    queries = load_jsonl(args.queries)
    labels = load_jsonl(args.labels)
    base = json.loads(gzip.decompress((args.base / 'runs.json.gz').read_bytes()))
    variants = json.loads(gzip.decompress((args.out / 'variants.json.gz').read_bytes()))
    selection = json.loads((args.out / 'selection.json').read_text())
    runs = {**base, **{f'selected_{family}': variants[name] for family, name in selection['selected'].items()}}
    metrics, per_query, strict, groups = {}, {}, {}, {}
    for split in ['dev', 'test']:
        split_queries = [q for q in queries if q['split'] == split]
        qrels = qrels_from(labels, [q['qid'] for q in split_queries])
        metrics[split] = {name: evaluate(run, qrels, ks=[10]) for name, run in runs.items()}
        per_query[split] = {name: evaluate(run, qrels, ks=[10], per_query=True) for name, run in runs.items()}
        strict[split] = {name: strict_metrics(run, qrels) for name, run in runs.items()}
        groups[split] = {}
        for kind in ['situation', 'keywords', 'template']:
            rel = {q['qid']: qrels[q['qid']] for q in split_queries if q['type'] == kind}
            groups[split][kind] = {'queries': len(rel), 'metrics': {name: evaluate(run, rel, ks=[10]) for name, run in runs.items()}}
    uncertainty = {}
    qids = [q['qid'] for q in queries if q['split'] == 'test']
    for reference in ['baseline', 'neural']:
        first = [per_query['test'][reference][qid]['ndcg@10'] for qid in qids]
        uncertainty[reference] = {}
        for family in selection['selected']:
            name = 'selected_' + family
            second = [per_query['test'][name][qid]['ndcg@10'] for qid in qids]
            uncertainty[reference][name] = {**bootstrap_difference(first, second), **paired_randomization(first, second)}
        adjusted = holm_adjust({n: r['p_value'] for n, r in uncertainty[reference].items()})
        for name, value in adjusted.items():
            uncertainty[reference][name]['p_holm'] = value
    judged = {(r['qid'], r['id']) for r in labels}
    coverage = {name: {'top10_pairs': 400, 'judged_top10_pairs': sum((q['qid'], d) in judged
                   for q in queries for d in run[q['qid']][:10])} for name, run in runs.items()}
    write_json(args.out / 'metrics.json', metrics)
    write_json(args.out / 'per_query.json', per_query)
    write_json(args.out / 'strict_metrics.json', strict)
    write_json(args.out / 'query_types.json', groups)
    write_json(args.out / 'uncertainty.json', uncertainty)
    write_json(args.out / 'evaluation.json', {'labels_sha256': fingerprint(args.labels), 'judged_pairs': len(labels),
        'selection_sha256': fingerprint(args.out / 'selection.json'), 'top10_coverage': coverage,
        'test_queries': 20, 'second_judges': 0, 'test_status': 'exploratory extension of previously used benchmark',
        'holm_family': 'three dev-selected variants vs each reference; nDCG@10 only',
        'bootstrap': 'paired query resampling; percentile interval; 10000 samples; seed 20260605',
        'unjudged': 'treated as nonrelevant; MAP and recall refer to pooled known relevant documents'})
    qrel_text = 'qid\tid\tgrade\n' + ''.join(f"{r['qid']}\t{r['id']}\t{r['grade']}\n" for r in labels)
    (args.out / 'qrels.tsv').write_text(qrel_text)
    table = '| method | dev ndcg@10 | test ndcg@10 | test map@1000 | test mrr@1000 |\n|---|---:|---:|---:|---:|\n'
    for name in runs:
        row = metrics['test'][name]
        table += f"| {name} | {metrics['dev'][name]['ndcg@10']:.4f} | {row['ndcg@10']:.4f} | {row['map']:.4f} | {row['mrr']:.4f} |\n"
    (args.out / 'table.md').write_text(table)
    print(table)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['select', 'score'])
    parser.add_argument('--out', type=Path, default=Path('experiments/2026-12-11_extra'))
    parser.add_argument('--base', type=Path, default=Path('experiments/2026-12-11_full'))
    parser.add_argument('--data', type=Path, default=Path('data/full'))
    parser.add_argument('--queries', type=Path, default=Path('eval/search_queries.jsonl'))
    parser.add_argument('--labels', type=Path, required=True)
    args = parser.parse_args()
    {'select': select, 'score': score}[args.stage](args)
