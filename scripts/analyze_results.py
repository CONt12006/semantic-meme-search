import argparse
import gzip
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--experiment', type=Path, default=Path('experiments/2026-12-11_mvp'))
parser.add_argument('--labels', type=Path, default=Path('eval/pooled_labels.jsonl'))
args = parser.parse_args()
labels = [json.loads(line) for line in args.labels.read_text().splitlines()]
lookup = {(row['qid'], row['id']): row for row in labels}
runs = json.loads(gzip.decompress((args.experiment / 'runs.json.gz').read_bytes()))
per_query = json.loads((args.experiment / 'per_query.json').read_text())['test']
worst = sorted(per_query['final'], key=lambda q: per_query['final'][q]['ndcg@10'])[:5]
failures = []
for qid in worst:
    candidates = [row for row in labels if row['qid'] == qid and row['grade'] > 0]
    examples = sorted(candidates, key=lambda row: (-row['grade'], row['id']))[:2]
    failures.append({'qid': qid, 'query': next(row['query'] for row in labels if row['qid'] == qid),
                     'baseline_ndcg@10': per_query['baseline'][qid]['ndcg@10'],
                     'final_ndcg@10': per_query['final'][qid]['ndcg@10'],
                     'top3': {name: [lookup[(qid, doc)] for doc in runs[name][qid][:3]] for name in ['baseline', 'final']},
                     'relevant_examples': [{**row, 'final_rank': runs['final'][qid].index(row['id']) + 1 if row['id'] in runs['final'][qid] else None} for row in examples]})
(args.experiment / 'failures.json').write_text(json.dumps(failures, indent=2, ensure_ascii=False) + '\n')
