import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from build_corpus import build

p = argparse.ArgumentParser()
p.add_argument('--source', type=Path, default=Path('data/ImgFlip575K_Dataset'))
p.add_argument('--data', type=Path, default=Path('data/full'))
p.add_argument('--out', type=Path, default=Path('experiments/full_reproduced'))
p.add_argument('--device', default='cpu')
args = p.parse_args()
config = json.loads(Path('configs/full.json').read_text())
if not args.source.exists():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/schesa/ImgFlip575K_Dataset.git', str(args.source)], check=True)
    subprocess.run(['git', '-C', str(args.source), 'fetch', '--depth', '1', 'origin', config['source_revision']], check=True)
subprocess.run(['git', '-C', str(args.source), 'checkout', config['source_revision']], check=True)
build(args.source, args.data, config)
env = dict(os.environ, PYTHONPATH=str(Path('src').resolve()), HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
subprocess.run([sys.executable, 'scripts/run_full.py', '--data', str(args.data), '--out', str(args.out),
                '--device', args.device, '--qrels', 'eval/full_qrels.tsv'], env=env, check=True)
subprocess.run([sys.executable, 'scripts/analyze_results.py', '--experiment', str(args.out),
                '--labels', 'eval/full_labels.jsonl'], check=True)
