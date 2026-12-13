import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from build_corpus import build

parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, default=Path('data/ImgFlip575K_Dataset'))
parser.add_argument('--data', type=Path, default=Path('data/mvp'))
parser.add_argument('--out', type=Path, default=Path('experiments/reproduced'))
parser.add_argument('--device', default='cpu')
args = parser.parse_args()
config = json.loads(Path('configs/mvp.json').read_text())
if not args.source.exists():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/schesa/ImgFlip575K_Dataset.git', str(args.source)], check=True)
    subprocess.run(['git', '-C', str(args.source), 'fetch', '--depth', '1', 'origin', config['source_revision']], check=True)
subprocess.run(['git', '-C', str(args.source), 'checkout', config['source_revision']], check=True)
build(args.source, args.data, config)
env = dict(os.environ, PYTHONPATH=str(Path('src').resolve()), HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
subprocess.run([sys.executable, 'scripts/run_search.py', '--data', str(args.data),
                '--out', str(args.out), '--device', args.device, '--qrels', 'eval/pooled_qrels.tsv'], env=env, check=True)
subprocess.run([sys.executable, 'scripts/analyze_results.py', '--experiment', str(args.out)], check=True)
