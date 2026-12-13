import argparse
import os
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=Path('data/full'))
parser.add_argument('--base', type=Path, default=Path('experiments/2026-12-11_full'))
parser.add_argument('--out', type=Path, default=Path('experiments/extra_reproduced'))
parser.add_argument('--cross-model-path', type=Path)
parser.add_argument('--device', default='cpu')
args = parser.parse_args()
env = dict(os.environ, PYTHONPATH=str(Path('src').resolve()), HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
command = [sys.executable, 'scripts/prepare_extra.py', '--data', str(args.data), '--base', str(args.base),
           '--out', str(args.out), '--device', args.device]
if args.cross_model_path:
    command += ['--model-path', str(args.cross_model_path)]
subprocess.run(command, env=env, check=True)
for stage, labels in [('select', 'eval/extra_dev_labels.jsonl'), ('score', 'eval/extra_labels.jsonl')]:
    subprocess.run([sys.executable, 'scripts/evaluate_extra.py', stage, '--data', str(args.data),
                    '--base', str(args.base), '--out', str(args.out), '--labels', labels], env=env, check=True)
