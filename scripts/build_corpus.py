import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


def clean(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip()


def build(source, out, config):
    rows = []
    raw = 0
    for path in sorted((source / 'dataset/memes').glob('*.json')):
        template = json.loads((source / 'dataset/templates' / path.name).read_text())
        name = template['title'].removesuffix(' Meme Template')
        for meme in json.loads(path.read_text()):
            raw += 1
            text = ' | '.join(filter(None, (clean(x) for x in meme['boxes'])))
            words = len(text.split())
            if config['corpus_size'] is None or (text.isascii() and 3 <= words <= 60):
                rows.append({'id': meme['url'].rsplit('/', 1)[1].split('.')[0],
                             'template': path.stem, 'template_name': name,
                             'text': text, 'url': meme['url']})
    frame = pd.DataFrame(rows).sort_values('id')
    if config['corpus_size'] is None:
        sample = frame
        selection = 'all original records; NFKC and whitespace cleanup only; no length/ASCII filtering or deduplication'
    else:
        frame['key'] = frame['text'].str.lower()
        frame = frame.drop_duplicates(['template', 'key']).drop_duplicates('id').drop(columns='key')
        rng = np.random.default_rng(config['seed'])
        chosen = rng.choice(len(frame), config['corpus_size'], replace=False)
        sample = frame.iloc[chosen].sort_values('id')
        selection = 'uniform without replacement after ASCII/3-60 word filter and template+text/id deduplication'
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'corpus.jsonl'
    sample.to_json(path, orient='records', lines=True, force_ascii=False)
    manifest = {'source': 'https://github.com/schesa/ImgFlip575K_Dataset',
                'source_revision': subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip(),
                'raw_documents': raw, 'seed': config['seed'], 'eligible': len(frame), 'documents': len(sample),
                'templates': sample['template'].nunique(),
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'selection': selection,
                'images': 'URLs retained; availability not checked; no image features used'}
    (out / 'corpus_manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/mvp.json'))
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.out, json.loads(args.config.read_text())), indent=2))
