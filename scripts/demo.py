import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from threadpoolctl import threadpool_limits

from memesearch.retrieval import BM25, IVF, rrf
from memesearch.ivf import IVFIndex, select_topk

parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=Path('data/full'))
parser.add_argument('--experiment', type=Path, default=Path('experiments/2026-12-11_full'))
parser.add_argument('--model-path', type=Path)
parser.add_argument('--device', default='cpu')
parser.add_argument('--port', type=int, default=8080)
args = parser.parse_args()
manifest = json.loads((args.experiment / 'manifest.json').read_text())
config = manifest['config']
docs = [json.loads(line) for line in (args.data / 'corpus.jsonl').read_text().splitlines()]
cache = args.data / 'embeddings' / manifest['embedding_cache']
model = SentenceTransformer(str(args.model_path) if args.model_path else config['model'], revision=config['model_revision'], device=args.device)
model.max_seq_length = config['max_seq_length']
torch.set_num_threads(4)
bm25 = BM25([d['template_name'] + ' | ' + d['text'] for d in docs], config['bm25_k1'], config['bm25_b'])
if 'selected_nlist' in config:
    ivf = IVFIndex.load(cache / f"ivf_template_{config['selected_nlist']}")
else:
    ivf = IVF.__new__(IVF)
    ivf.vectors = np.load(cache / 'template.npy')
    stored = np.load(cache / 'ivf_template.npz')
    ivf.centroids = stored['centroids']
    ivf.lists = [stored[f'cell_{i}'] for i in range(config['nlist'])]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        query = parse_qs(urlparse(self.path).query).get('q', [''])[0]
        cards = ''
        if query:
            with threadpool_limits(limits=4):
                vector = model.encode(query, normalize_embeddings=True)
                sparse, _ = select_topk(bm25.score(query), config['fusion_depth'])
                dense, _, _ = ivf.search(vector, config['fusion_depth'], config['selected_nprobe'])
                ranked, _ = rrf([sparse, dense], k=10, c=config['rrf_c'])
            for i in ranked:
                doc = docs[int(i)]
                cards += (f'<article><a href="{html.escape(doc["url"])}"><img loading="lazy" src="{html.escape(doc["url"])}" alt="meme"></a>'
                          f'<h3>{html.escape(doc["template_name"])}</h3><p>{html.escape(doc["text"])}</p></article>')
        page = ('<!doctype html><meta charset="utf-8"><title>Meme search</title>'
                '<style>body{font:18px system-ui;max-width:1100px;margin:40px auto;padding:16px;background:#fafafa}'
                'input{width:75%;padding:14px;font:inherit}button{padding:14px;font:inherit}'
                'section{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:20px}'
                'article{padding:15px;background:white;border:1px solid #ddd;border-radius:12px}img{width:100%;max-height:350px;object-fit:contain}</style>'
                '<h1>Meme search</h1><p>Search in English by situation, words or template name</p>'
                f'<form><input name="q" value="{html.escape(query, quote=True)}" placeholder="when the weekend is finally here"><button>Search</button></form>'
                f'<p>{len(docs):,} memes · BM25 + MiniLM + IVF + RRF</p><section>{cards}</section>').encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    def log_message(self, *args):
        pass


print(f'http://127.0.0.1:{args.port}', flush=True)
HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
