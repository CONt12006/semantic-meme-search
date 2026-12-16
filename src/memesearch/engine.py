"""Search engine used by the demo bot: dense exact search, BM25 and their RRF hybrid over the full corpus."""
import json
import threading
import time
from pathlib import Path

import numpy as np

from memesearch.ivf import select_topk
from memesearch.retrieval import BM25, rrf

MODES = ('dense', 'bm25', 'hybrid')


def find_cache(data, key=None):
    """Embedding cache folder: the one named by `key`, otherwise the only folder that has template vectors."""
    root = Path(data) / 'embeddings'
    if key and (root / key / 'template.npy').exists():
        return root / key
    found = sorted(p.parent for p in root.glob('*/template.npy'))
    if len(found) != 1:
        raise FileNotFoundError(f'expected one embedding cache with template.npy in {root}, found {len(found)}')
    return found[0]


def unique(docs, order):
    """Drop repeated memes: same template and same caption up to case."""
    seen = set()
    for i in order:
        doc = docs[int(i)]
        key = (doc['template'], doc['text'].lower())
        if key not in seen and doc['text']:
            seen.add(key)
            yield doc


def model_path(name, revision):
    """Local snapshot of the pinned model: taken from the Hugging Face cache without any network call,
    downloaded only if it is not cached yet."""
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(name, revision=revision, local_files_only=True))
    except Exception:
        return Path(snapshot_download(name, revision=revision))


class Engine:
    def __init__(self, data=Path('data/full'), config=Path('configs/full.json'), key=None, device='cpu',
                 threads=4, int8=False, bm25=True):
        import torch
        from sentence_transformers import SentenceTransformer

        self.config = json.loads(Path(config).read_text())
        start = time.perf_counter()
        self.docs = [json.loads(line) for line in (Path(data) / 'corpus.jsonl').read_text().splitlines()]
        cache = find_cache(data, key)
        vectors = np.load(cache / 'template.npy')
        if int8:
            from memesearch.compress import Int8
            self.index = Int8(vectors)
            self.dense_scores = self.index.scores
            del vectors
        else:
            self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
            self.dense_scores = lambda q: self.vectors @ q
        torch.set_num_threads(threads)
        self.model = SentenceTransformer(str(model_path(self.config['model'], self.config['model_revision'])), device=device)
        self.model.max_seq_length = self.config['max_seq_length']
        self.model.encode(['warm up'], normalize_embeddings=True)
        self.load_seconds = time.perf_counter() - start
        self.bm25 = None
        self.bm25_ready = threading.Event()
        if bm25:
            threading.Thread(target=self._build_bm25, daemon=True).start()

    def _build_bm25(self):
        self.bm25 = BM25([d['template_name'] + ' | ' + d['text'] for d in self.docs],
                         self.config['bm25_k1'], self.config['bm25_b'])
        self.bm25_ready.set()

    def available(self, mode):
        return mode == 'dense' or self.bm25_ready.is_set()

    def search(self, query, mode='dense', k=60):
        """Ranked unique memes for a query; returns (docs, milliseconds)."""
        start = time.perf_counter()
        depth = self.config['fusion_depth']
        if mode == 'bm25' or mode == 'hybrid':
            self.bm25_ready.wait()
            sparse, values = select_topk(self.bm25.score(query), depth)
            sparse = sparse[values > 0]  # no query term in the vocabulary: BM25 finds nothing
        if mode == 'dense' or mode == 'hybrid':
            vector = self.model.encode(query, normalize_embeddings=True)
            dense = select_topk(self.dense_scores(vector), depth)[0]
        if mode == 'dense':
            order = dense
        elif mode == 'bm25':
            order = sparse
        else:
            order = rrf([sparse, dense], k=depth, c=self.config['rrf_c'])[0]
        found = []
        for doc in unique(self.docs, order):
            found.append(doc)
            if len(found) == k:
                break
        return found, (time.perf_counter() - start) * 1000
