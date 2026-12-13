import re
from collections import Counter, defaultdict

import numpy as np
from sklearn.cluster import MiniBatchKMeans

SEED = 20260605


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def topk(scores, k, ids=None):
    ids = np.arange(len(scores)) if ids is None else np.asarray(ids)
    k = min(k, len(ids))
    order = np.lexsort((ids, -scores))[:k]
    return ids[order], scores[order]


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b
        self.n = len(texts)
        postings = defaultdict(list)
        lengths = []
        for doc, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                postings[term].append((doc, tf))
        self.lengths = np.asarray(lengths, dtype=np.float32)
        self.avg_length = self.lengths.mean()
        self.postings = {term: (np.array([d for d, _ in rows], dtype=np.int32),
                                np.array([tf for _, tf in rows], dtype=np.float32))
                         for term, rows in postings.items()}

    def score(self, query):
        scores = np.zeros(self.n, dtype=np.float32)
        for term in sorted(set(tokenize(query)) & self.postings.keys()):
            ids, tf = self.postings[term]
            idf = np.log1p((self.n - len(ids) + 0.5) / (len(ids) + 0.5))
            norm = self.k1 * (1 - self.b + self.b * self.lengths[ids] / self.avg_length)
            scores[ids] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def search(self, query, k=1000):
        return topk(self.score(query), k)

    @property
    def nbytes(self):
        return self.lengths.nbytes + sum(ids.nbytes + tf.nbytes for ids, tf in self.postings.values())


class Exact:
    def __init__(self, vectors):
        self.vectors = np.asarray(vectors, dtype=np.float32)

    def search(self, query, k=1000):
        return topk(self.vectors @ query, k)

    @property
    def nbytes(self):
        return self.vectors.nbytes


class IVF:
    def __init__(self, vectors, nlist=128, seed=SEED):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        km = MiniBatchKMeans(n_clusters=nlist, random_state=seed, batch_size=2048,
                             n_init=3, max_iter=100, reassignment_ratio=0)
        km.fit(self.vectors)
        self.centroids = km.cluster_centers_.astype(np.float32)
        labels = np.empty(len(vectors), dtype=np.int32)
        centroid_norms = np.sum(self.centroids ** 2, axis=1)
        for start in range(0, len(vectors), 2048):
            block = self.vectors[start:start + 2048]
            labels[start:start + len(block)] = np.argmin(centroid_norms - 2 * block @ self.centroids.T, axis=1)
        self.lists = [np.flatnonzero(labels == i).astype(np.int32) for i in range(nlist)]

    def search(self, query, k=1000, nprobe=8):
        distances = np.sum((self.centroids - query) ** 2, axis=1)
        cells = np.argsort(distances, kind='stable')[:nprobe]
        ids = np.concatenate([self.lists[i] for i in cells])
        ranked, scores = topk(self.vectors[ids] @ query, k, ids)
        return ranked, scores, len(ids)

    @property
    def nbytes(self):
        return self.vectors.nbytes + self.centroids.nbytes + sum(x.nbytes for x in self.lists)


def rrf(rankings, k=1000, c=60, weights=None):
    weights = [1] * len(rankings) if weights is None else weights
    scores = defaultdict(float)
    for ranked, weight in zip(rankings, weights):
        for position, doc in enumerate(ranked, 1):
            scores[int(doc)] += weight / (c + position)
    ids = np.array(list(scores), dtype=np.int64)
    return topk(np.array(list(scores.values())), k, ids)
