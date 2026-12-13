import numpy as np
from sklearn.cluster import MiniBatchKMeans


def select_topk(scores, k, ids=None):
    ids = np.arange(len(scores)) if ids is None else np.asarray(ids)
    k = min(k, len(scores))
    if k < len(scores):
        threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
        greater = np.flatnonzero(scores > threshold)
        tied = np.flatnonzero(scores == threshold)
        tied = tied[np.argsort(ids[tied], kind='stable')[:k - len(greater)]]
        chosen = np.concatenate([greater, tied])
    else:
        chosen = np.arange(len(scores))
    order = chosen[np.lexsort((ids[chosen], -scores[chosen]))]
    return ids[order], scores[order]


class IVFIndex:
    def __init__(self, vectors, nlist=512, seed=20260605, train_size=100000):
        rng = np.random.default_rng(seed)
        sample = vectors[rng.choice(len(vectors), min(train_size, len(vectors)), replace=False)]
        km = MiniBatchKMeans(n_clusters=nlist, random_state=seed, batch_size=4096,
                             n_init=3, max_iter=50, max_no_improvement=30,
                             init_size=min(len(sample), max(3 * nlist, 12288)), reassignment_ratio=0)
        km.fit(sample)
        self.centroids = km.cluster_centers_.astype(np.float32)
        self.centroids /= np.linalg.norm(self.centroids, axis=1, keepdims=True)
        labels = np.empty(len(vectors), dtype=np.int32)
        for start in range(0, len(vectors), 4096):
            block = vectors[start:start + 4096]
            labels[start:start + len(block)] = np.argmax(block @ self.centroids.T, axis=1)
        self.ids = np.argsort(labels, kind='stable').astype(np.int32)
        self.offsets = np.concatenate([[0], np.cumsum(np.bincount(labels, minlength=nlist))])
        self.vectors = np.asarray(vectors[self.ids], dtype=np.float32)

    def search(self, query, k=1000, nprobe=16):
        cells = select_topk(self.centroids @ query, nprobe)[0]
        ids, scores = [], []
        for cell in cells:
            start, end = self.offsets[cell:cell + 2]
            ids.append(self.ids[start:end])
            scores.append(self.vectors[start:end] @ query)
        ids = np.concatenate(ids)
        scores = np.concatenate(scores)
        ranked, values = select_topk(scores, k, ids)
        return ranked, values, len(ids)

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        for name in ['centroids', 'ids', 'offsets', 'vectors']:
            np.save(path / f'{name}.npy', getattr(self, name))

    @classmethod
    def load(cls, path):
        index = cls.__new__(cls)
        for name in ['centroids', 'ids', 'offsets', 'vectors']:
            setattr(index, name, np.load(path / f'{name}.npy', mmap_mode='r'))
        return index

    @property
    def nbytes(self):
        return sum(getattr(self, name).nbytes for name in ['centroids', 'ids', 'offsets', 'vectors'])
