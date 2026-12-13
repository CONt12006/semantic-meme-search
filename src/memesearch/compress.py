"""Vector compression for the dense index: PCA and scalar int8 quantization (NumPy only)."""
import numpy as np

from memesearch.ivf import select_topk


class PCA:
    """Principal components fitted on a sample; projected vectors are re-normalized for cosine search."""

    def __init__(self, sample, dim):
        sample = np.asarray(sample, dtype=np.float64)
        self.mean = sample.mean(axis=0)
        centered = sample - self.mean
        cov = centered.T @ centered / (len(sample) - 1)
        values, vectors = np.linalg.eigh(cov)
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        self.components = vectors[:, :dim].astype(np.float32)
        self.mean = self.mean.astype(np.float32)
        self.explained_variance_ratio = float(values[:dim].sum() / values.sum())

    def transform(self, x, block=65536):
        x = np.atleast_2d(x)
        out = np.empty((len(x), self.components.shape[1]), dtype=np.float32)
        for start in range(0, len(x), block):
            part = (np.asarray(x[start:start + block], dtype=np.float32) - self.mean) @ self.components
            part /= np.maximum(np.linalg.norm(part, axis=1, keepdims=True), 1e-12)
            out[start:start + len(part)] = part
        return out

    @property
    def nbytes(self):
        return self.components.nbytes + self.mean.nbytes


class Int8:
    """Symmetric per-dimension scalar quantization: x ~ codes * scale, codes in [-127, 127]."""

    def __init__(self, vectors, block=65536):
        vectors = np.asarray(vectors)
        peak = np.zeros(vectors.shape[1], dtype=np.float32)
        for start in range(0, len(vectors), block):
            peak = np.maximum(peak, np.abs(vectors[start:start + block]).max(axis=0))
        self.scale = np.where(peak > 0, peak / 127, 1).astype(np.float32)
        self.codes = np.empty(vectors.shape, dtype=np.int8)
        for start in range(0, len(vectors), block):
            part = np.asarray(vectors[start:start + block], dtype=np.float32) / self.scale
            self.codes[start:start + len(part)] = np.clip(np.rint(part), -127, 127)

    def scores(self, query, block=65536):
        """Inner products with the de-quantized vectors, decoded block by block."""
        q = np.asarray(query, dtype=np.float32) * self.scale
        out = np.empty(len(self.codes), dtype=np.float32)
        for start in range(0, len(self.codes), block):
            out[start:start + block] = self.codes[start:start + block].astype(np.float32) @ q
        return out

    def decode(self, rows):
        return self.codes[rows].astype(np.float32) * self.scale

    @property
    def nbytes(self):
        return self.codes.nbytes + self.scale.nbytes


class IVFInt8:
    """IVF index whose stored vectors are int8 codes; centroids and cell lists stay as in IVFIndex."""

    def __init__(self, ivf, codes=None):
        self.centroids, self.ids, self.offsets = ivf.centroids, ivf.ids, ivf.offsets
        self.quantizer = codes if codes is not None else Int8(ivf.vectors)

    def search(self, query, k=1000, nprobe=16):
        cells = select_topk(self.centroids @ query, nprobe)[0]
        q = np.asarray(query, dtype=np.float32) * self.quantizer.scale
        ids, scores = [], []
        for cell in cells:
            start, end = self.offsets[cell:cell + 2]
            ids.append(self.ids[start:end])
            scores.append(self.quantizer.codes[start:end].astype(np.float32) @ q)
        ids = np.concatenate(ids)
        ranked, values = select_topk(np.concatenate(scores), k, ids)
        return ranked, values, len(ids)

    @property
    def nbytes(self):
        return self.centroids.nbytes + self.ids.nbytes + self.offsets.nbytes + self.quantizer.nbytes
