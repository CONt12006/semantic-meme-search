import numpy as np

from memesearch.compress import PCA, Int8, IVFInt8
from memesearch.ivf import IVFIndex


def unit(rows, dim, seed=0):
    x = np.random.default_rng(seed).normal(size=(rows, dim)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_int8_scores_close_to_fp32():
    x = unit(2000, 32)
    q = unit(1, 32, seed=1)[0]
    codes = Int8(x)
    assert codes.codes.dtype == np.int8
    assert codes.nbytes < x.nbytes / 3.9
    assert np.max(np.abs(codes.scores(q, block=300) - x @ q)) < 0.02
    assert np.allclose(codes.decode([0, 5]), x[[0, 5]], atol=np.max(codes.scale) / 2 + 1e-6)


def test_pca_full_rank_keeps_inner_products_of_centered_data():
    x = unit(500, 8)
    pca = PCA(x, 8)
    assert abs(pca.explained_variance_ratio - 1) < 1e-6
    projected = (x - pca.mean) @ pca.components
    assert np.allclose(projected @ projected.T, (x - pca.mean) @ (x - pca.mean).T, atol=1e-4)


def test_pca_output_is_normalized_and_ordered_by_variance():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(1000, 6)).astype(np.float32) * np.array([5, 3, 1, 0.5, 0.1, 0.1], dtype=np.float32)
    pca = PCA(x, 2)
    out = pca.transform(x, block=128)
    assert out.shape == (1000, 2)
    assert np.allclose(np.linalg.norm(out, axis=1), 1, atol=1e-5)
    assert abs(abs(pca.components[0, 0]) - 1) < 0.05
    assert 0.9 < pca.explained_variance_ratio < 1


def test_ivf_int8_matches_fp32_ivf_candidates():
    x = unit(3000, 16, seed=3)
    q = unit(1, 16, seed=4)[0]
    ivf = IVFIndex(x, nlist=8, seed=1, train_size=3000)
    small = IVFInt8(ivf)
    full_ids, _, scanned = ivf.search(q, 20, 3)
    int8_ids, _, scanned8 = small.search(q, 20, 3)
    assert scanned == scanned8
    assert len(set(full_ids[:10]) & set(int8_ids[:10])) >= 9
    assert small.nbytes < ivf.nbytes / 2
