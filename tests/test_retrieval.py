import numpy as np
import pytest

from memesearch.metrics import average_precision, evaluate, paired_randomization
from memesearch.retrieval import BM25, Exact, IVF, rrf


def test_bm25_matches_formula():
    index = BM25(['cat cat dog', 'cat', 'bird bird'], k1=1.2, b=0.75)
    ids, scores = index.search('cat')
    idf = np.log(1 + 1.5 / 2.5)
    expected = [idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 2)),
                idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 / 2)), 0]
    np.testing.assert_allclose(scores, np.array(expected)[ids], rtol=1e-6)
    assert index.search('cat cat')[0].tolist() == ids.tolist()


def test_exact_and_ivf_all_cells_agree():
    rng = np.random.default_rng(20260605)
    vectors = rng.normal(size=(100, 8)).astype('float32')
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    query = vectors[42]
    exact, _ = Exact(vectors).search(query, 10)
    ivf = IVF(vectors, nlist=4)
    found, _, work = ivf.search(query, 10, nprobe=4)
    np.testing.assert_array_equal(found, exact)
    assert work == 100
    assert ivf.nbytes > vectors.nbytes
    np.testing.assert_array_equal(np.sort(np.concatenate(ivf.lists)), np.arange(100))
    distances = ((vectors[:, None] - ivf.centroids) ** 2).sum(axis=2)
    for cell, ids in enumerate(ivf.lists):
        np.testing.assert_allclose(distances[ids, cell], distances[ids].min(axis=1), atol=1e-6)


def test_rrf_agreement_and_weights():
    ids, scores = rrf([[0, 1], [1, 2]], c=60)
    assert ids.tolist() == [1, 0, 2]
    assert scores[0] == pytest.approx(1 / 62 + 1 / 61)
    assert rrf([[0, 1], [1, 2]], weights=[0, 1])[0][0] == 1


def test_map_uses_all_judged_positives_as_denominator():
    assert average_precision(['x', 'a', 'y', 'b'], {'a': 2, 'b': 1, 'c': 2}) == pytest.approx(1 / 3)
    assert evaluate({'q': ['x', 'a']}, {'q': {'a': 2}}, ks=(10,))['map'] == 0.5


def test_randomization_identical_and_consistent_gain():
    assert paired_randomization([1, 0], [1, 0])['p_value'] == 1
    result = paired_randomization(np.zeros(20), np.ones(20))
    assert result['delta'] == 1
    assert result['p_value'] < 0.01


def test_partial_topk_handles_ties_by_document_id():
    from memesearch.ivf import select_topk
    ids, scores = select_topk(np.array([1., 1., 3., 1., 0.]), 3, np.array([4, 2, 8, 1, 0]))
    assert ids.tolist() == [8, 1, 2]
    assert scores.tolist() == [3, 1, 1]


def test_contiguous_ivf_matches_exact_and_saved_index(tmp_path):
    from memesearch.ivf import IVFIndex, select_topk
    rng = np.random.default_rng(20260605)
    vectors = rng.normal(size=(300, 12)).astype('float32')
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = IVFIndex(vectors, nlist=8)
    index.save(tmp_path)
    loaded = IVFIndex.load(tmp_path)
    for query in vectors[[0, 40, 100]]:
        expected = select_topk(vectors @ query, 10)[0]
        actual, _, work = loaded.search(query, 10, nprobe=8)
        np.testing.assert_array_equal(actual, expected)
        assert work == len(vectors)
    np.testing.assert_array_equal(np.sort(loaded.ids), np.arange(len(vectors)))
    assert loaded.nbytes == index.nbytes


def test_encoding_resumes_unfinished_chunk_file(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_full import encode

    class Encoder:
        device = 'cpu'

        def __init__(self, fail=False):
            self.calls = 0
            self.rows = 0
            self.fail = fail

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, texts, **kwargs):
            self.calls += 1
            if self.fail and self.calls == 2:
                raise RuntimeError('interrupted')
            self.rows += len(texts)
            return np.array([[int(t), -int(t)] for t in texts], dtype='float32')

    path = tmp_path / 'vectors.npy'
    texts = [str(i) for i in range(9000)]
    with pytest.raises(RuntimeError, match='interrupted'):
        encode(Encoder(fail=True), texts, path, 128)
    assert not path.exists()
    second = Encoder()
    vectors, info = encode(second, texts, path, 128)
    assert second.rows == 808
    np.testing.assert_array_equal(vectors[:, 0], np.arange(9000))
    assert info['original_encoding']['resumed_rows'] == 8192
    third = Encoder()
    _, cached = encode(third, texts, path, 128)
    assert cached['cached']
    assert third.calls == 0
