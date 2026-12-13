import numpy as np
import pytest
from memesearch.extra import bootstrap_difference, holm_adjust, linear_fusion, rerank, weighted_rrf


def test_fusion_endpoints_and_ties():
    ids = ['a', 'b', 'c']
    sparse = np.array([3., 1., 0.])
    dense = np.array([0., 1., 3.])
    assert linear_fusion(ids, sparse, dense, 0) == ['a', 'b', 'c']
    assert linear_fusion(ids, sparse, dense, 1) == ['c', 'b', 'a']
    assert weighted_rrf(['a', 'b', 'c'], ['c', 'b', 'a'], 0, 60) == ['a', 'b', 'c']
    assert weighted_rrf(['a', 'b', 'c'], ['c', 'b', 'a'], 1, 60) == ['c', 'b', 'a']


def test_rerank_preserves_tail_and_breaks_ties():
    assert rerank(['c', 'b', 'a', 'd'], [1, 2, 2], 3) == ['a', 'b', 'c', 'd']


def test_holm_is_monotone_in_sorted_p_values():
    assert holm_adjust({'a': 0.01, 'b': 0.04, 'c': 0.03}) == pytest.approx({'a': 0.03, 'b': 0.06, 'c': 0.06})


def test_paired_bootstrap_constant_gain():
    result = bootstrap_difference(np.zeros(20), np.ones(20))
    assert result['delta'] == 1
    assert result['ci95_low'] == result['ci95_high'] == 1
    assert result['wins'] == 20
