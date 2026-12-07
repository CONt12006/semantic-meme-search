import math

import pytest

from memesearch.metrics import (evaluate, evaluate_by, latency_stats, mrr_at_k, ndcg_at_k,
                                recall_at_k)

REL = {"a": 2}


def test_perfect_ranking():
    assert recall_at_k(["a", "b"], REL, 1) == 1
    assert mrr_at_k(["a", "b"], REL, 10) == 1
    assert ndcg_at_k(["a", "b"], REL, 10) == pytest.approx(1)


def test_relevant_at_rank_3():
    ranked = ["x", "y", "a"]
    assert recall_at_k(ranked, REL, 2) == 0
    assert recall_at_k(ranked, REL, 3) == 1
    assert mrr_at_k(ranked, REL, 10) == pytest.approx(1 / 3)
    assert ndcg_at_k(ranked, REL, 10) == pytest.approx(1 / math.log2(4))


def test_not_found():
    assert recall_at_k(["x"], REL, 10) == 0
    assert mrr_at_k(["x"], REL, 10) == 0
    assert ndcg_at_k(["x"], REL, 10) == 0


def test_graded_ndcg():
    rel = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b"], rel, 10) == pytest.approx(1)
    assert ndcg_at_k(["b", "a"], rel, 10) < 1


def test_evaluate_means_and_missing_queries():
    qrels = {"q1": {"a": 2}, "q2": {"b": 2}}
    run = {"q1": ["a"]}  # q2 missing -> scores 0
    m = evaluate(run, qrels, ks=(1,))
    assert m["recall@1"] == 0.5
    assert m["mrr@1"] == 0.5


def test_evaluate_by_groups():
    qrels = {"q1": {"a": 2}, "q2": {"b": 2}}
    run = {"q1": ["a"], "q2": ["x"]}
    res = evaluate_by(run, qrels, {"q1": "situation", "q2": "keywords"}, ks=(1,))
    assert res["situation"]["recall@1"] == 1
    assert res["keywords"]["recall@1"] == 0
    assert res["all"]["recall@1"] == 0.5


def test_latency_stats():
    s = latency_stats([0.01] * 10)
    assert s["p50_ms"] == pytest.approx(10)
    assert s["qps"] == pytest.approx(100)
