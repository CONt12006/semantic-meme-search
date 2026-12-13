import numpy as np

from memesearch.metrics import average_precision, mrr_at_k
from memesearch.retrieval import rrf


def linear_fusion(ids, sparse, dense, alpha, k=1000):
    sparse = (sparse - sparse.min()) / (sparse.max() - sparse.min())
    dense = (dense - dense.min()) / (dense.max() - dense.min())
    scores = (1 - alpha) * sparse + alpha * dense
    order = np.lexsort((np.asarray(ids), -scores))[:k]
    return [ids[i] for i in order]


def weighted_rrf(sparse, dense, alpha, c, k=1000):
    docs = sorted(set(sparse) | set(dense))
    positions = {doc: i for i, doc in enumerate(docs)}
    ids, _ = rrf([[positions[d] for d in sparse], [positions[d] for d in dense]],
                 k=k, c=c, weights=[1-alpha, alpha])
    return [docs[i] for i in ids]


def rerank(ranked, scores, depth):
    head = sorted(zip(ranked[:depth], scores[:depth]), key=lambda row: (-row[1], row[0]))
    return [doc for doc, _ in head] + ranked[depth:]


def bootstrap_difference(first, second, seed=20260605, repeats=10000):
    differences = np.asarray(second) - np.asarray(first)
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(differences), size=(repeats, len(differences)))
    means = differences[samples].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {'delta': float(differences.mean()), 'ci95_low': float(low), 'ci95_high': float(high),
            'wins': int((differences > 1e-12).sum()), 'ties': int((abs(differences) <= 1e-12).sum()),
            'losses': int((differences < -1e-12).sum()), 'bootstrap_repeats': repeats, 'seed': seed}


def holm_adjust(p_values):
    ordered = sorted(p_values, key=p_values.get)
    adjusted = {}
    previous = 0.0
    for i, name in enumerate(ordered):
        previous = max(previous, min(1.0, p_values[name] * (len(ordered) - i)))
        adjusted[name] = previous
    return adjusted


def strict_metrics(run, qrels):
    rows = []
    for qid, rel in qrels.items():
        strict = {doc: int(grade == 2) for doc, grade in rel.items()}
        ranked = run[qid]
        rows.append({'success@1_grade2': float(rel.get(ranked[0], 0) == 2),
                     'mrr@1000_grade2': mrr_at_k(ranked, strict, 1000),
                     'map@1000_grade2': average_precision(ranked, strict)})
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
