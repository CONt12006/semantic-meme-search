"""Search quality and speed metrics.

A *run* maps each query id to the ranked list of meme ids a system returned.
*Qrels* map each query id to {meme_id: grade}; grade > 0 means relevant.

    run   = {"q1": ["m5", "m2", "m9"], ...}
    qrels = {"q1": {"m2": 2}, ...}
    evaluate(run, qrels)  ->  {"recall@10": 0.81, "mrr@10": 0.55, "ndcg@10": 0.61, ...}
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

Run = Mapping[str, Sequence[str]]
Qrels = Mapping[str, Mapping[str, int]]

DEFAULT_KS = (1, 5, 10, 100)


def recall_at_k(ranked: Sequence[str], rel: Mapping[str, int], k: int) -> float:
    relevant = {d for d, g in rel.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: Sequence[str], rel: Mapping[str, int], k: int) -> float:
    for i, d in enumerate(ranked[:k], 1):
        if rel.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], rel: Mapping[str, int], k: int) -> float:
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1))
    ideal = sorted((g for g in rel.values() if g > 0), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0


def average_precision(ranked, rel):
    relevant = {d for d, grade in rel.items() if grade > 0}
    hits = 0
    total = 0.0
    for rank, doc in enumerate(ranked, 1):
        if doc in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant) if relevant else 0.0


def paired_randomization(first, second, seed=20260605, permutations=10000):
    differences = np.asarray(second) - np.asarray(first)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], size=(permutations, len(differences)))
    observed = abs(differences.mean())
    shuffled = abs((signs * differences).mean(axis=1))
    return {"delta": float(differences.mean()),
            "p_value": float((1 + (shuffled >= observed - 1e-12).sum()) / (permutations + 1)),
            "permutations": permutations, "seed": seed, "alternative": "two-sided"}


def evaluate(run: Run, qrels: Qrels, ks: Iterable[int] = DEFAULT_KS, per_query: bool = False):
    """Mean metrics over all queries in qrels. Queries missing from the run score 0."""
    ks = tuple(ks)
    rows = {}
    for qid, rel in qrels.items():
        ranked = list(run.get(qid, ()))
        row = {"map": average_precision(ranked, rel),
               "mrr": mrr_at_k(ranked, rel, len(ranked))}
        for k in ks:
            row[f"recall@{k}"] = recall_at_k(ranked, rel, k)
            row[f"mrr@{k}"] = mrr_at_k(ranked, rel, k)
            row[f"ndcg@{k}"] = ndcg_at_k(ranked, rel, k)
        rows[qid] = row
    if per_query:
        return rows
    if not rows:
        return {}
    keys = next(iter(rows.values())).keys()
    return {m: float(np.mean([r[m] for r in rows.values()])) for m in keys}


def evaluate_by(run: Run, qrels: Qrels, groups: Mapping[str, str], ks: Iterable[int] = DEFAULT_KS):
    """Metrics per group, e.g. per query type: groups = {qid: "situation", ...}."""
    buckets: dict[str, dict] = defaultdict(dict)
    for qid, rel in qrels.items():
        buckets[groups[qid]][qid] = rel
    out = {g: evaluate(run, sub, ks) for g, sub in sorted(buckets.items())}
    out["all"] = evaluate(run, qrels, ks)
    return out


def latency_stats(seconds: Sequence[float]) -> dict:
    """Latency summary in milliseconds plus throughput."""
    a = np.asarray(seconds, dtype=float) * 1000
    return {
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "mean_ms": float(a.mean()),
        "qps": float(1000 / a.mean()) if a.mean() > 0 else float("inf"),
    }


def load_queries(path: Path | str, split: str | None = None, types: Iterable[str] | None = None) -> list[dict]:
    types = set(types) if types else None
    out = []
    for line in Path(path).open(encoding="utf-8"):
        q = json.loads(line)
        if split and q["split"] != split:
            continue
        if types and q["type"] not in types:
            continue
        out.append(q)
    return out


def load_qrels(path: Path | str, qids: Iterable[str] | None = None) -> dict[str, dict[str, int]]:
    keep = set(qids) if qids is not None else None
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with Path(path).open(encoding="utf-8") as fh:
        next(fh)  # header
        for line in fh:
            qid, doc, grade = line.rstrip("\n").split("\t")
            if keep is None or qid in keep:
                qrels[qid][doc] = int(grade)
    return dict(qrels)
