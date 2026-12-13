#!/usr/bin/env python3
"""Pick memes for the validation set, stratified by template.

Only memes that can get a sensible text query are eligible:
  - caption present, 3..60 words, ASCII;
  - caption is not just the template name.

Each template gets a share proportional to its size in the full dataset
(at least --min-per-template), then the sample is split into dev/test
stratified by template as well.

Output: eval/memes_sample.jsonl (committed to git, small).

Example:
    python scripts/make_val_sample.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from memesearch.paths import data_dir

ROOT = Path(__file__).resolve().parents[1]


def norm(s: pd.Series) -> pd.Series:
    return s.str.lower().str.replace(r"[^a-z ]", "", regex=True).str.strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=None, help="data folder (default: auto-detect, see memesearch.paths)")
    p.add_argument("--n", type=int, default=2000, help="total memes in the sample")
    p.add_argument("--min-per-template", type=int, default=3)
    p.add_argument("--test-share", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)  # eval/memes_sample.jsonl was built with 42
    p.add_argument("--out", type=Path, default=ROOT / "eval" / "memes_sample.jsonl")
    args = p.parse_args()
    args.data = args.data or data_dir()

    df = pd.read_parquet(args.data / "memes.parquet")
    full_counts = df["template"].value_counts()

    ok = (df["has_text"] & df["is_ascii"] & df["text_words"].between(3, 60)
          & (norm(df["text"]) != norm(df["template_name"])))
    pool = df[ok]
    print(f"memes: {len(df)}, eligible: {len(pool)}")

    # proportional to the FULL dataset, so the sample mirrors what is searched
    quota = (full_counts / full_counts.sum() * args.n).round().astype(int).clip(lower=args.min_per_template)
    rng = np.random.default_rng(args.seed)
    parts = []
    for template, k in quota.items():
        g = pool[pool["template"] == template]
        k = min(k, len(g))
        parts.append(g.sample(k, random_state=int(rng.integers(2**31))))
    sample = pd.concat(parts)

    # dev/test split inside each template
    sample["split"] = "dev"
    for _, g in sample.groupby("template"):
        n_test = int(round(len(g) * args.test_share))
        test_idx = g.sample(n_test, random_state=args.seed).index
        sample.loc[test_idx, "split"] = "test"

    cols = ["id", "template", "template_name", "template_alt_names", "boxes", "text",
            "post_title", "votes", "views", "image_path", "url", "split"]
    sample = sample[cols].sort_values(["split", "template", "id"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_json(args.out, orient="records", lines=True, force_ascii=False)
    print(f"sample: {len(sample)} memes, {sample['template'].nunique()} templates -> {args.out}")
    print(sample["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
