#!/usr/bin/env python3
"""Clean the downloaded ImgFlip575K metadata into memes.parquet.

Steps:
  1. drop memes whose image is gone from imgflip (listed in failed.tsv);
  2. clean caption boxes: unicode NFKC, straight quotes, collapsed whitespace,
     empty boxes removed; joined into a single `text` field;
  3. drop exact duplicates (same template + same lower-cased text),
     keeping the copy with the most votes, then views;
  4. add template names, a chronological id and simple text statistics.

Outputs (next to the input metadata):
    memes.parquet           one row per meme
    templates.parquet       one row per template with meme counts
    cleaning_report.json    how many rows each step removed

Example:
    python scripts/prepare_data.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from pathlib import Path

import pandas as pd

from memesearch.paths import data_dir

QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"', "„": '"', "‟": '"'})
SPACES = re.compile(r"\s+")


def clean_box(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").translate(QUOTES)
    return SPACES.sub(" ", s).strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=None, help="data folder (default: auto-detect, see memesearch.paths)")
    p.add_argument("--check-images", action="store_true",
                   help="also stat every image file and drop rows whose file is missing (slow on a flash drive)")
    args = p.parse_args()
    args.data = args.data or data_dir()
    data = args.data
    report: dict[str, int] = {}

    df = pd.read_json(data / "metadata.jsonl", lines=True, dtype={"id": str})
    report["raw"] = len(df)

    # 1. images that could not be downloaded
    failed = pd.read_csv(data / "failed.tsv", sep="\t", header=None, names=["url", "status"])
    df = df[~df["url"].isin(set(failed["url"]))]
    report["dropped_image_gone"] = report["raw"] - len(df)
    if args.check_images:
        exists = df["image_path"].map(lambda r: (data / r).is_file())
        report["dropped_image_missing"] = int((~exists).sum())
        df = df[exists]

    # 2. captions
    df["boxes"] = df["boxes"].map(lambda bs: [c for c in (clean_box(b) for b in bs) if c])
    df["n_boxes"] = df["boxes"].str.len()
    df["text"] = df["boxes"].map(" | ".join)
    df["has_text"] = df["n_boxes"] > 0
    df["text_chars"] = df["text"].str.len()
    df["text_words"] = df["text"].str.split().str.len().fillna(0).astype(int)
    df["is_upper"] = df["text"].str.upper() == df["text"]
    df["is_ascii"] = df["text"].map(str.isascii)

    # 3. duplicates inside a template
    before = len(df)
    df["_key"] = df["text"].str.lower()
    df = (df.sort_values(["votes", "views"], ascending=False)
            .drop_duplicates(["template", "_key"])
            .drop(columns="_key"))
    report["dropped_duplicates"] = before - len(df)

    # 4. template info, chronology
    tmpl = pd.read_json(data / "templates.jsonl", lines=True, dtype={"template_id": str})
    tmpl["template_name"] = tmpl["title"].str.replace(r"\s*Meme Template$", "", regex=True)
    df = df.merge(tmpl[["template", "template_id", "template_name", "alternative_names"]]
                  .rename(columns={"alternative_names": "template_alt_names"}),
                  on="template", how="left")
    df = df.rename(columns={"title": "post_title"})
    df["title_is_custom"] = df["post_title"].str.lower() != df["template_name"].str.lower()
    # imgflip ids are base36 counters, so they grow with time
    df["id_num"] = df["id"].map(lambda s: int(s, 36))
    df = df.sort_values("id_num").reset_index(drop=True)

    cols = ["id", "id_num", "template", "template_id", "template_name", "template_alt_names",
            "boxes", "n_boxes", "text", "has_text", "text_chars", "text_words", "is_upper", "is_ascii",
            "post_title", "title_is_custom", "author", "views", "votes", "url", "post", "image_path"]
    df = df[cols]
    report["final"] = len(df)
    report["final_without_text"] = int((~df["has_text"]).sum())

    counts = df["template"].value_counts().rename("n_memes")
    tmpl = tmpl.merge(counts, left_on="template", right_index=True, how="left")
    tmpl["n_memes"] = tmpl["n_memes"].fillna(0).astype(int)

    for name, frame in (("memes.parquet", df), ("templates.parquet", tmpl)):
        tmp = data / (name + ".part")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, data / name)
    (data / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
