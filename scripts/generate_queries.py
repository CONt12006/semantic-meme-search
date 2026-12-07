#!/usr/bin/env python3
"""Generate search queries for the validation memes with Claude.

For every meme in eval/memes_sample.jsonl the model writes three English
queries of different kinds:

  situation  a natural description of the situation or joke, without the
             caption's distinctive words and without the template name;
  keywords   2-5 words a user would type, without the template name;
  template   names the meme template (or a common nickname) plus the topic.

The meme the query was written for is its relevant answer (grade 2).

Outputs (committed to git):
    eval/queries.jsonl   qid, meme_id, split, type, query, overlap
    eval/qrels.tsv       qid <TAB> meme_id <TAB> grade

Raw model answers are cached in eval/.cache/ so the script can be stopped and
re-run without paying twice.

Needs Anthropic credentials (ANTHROPIC_API_KEY or `ant auth login`).

Example:
    python scripts/generate_queries.py --limit 40      # try on 40 memes first
    python scripts/generate_queries.py                 # all memes
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import anthropic
from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
TYPES = ("situation", "keywords", "template")

SYSTEM = """You write search queries for evaluating a meme search engine.

You get a list of memes. Each has a template (the base picture, e.g. "Distracted Boyfriend"),
the caption text written on the picture (text boxes separated by " | "), and sometimes a post title.

For EVERY meme write three different English queries that a real person might type
when they want to find exactly this meme:

1. "situation": describe the situation, feeling or joke the meme is about, in plain words,
   6-15 words. Paraphrase: do not reuse the caption's distinctive words or names, and do not
   mention the template. Example: caption "ME | 3AM | ONE MORE EPISODE" ->
   "staying up way too late binge watching a series".
2. "keywords": 2-5 words, the topic as someone would type it into a search box.
   No template name. Example: "binge watching at night".
3. "template": mention the meme template by its name or a common nickname, plus the topic,
   4-10 words. Example: "drake meme sleep vs netflix".

Rules:
- lower case, no quotes, no hashtags, no emojis;
- if the caption is unclear, still write your best guess about its meaning;
- keep the meme ids exactly as given and return one entry per meme."""


class MemeQueries(BaseModel):
    meme_id: str
    situation: str
    keywords: str
    template: str


class Batch(BaseModel):
    memes: list[MemeQueries]


SCHEMA = {
    "type": "object",
    "properties": {
        "memes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {k: {"type": "string"} for k in ("meme_id", *TYPES)},
                "required": ["meme_id", *TYPES],
                "additionalProperties": False,
            },
        }
    },
    "required": ["memes"],
    "additionalProperties": False,
}

WORD = re.compile(r"[a-z0-9']+")
STOP = set("""a an the and or of to in on at for with is are was were be been it its this that these those
i me my you your he she they we our us them his her him what when who how why do does did not no
so if as by from just like get got have has had will would can could all about up out""".split())


def content_words(s: str) -> set[str]:
    return {w for w in WORD.findall(s.lower()) if w not in STOP and len(w) > 1}


def overlap(query: str, caption: str) -> float:
    """Share of the query's content words that also appear in the caption."""
    q = content_words(query)
    return round(len(q & content_words(caption)) / len(q), 3) if q else 0.0


def describe(m: dict) -> str:
    lines = [f"meme_id: {m['id']}", f"template: {m['template_name']}"]
    if m.get("template_alt_names"):
        lines.append(f"template nicknames: {m['template_alt_names']}")
    lines.append(f"caption: {m['text']}")
    if m.get("post_title") and m["post_title"].lower() != m["template_name"].lower():
        lines.append(f"post title: {m['post_title']}")
    return "\n".join(lines)


def ask(client: anthropic.Anthropic, model: str, effort: str, memes: list[dict]) -> list[MemeQueries]:
    prompt = "Memes:\n\n" + "\n\n".join(describe(m) for m in memes)
    resp = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"refused: {resp.stop_details}")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("hit max_tokens")
    text = next(b.text for b in resp.content if b.type == "text")
    batch = Batch.model_validate_json(text)
    want = {m["id"] for m in memes}
    got = {q.meme_id for q in batch.memes}
    if want != got:
        raise RuntimeError(f"meme ids mismatch: missing {want - got}, extra {got - want}")
    return batch.memes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=Path, default=EVAL / "memes_sample.jsonl")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--limit", type=int, default=0, help="only the first N memes (for a trial run)")
    args = p.parse_args()

    memes = [json.loads(line) for line in args.sample.open(encoding="utf-8")]
    if args.limit:
        memes = memes[: args.limit]

    cache_dir = EVAL / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"queries_{args.model}.jsonl"
    done: dict[str, dict] = {}
    if cache_file.exists():
        for line in cache_file.open(encoding="utf-8"):
            r = json.loads(line)
            done[r["meme_id"]] = r

    todo = [m for m in memes if m["id"] not in done]
    print(f"memes: {len(memes)}, cached: {len(memes) - len(todo)}, to generate: {len(todo)}", flush=True)

    client = anthropic.Anthropic()
    with cache_file.open("a", encoding="utf-8") as cache:
        for i in range(0, len(todo), args.batch_size):
            chunk = todo[i : i + args.batch_size]
            for attempt in range(3):
                try:
                    result = ask(client, args.model, args.effort, chunk)
                    break
                except (RuntimeError, ValidationError, anthropic.APIConnectionError,
                        anthropic.RateLimitError, anthropic.InternalServerError) as e:
                    print(f"  batch {i // args.batch_size}: attempt {attempt + 1} failed: {e}", flush=True)
                    time.sleep(5 * (attempt + 1))
            else:
                print(f"  batch {i // args.batch_size}: skipped", flush=True)
                continue
            for q in result:
                r = q.model_dump()
                done[r["meme_id"]] = r
                cache.write(json.dumps(r, ensure_ascii=False) + "\n")
            cache.flush()
            print(f"[{min(i + args.batch_size, len(todo))}/{len(todo)}]", flush=True)

    queries, qrels = [], []
    for m in memes:
        r = done.get(m["id"])
        if not r:
            continue
        for t in TYPES:
            q = r[t].strip().lower()
            qid = f"{m['id']}-{t}"
            queries.append({"qid": qid, "meme_id": m["id"], "split": m["split"], "type": t,
                            "query": q, "overlap": overlap(q, m["text"])})
            qrels.append(f"{qid}\t{m['id']}\t2")

    with (EVAL / "queries.jsonl").open("w", encoding="utf-8") as fh:
        for q in queries:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    (EVAL / "qrels.tsv").write_text("qid\tmeme_id\tgrade\n" + "\n".join(qrels) + "\n", encoding="utf-8")
    missing = len(memes) - len({q["meme_id"] for q in queries})
    print(f"queries: {len(queries)} for {len(memes) - missing} memes ({missing} missing) -> {EVAL}")
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
