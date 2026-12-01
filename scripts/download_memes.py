#!/usr/bin/env python3
"""Download ImgFlip575K meme images and template images.

Reads the JSON files from a clone of https://github.com/schesa/ImgFlip575K_Dataset
and saves:

    <out>/images/<Template>/<meme_id>.jpg   rendered memes
    <out>/templates/<Template>.jpg          blank templates
    <out>/metadata.jsonl                    one record per meme (caption, votes, path, ...)
    <out>/templates.jsonl                   one record per template
    <out>/failed.tsv                        urls that could not be downloaded

The script is resumable: files that already exist are skipped, so it can be
stopped and started again at any time.

Example:
    python scripts/download_memes.py \
        --dataset /media/cont1/FLASH128/semantic-meme-search/ImgFlip575K_Dataset \
        --out /media/cont1/FLASH128/semantic-meme-search/data
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) semantic-meme-search-downloader/1.0"
RETRY_STATUS = {429, 500, 502, 503, 504}
GONE_STATUS = {403, 404, 410}

_local = threading.local()


def session() -> requests.Session:
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = USER_AGENT
        s.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=4))
        _local.session = s
    return s


def safe_name(name: str) -> str:
    """File name that is valid on exFAT/NTFS as well as ext4."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "_"


def to_int(value) -> int | None:
    try:
        return int(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def meme_id(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1].rsplit(".", 1)[0]


def download(url: str, dest: Path, retries: int, timeout: float) -> tuple[str, int]:
    """Returns (status, bytes). status: ok | skip | gone | error:<reason>."""
    if dest.exists() and dest.stat().st_size > 0:
        return "skip", 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    reason = "unknown"
    for attempt in range(retries):
        try:
            r = session().get(url, timeout=timeout)
            if r.status_code == 200:
                if not r.headers.get("content-type", "").startswith("image/") or not r.content:
                    return f"error:not-image:{r.headers.get('content-type', '')}", 0
                tmp.write_bytes(r.content)
                os.replace(tmp, dest)
                return "ok", len(r.content)
            if r.status_code in GONE_STATUS:
                return "gone", 0
            reason = f"http-{r.status_code}"
            if r.status_code not in RETRY_STATUS:
                break
            wait = float(r.headers.get("retry-after", 0) or 0) or 2 ** attempt * 2
        except requests.RequestException as e:
            reason = type(e).__name__
            wait = 2 ** attempt
        time.sleep(min(wait, 60))
    tmp.unlink(missing_ok=True)
    return f"error:{reason}", 0


def build_records(dataset: Path, out: Path):
    memes_dir = dataset / "dataset" / "memes"
    tmpl_dir = dataset / "dataset" / "templates"
    if not memes_dir.is_dir():
        sys.exit(f"Not found: {memes_dir}. Pass --dataset pointing at the ImgFlip575K_Dataset clone.")

    memes, templates = [], []
    for f in sorted(memes_dir.glob("*.json")):
        template = f.stem
        folder = safe_name(template)
        for m in json.loads(f.read_text(encoding="utf-8")):
            url = m["url"]
            ext = url.rsplit(".", 1)[-1].lower()
            mid = meme_id(url)
            meta = m.get("metadata", {})
            memes.append({
                "id": mid,
                "template": template,
                "url": url,
                "post": m.get("post"),
                "boxes": m.get("boxes", []),
                "title": meta.get("title"),
                "author": meta.get("author"),
                "views": to_int(meta.get("views")),
                "votes": to_int(meta.get("img-votes")),
                "image_path": f"images/{folder}/{mid}.{ext}",
            })
        tf = tmpl_dir / f.name
        if tf.exists():
            t = json.loads(tf.read_text(encoding="utf-8"))
            ext = t["template_url"].rsplit(".", 1)[-1].lower()
            templates.append({
                "template": template,
                "template_id": t.get("template_id"),
                "title": t.get("title"),
                "alternative_names": t.get("alternative_names", ""),
                "url": t["template_url"],
                "image_path": f"templates/{folder}.{ext}",
            })
    return memes, templates


def write_jsonl(path: Path, rows) -> None:
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True, help="path to ImgFlip575K_Dataset clone")
    p.add_argument("--out", type=Path, required=True, help="output folder (e.g. on the flash drive)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--limit", type=int, default=0, help="download only the first N memes (for testing)")
    p.add_argument("--no-templates", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    memes, templates = build_records(args.dataset, args.out)
    write_jsonl(args.out / "metadata.jsonl", memes)
    write_jsonl(args.out / "templates.jsonl", templates)
    print(f"{len(memes)} memes, {len(templates)} templates -> {args.out}", flush=True)

    jobs = [] if args.no_templates else [(t["url"], t["image_path"]) for t in templates]
    jobs += [(m["url"], m["image_path"]) for m in (memes[: args.limit] if args.limit else memes)]

    stats = {"ok": 0, "skip": 0, "gone": 0, "error": 0}
    total_bytes = 0
    start = last = time.time()
    failed_path = args.out / "failed.tsv"
    with failed_path.open("w", encoding="utf-8") as failed, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(download, url, args.out / rel, args.retries, args.timeout): url for url, rel in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            status, n = fut.result()
            key = status.split(":", 1)[0]
            stats[key] += 1
            total_bytes += n
            if key in ("gone", "error"):
                failed.write(f"{futures[fut]}\t{status}\n")
                failed.flush()
            now = time.time()
            if now - last >= 10 or i == len(jobs):
                last = now
                fetched = stats["ok"] + stats["gone"] + stats["error"]
                rate = fetched / max(now - start, 1e-9)
                eta = (len(jobs) - i) / rate / 60 if rate else float("inf")
                print(
                    f"[{i}/{len(jobs)}] ok={stats['ok']} skip={stats['skip']} gone={stats['gone']} "
                    f"err={stats['error']} | {total_bytes / 2**20:.0f} MB | {rate:.1f}/s | ETA {eta:.0f} min",
                    flush=True,
                )
    print("done:", stats)


if __name__ == "__main__":
    main()
