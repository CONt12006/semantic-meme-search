#!/usr/bin/env python3
"""Check that this machine is ready to work on the project.

Checks Python and packages, finds the data folder, reads memes.parquet,
opens a few random images, looks at the validation files and runs the tests.

Example:
    python scripts/check_setup.py
    python scripts/check_setup.py --data /path/to/data
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["numpy", "pandas", "pyarrow", "scipy", "matplotlib", "seaborn", "PIL", "requests",
            "pytest", "memesearch"]

ok_all = True


def report(ok: bool, what: str, detail: str = "") -> None:
    global ok_all
    ok_all &= ok
    print(f"[{'OK' if ok else 'FAIL'}] {what}" + (f": {detail}" if detail else ""))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=None, help="data folder (default: auto-detect)")
    p.add_argument("--images", type=int, default=20, help="how many random images to open")
    args = p.parse_args()

    v = sys.version_info
    report(v >= (3, 10), "Python", f"{v.major}.{v.minor}.{v.micro} ({sys.executable})")
    if sys.prefix == sys.base_prefix:
        print("       note: not inside a virtual environment")

    missing = []
    for name in PACKAGES:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    report(not missing, "packages", "missing " + ", ".join(missing) if missing else "all installed")
    search_missing = []
    for name in ("sklearn", "torch", "sentence_transformers", "threadpoolctl"):
        try:
            importlib.import_module(name)
        except ImportError:
            search_missing.append(name)
    if search_missing:
        print("[--] search packages missing: " + ", ".join(search_missing)
              + " (needed for scripts/run_full.py and the demo: pip install -r requirements-full.txt)")
    else:
        print("[OK] search packages: torch, sentence-transformers, scikit-learn")
    if "memesearch" in missing:
        print("       run: pip install -e .")
    if missing and missing != ["memesearch"]:
        print("       run: pip install -r requirements-full.txt -r requirements.txt")
        sys.exit(1)

    from memesearch.paths import data_dir

    data = args.data or data_dir()
    report(data.is_dir(), "data folder", str(data))
    if not data.is_dir():
        print("       plug in the drive or set MEMES_DATA=/path/to/semantic-meme-search/data")
        sys.exit(1)

    import pandas as pd
    from PIL import Image

    parquet = data / "memes.parquet"
    df = None
    if parquet.is_file():
        df = pd.read_parquet(parquet)
        report(len(df) > 500_000, "memes.parquet", f"{len(df):,} memes, {df['template'].nunique()} templates")
    else:
        report(False, "memes.parquet", "not found: run scripts/prepare_data.py --data <data>")

    if df is not None and args.images:
        sample = df.sample(min(args.images, len(df)), random_state=random.randint(0, 10**6))
        bad = []
        for rel in sample["image_path"]:
            try:
                with Image.open(data / rel) as im:
                    im.load()
            except OSError as e:
                bad.append(f"{rel} ({e})")
        report(not bad, "images", f"{len(sample) - len(bad)}/{len(sample)} random images open"
               + (f"; first error: {bad[0]}" if bad else ""))

    tmpl = data / "templates"
    n_tmpl = len(list(tmpl.glob("*"))) if tmpl.is_dir() else 0
    report(n_tmpl >= 99, "template images", f"{n_tmpl} files")

    for name in ("search_queries.jsonl", "full_qrels.tsv", "extra_labels.jsonl", "memes_sample.jsonl"):
        f = ROOT / "eval" / name
        if f.is_file():
            n = sum(1 for _ in f.open(encoding="utf-8"))
            print(f"[OK] eval/{name}: {n} lines")
        else:
            print(f"[--] eval/{name}: not created yet")

    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    report(r.returncode == 0, "tests", (r.stdout.strip().splitlines() or ["no output"])[-1])

    if (data / "cleaning_report.json").is_file():
        print("       cleaning report:", json.loads((data / "cleaning_report.json").read_text()))
    print("\nAll good." if ok_all else "\nSomething is missing, see FAIL lines above.")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
