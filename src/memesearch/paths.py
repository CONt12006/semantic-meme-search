"""Where the data lives.

The images (~34 GB) do not fit in git, so they live outside the repo, usually on
an external drive. The data folder is found in this order:

1. the MEMES_DATA environment variable;
2. `semantic-meme-search/data` on a drive labelled FLASH128
   (Linux /media/<user>/, /run/media/<user>/, macOS /Volumes/, Windows D:..Z:);
3. `data/` inside the repo.
"""

from __future__ import annotations

import os
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUBDIR = Path("semantic-meme-search") / "data"
DRIVE_LABEL = "FLASH128"


def _candidates() -> list[Path]:
    out: list[Path] = []
    for base in (Path("/media"), Path("/run/media")):
        if base.is_dir():
            out += sorted(base.glob(f"*/{DRIVE_LABEL}"))
    out.append(Path("/Volumes") / DRIVE_LABEL)
    if os.name == "nt":
        out += [Path(f"{d}:/") for d in string.ascii_uppercase[3:]]
    return [p / SUBDIR for p in out]


def data_dir() -> Path:
    env = os.environ.get("MEMES_DATA")
    if env:
        return Path(env).expanduser()
    for p in _candidates():
        try:
            if (p / "memes.parquet").is_file() or (p / "metadata.jsonl").is_file():
                return p
        except OSError:
            continue
    return ROOT / "data"
