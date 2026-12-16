#!/usr/bin/env python3
"""Fetch N clips per language from fixie-ai/common_voice_17_0 (parquet shards).

Audio is embedded as mp3 bytes in the `audio` column. Usage:
    python fetch_cv17.py te sv-SE ...
Output: eval_data/scripted/{lang}/{lang}-NNN.mp3  (sv-SE -> sv dir)
"""
import io
import json
import random
import sys
import urllib.request
from pathlib import Path

import pandas as pd

REPO = "fixie-ai/common_voice_17_0"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/{sys.argv[1]}?recursive=true"
OUT = Path(__file__).resolve().parent.parent.parent / "eval_data" / "scripted"
CLIPS_PER_LANG = 40


def parquet_urls(config: str, split: str = "train"):
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main/{config}?recursive=true"
    with urllib.request.urlopen(url) as r:
        files = json.load(r)
    return [
        f"https://huggingface.co/datasets/{REPO}/resolve/main/{f['path']}"
        for f in files
        if f["path"].endswith(".parquet") and f"/{split}/" in f["path"]
    ]


def fetch(config: str):
    lang = {"sv-SE": "sv"}.get(config, config)
    dest = OUT / lang
    dest.mkdir(parents=True, exist_ok=True)
    have = len(list(dest.glob("*.mp3")))
    if have >= CLIPS_PER_LANG:
        print(f"[{lang}] already have {have}, skip")
        return

    urls = parquet_urls(config)
    random.shuffle(urls)
    n = have
    for u in urls:
        if n >= CLIPS_PER_LANG:
            break
        try:
            df = pd.read_parquet(
                io.BytesIO(urllib.request.urlopen(u).read())
            )
        except Exception as e:
            print(f"[{lang}] parquet fail {u}: {e}")
            continue
        rows = df.sample(frac=1).to_dict("records")
        for row in rows:
            if n >= CLIPS_PER_LANG:
                break
            audio = row.get("audio") or {}
            b = audio.get("bytes") if isinstance(audio, dict) else None
            if not b:
                continue
            (dest / f"{lang}-{n:03d}.mp3").write_bytes(b)
            n += 1
    print(f"[{lang}] done: {n} clips ({len(urls)} parquets seen)")


if __name__ == "__main__":
    for cfg in sys.argv[1:]:
        try:
            fetch(cfg)
        except Exception as e:
            print(f"[{cfg}] ERROR: {e}")
