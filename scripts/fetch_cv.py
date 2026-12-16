#!/usr/bin/env python3
"""Fetch N audio clips per language from fsicoli/common_voice_22_0 (HF).

The dataset stores audio as per-language tar shards under
audio/{lang}/{split}/*.tar. We download shards until we have enough clips,
extract CLIPS_PER_LANG random files into eval_data/scripted/{lang}/.

Usage: python fetch_cv.py [lang ...]   (default: curated list)
"""
import json
import random
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REPO = "fsicoli/common_voice_22_0"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
OUT = Path(__file__).resolve().parent.parent.parent / "eval_data" / "scripted"
CLIPS_PER_LANG = 40
MAX_SHARDS_PER_LANG = 3

LANGS = [
    # Indic
    "en", "hi", "mr", "bn", "ta", "ml", "or", "as", "sat", "ur",
    # Europe
    "de", "fr", "es", "it", "pt", "nl", "pl", "cs", "sk", "sl", "sr",
    "ru", "uk", "bg", "el", "tr", "hu", "ro", "fi", "da", "et", "lv",
    "lt", "is",
    # Asia
    "ja", "ko", "zh", "yue", "vi", "th", "id", "fa", "he", "ar",
    # Africa / other
    "sw", "am", "ha", "yo", "ig",
]


def listdir(path: str):
    with urllib.request.urlopen(f"{API}/{path}") as r:
        return json.load(r)


def tar_urls(lang: str):
    urls = []
    for split in ("train", "dev", "test", "other", "invalidated"):
        try:
            for f in listdir(f"audio/{lang}/{split}"):
                if f["path"].endswith(".tar"):
                    urls.append(
                        f"https://huggingface.co/datasets/{REPO}/resolve/main/{f['path']}"
                    )
        except Exception:
            continue
    return urls


def fetch_lang(lang: str):
    dest = OUT / lang
    dest.mkdir(parents=True, exist_ok=True)
    existing = list(dest.glob("*.mp3"))
    if len(existing) >= CLIPS_PER_LANG:
        print(f"[{lang}] already have {len(existing)} clips, skip")
        return

    clips = []
    with tempfile.TemporaryDirectory() as td:
        for url in tar_urls(lang)[:MAX_SHARDS_PER_LANG]:
            tar_path = Path(td) / url.rsplit("/", 1)[-1]
            print(f"[{lang}] downloading {tar_path.name} ...", flush=True)
            try:
                urllib.request.urlretrieve(url, tar_path)
            except Exception as e:
                print(f"[{lang}] download failed: {e}")
                continue
            with tarfile.open(tar_path) as tf:
                members = [m for m in tf.getmembers() if m.name.endswith(".mp3")]
                random.shuffle(members)
                for m in members:
                    if len(clips) >= CLIPS_PER_LANG:
                        break
                    out = dest / f"{lang}-{len(clips):03d}.mp3"
                    with tf.extractfile(m) as src, open(out, "wb") as dst:
                        dst.write(src.read())
                    clips.append(out)
            tar_path.unlink()
            if len(clips) >= CLIPS_PER_LANG:
                break

    print(f"[{lang}] done: {len(clips)} clips")


def main():
    langs = sys.argv[1:] or LANGS
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        try:
            fetch_lang(lang)
        except Exception as e:
            print(f"[{lang}] ERROR: {e}")


if __name__ == "__main__":
    main()
