#!/usr/bin/env python3
"""Build eval_data/eval_set/{lang}/*.mp3 — the labeled eval corpus.

Sources:
  - eval_data/scripted/{lang}/*.mp3      (Common Voice scripted, ~50 langs)
  - SPS v1.0 shared-task locales         (spontaneous; only model-supported kept)
  - user's SPS v6.0 English corpus       (spontaneous en)

Only languages the VoxLingua107 model can output are included.
"""
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent / "eval_data"
SCRIPTED = ROOT / "scripted"
EVAL = ROOT / "eval_set"
SPS_V1 = ROOT / "sps/mcv-sps-st-09-2025"
SPS_EN_V6 = ROOT.parent / "voice-attribute-assessment/sps-corpus-6.0-2026-12-04-en/audios"

CLIPS = 40
# scripted dir name -> model label (dirs that differ from ISO code)
DIR_TO_LABEL = {
    "zh-CN": "zh", "zh-HK": "zh", "zh-TW": "zh",
    "pa-IN": "pa", "ne-NP": "ne", "hy-AM": "hy",
    "nb-NO": "no", "nn-NO": "nn", "sv": "sv",
    # model emits legacy ISO codes
    "he": "iw",
}
# SPS v1.0 locale dir suffix -> model label (only supported ones)
SPS_MAP = {"sco": "sco", "el-CY": "el"}


def sample_into(src_dir: Path, dest: Path, n: int, prefix: str):
    dest.mkdir(parents=True, exist_ok=True)
    files = sorted(src_dir.glob("*.mp3"))
    random.shuffle(files)
    for i, f in enumerate(files[:n]):
        shutil.copy2(f, dest / f"{prefix}-{i:03d}.mp3")
    return min(n, len(files))


def main():
    EVAL.mkdir(exist_ok=True)
    random.seed(42)

    # 1. scripted languages (dir name mapped to model label)
    for d in sorted(SCRIPTED.iterdir()):
        if not d.is_dir():
            continue
        label = DIR_TO_LABEL.get(d.name, d.name)
        got = sample_into(d, EVAL / label, CLIPS, d.name)
        print(f"scripted {d.name}->{label}: {got}")

    # 2. SPS v1.0 supported locales
    for loc, label in SPS_MAP.items():
        src = SPS_V1 / f"sps-corpus-1.0-2025-09-05-{loc}" / "audios"
        if src.is_dir():
            got = sample_into(src, EVAL / label, CLIPS, f"sps-{loc}")
            print(f"sps-v1 {loc}->{label}: {got}")

    # 3. user's spontaneous English v6.0
    if SPS_EN_V6.is_dir():
        got = sample_into(SPS_EN_V6, EVAL / "en", CLIPS, "sps-en")
        print(f"sps-v6 en: {got}")

    total = sum(len(list(d.glob('*.mp3'))) for d in EVAL.iterdir() if d.is_dir())
    print(f"\nTotal: {total} clips across {len([d for d in EVAL.iterdir() if d.is_dir()])} languages")


if __name__ == "__main__":
    main()
