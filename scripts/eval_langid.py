"""Evaluation harness for the language-ID predictor.

Runs the configured predictor (PREDICTOR env var) over a labeled eval set
laid out as  <dir>/<lang>/*.wav|mp3  and reports accuracy, per-language
breakdown, confusion pairs, confidence stats and latency.

Usage (from repo root):
    PREDICTOR=voxlingua python scripts/eval_langid.py \
        --eval-dir ../eval_data/eval_set --limit 40

    # also score the synthesized code-switched set:
    PREDICTOR=voxlingua python scripts/eval_langid.py \
        --eval-dir ../eval_data/mixed --limit 200
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app.audio import assess_quality, load_audio, normalize_level, trim_silence
from app.inference import build_predictor
from app.models import Attribute

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}


def iter_clips(eval_dir: Path, limit: int):
    for lang_dir in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
        clips = [p for p in sorted(lang_dir.iterdir()) if p.suffix.lower() in AUDIO_EXTS]
        yield lang_dir.name, clips[:limit]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=40, help="max clips per language")
    ap.add_argument(
        "--out", type=Path,
        default=Path(__file__).resolve().parent.parent
        / "eval" / "results" / "eval_results.json",
        help="write per-clip results JSON here",
    )
    args = ap.parse_args()

    predictor = build_predictor()
    rows = []
    t_all = time.perf_counter()

    for true_lang, clips in iter_clips(args.eval_dir, args.limit):
        for clip in clips:
            raw = clip.read_bytes()
            try:
                wave, sr = load_audio(raw)
                wave = trim_silence(wave, sr)
                quality = assess_quality(wave, sr)
            except Exception:
                rows.append({"file": str(clip), "true": true_lang,
                             "pred": "DECODE_ERROR", "conf": 0.0, "ms": 0})
                continue
            t0 = time.perf_counter()
            if quality == "insufficient":
                attrs = {"language": Attribute()}
            else:
                attrs = predictor.predict(normalize_level(wave, sr), sr)
            ms = (time.perf_counter() - t0) * 1000
            lang = attrs["language"]
            rows.append({
                "file": str(clip), "true": true_lang,
                "pred": lang.prediction or "unknown",
                "conf": round(lang.confidence, 4), "ms": round(ms, 1),
                "quality": quality,
            })
        print(f"  {true_lang}: {len(clips)} clips done", flush=True)

    # ---- report ----
    correct = [r for r in rows if r["pred"] == r["true"]]
    total = len(rows)
    acc = len(correct) / total if total else 0.0
    lat = [r["ms"] for r in rows if r["ms"]]
    qualities = Counter(r.get("quality", "?") for r in rows)

    answered = [r for r in rows if r["pred"] not in ("unknown", "DECODE_ERROR", "")]
    acc_answered = (
        sum(1 for r in answered if r["pred"] == r["true"]) / len(answered)
        if answered else 0.0
    )
    coverage = len(answered) / total if total else 0.0

    # per-language precision / recall / F1
    tp, fp, fn = Counter(), Counter(), Counter()
    per_lang = defaultdict(lambda: [0, 0])
    confusions = Counter()
    for r in rows:
        t, p = r["true"], r["pred"]
        per_lang[t][1] += 1
        if p == t:
            tp[t] += 1
            per_lang[t][0] += 1
        else:
            fn[t] += 1
            if p not in ("unknown", "DECODE_ERROR", ""):
                fp[p] += 1
                confusions[(t, p)] += 1

    def prf(lang):
        p = tp[lang] / (tp[lang] + fp[lang]) if tp[lang] + fp[lang] else 0.0
        r = tp[lang] / (tp[lang] + fn[lang]) if tp[lang] + fn[lang] else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f

    # confidence calibration (ECE over 10 bins)
    ece, bins = 0.0, []
    conf_rows = [r for r in rows if r["pred"] not in ("DECODE_ERROR", "")]
    for i in range(10):
        lo, hi = i / 10, (i + 1) / 10
        bucket = [r for r in conf_rows if lo <= r["conf"] < hi or (i == 9 and r["conf"] == 1.0)]
        if not bucket:
            continue
        conf = np.mean([r["conf"] for r in bucket])
        acc_b = np.mean([1.0 if r["pred"] == r["true"] else 0.0 for r in bucket])
        ece += len(bucket) / len(conf_rows) * abs(conf - acc_b)
        bins.append((f"{lo:.1f}-{hi:.1f}", len(bucket), round(conf, 3), round(acc_b, 3)))

    print(f"\n=== {args.eval_dir} ===")
    print(f"clips={total}  accuracy={acc:.1%}  "
          f"coverage={coverage:.1%} (answered)  acc-on-answered={acc_answered:.1%}")
    print(f"ECE={ece:.3f}  "
          f"latency avg={np.mean(lat):.0f}ms p50={np.percentile(lat, 50):.0f}ms "
          f"p95={np.percentile(lat, 95):.0f}ms")
    print("audio_quality:", dict(qualities))
    print("\ncalibration (conf bin -> n, mean_conf, accuracy):")
    for b in bins:
        print(f"  {b[0]:8s} n={b[1]:4d}  conf={b[2]}  acc={b[3]}")
    print("\nper-language (P/R/F1):")
    for lang in sorted(per_lang):
        c, n = per_lang[lang]
        p, r, f = prf(lang)
        print(f"  {lang:6s} {c:3d}/{n:<3d}  acc={c / n:.0%}  "
              f"P={p:.2f} R={r:.2f} F1={f:.2f}")
    print("\ntop confusions (true -> pred):")
    for (t, p), n in confusions.most_common(15):
        print(f"  {t} -> {p}: {n}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "eval_dir": str(args.eval_dir), "clips": total,
        "accuracy": acc,
        "coverage_answered": coverage,
        "accuracy_on_answered": acc_answered,
        "ece": ece,
        "latency_avg_ms": float(np.mean(lat)),
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "quality": dict(qualities),
        "rows": rows,
    }, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
