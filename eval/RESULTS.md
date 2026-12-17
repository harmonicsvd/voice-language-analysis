# Eval results — language identification

## What this is

I ran the language-ID model against a labeled audio set and measured how
well it performs. This file records what I did and where the model
struggled on this data.

## What I did

**Model.** SpeechBrain's VoxLingua107 (`lang-id-voxlingua107-ecapa`) — a
pretrained model that classifies speech into one of 107 languages. No
training or fine-tuning; this is the model as released.

**Data.** 2,793 audio clips across 71 languages, mostly from Mozilla Common
Voice (read + spontaneous speech). Details and links in `DATASETS.md`. The
audio is not committed — only the scripts that fetch it.

**How each clip was scored.** Every clip went through the production
`/analyze` path: ffmpeg decode → silence trim → quality gate → volume
normalize → inference. Clips the quality gate rejects return `unknown`.

**Command.**

```bash
PREDICTOR=voxlingua python scripts/eval_langid.py \
    --eval-dir ../eval_data/eval_set --limit 40
```

## The numbers

| Metric | Value | Meaning |
|---|---|---|
| Accuracy | 80.4% | correct label / all clips |
| Coverage | 91.7% | clips that got a real answer vs `unknown` |
| Accuracy when answered | 87.7% | correct / committed predictions |
| ECE | 0.050 | confidence vs reality — lower is better |
| Latency | 50ms avg / 87ms p95 | per clip; target was <500ms |

Per-clip output: `eval/results/eval_results.json`.

## Where the model struggled on this eval

The model card already warns about two of these (foreign accents,
low-resource languages) — items 1 and 2 confirm and quantify them. Items
3–6 are what this eval surfaced that the documentation does not mention:
which specific language pairs get confused, the Hindi attractor, the
abstention rate, and where confidence stops being trustworthy.

**1. Accented speech scored badly.** English reached only 42% — the worst
of any major language. The audio was fine; the model's top guesses were
unrelated languages (Pushto, Sindhi, Malay) at low confidence, so it
abstained. VoxLingua107 was trained on YouTube audio and appears to
struggle with L2-accented speech. Accented speech in any language is
therefore a risk area.

**2. Many nominally-supported languages scored near zero.** Igbo, Kyrgyz,
and Scots were ~0%; Serbian 12%; Bashkir 38%. These labels exist in the
model's 107-class output but produced almost no correct predictions on this
data. Claimed coverage is therefore much larger than verified coverage.

**3. Related languages confuse it reliably.** Errors cluster by family:
Kyrgyz→Kazakh, Azerbaijani→Uzbek, Serbian→Croatian, Czech→Slovak,
Ukrainian→Polish, Urdu→Hindi, Punjabi→Hindi, Marathi→Telugu. These are
systematic, not random — the model cannot reliably separate close
languages.

**4. Hindi is an attractor.** Hindi's precision is 0.62: Punjabi and Urdu
audio frequently gets labeled Hindi even when it isn't. South Asian
language pairs need extra disambiguation the model does not provide.

**5. It abstains on ~8% of audio.** Coverage is 91.7% — on the rest it
returns `unknown` (confidence below threshold or quality-gated). That is
safe behavior, but it means roughly 1 in 12 clips produces no answer.

**6. Confidence is only trustworthy at the extremes.** Predictions above
0.9 are ~95% accurate, but the 0.5–0.9 band is unreliable (45–77% actual
accuracy against 56–86% stated confidence). Mid-range confidence should
not be treated as meaningful.

## Caveats

- Common Voice is cleaner than real phone audio; the quality gate flagged
  35% of clips `degraded`, but real-world accuracy will be lower still.
- 40 clips/language is a sanity sample — per-language numbers are noisy.
- Single-clip eval; the live product smooths over a 5s window, which helps
  stability but cannot fix the failure modes above.
