# Voice Language Analysis

A real-time spoken-language identification service. It accepts caller audio
over HTTP upload or a live microphone stream and returns the detected
language with a confidence score, an audio-quality flag, and processing
latency. Built with FastAPI + SpeechBrain (VoxLingua107).

## What it does

### `POST /analyze` — single audio file

Upload an audio file (`wav`, `mp3`, `m4a`, `webm`, `ogg`, …). The server
decodes it, preprocesses it, runs language identification, and returns:

```json
{
  "language": "hi",
  "confidence": 0.97,
  "gender": "unknown",
  "age_bracket": "unknown",
  "audio_quality": "good",
  "processing_ms": 52.3
}
```

- `language` — ISO code (`hi`, `en`, `ta`, …) or `unknown` when confidence
  falls below the threshold or audio is unusable
- `confidence` — predicted-class probability from the model's softmax,
  0–1 (read as a percentage: 0.97 ≈ 97% sure)
- `audio_quality` — `good` | `degraded` | `insufficient`
- `processing_ms` — end-to-end time including decode + inference
- `gender`, `age_bracket` — reserved contract fields, always `unknown`
  (language is the implemented attribute)

### `WebSocket /stream` — live microphone audio

The browser streams PCM audio (16 kHz mono, float32) continuously. The
server accumulates audio, trims silence, and emits a prediction roughly
every 50 ms of new audio, so the UI updates near-real-time while the caller
is still speaking.

### Web UI

`app/static/` serves a minimal page: upload a file or record from the mic,
and watch the predicted language update live with a confidence bar.

## How it works

```
audio (upload or mic stream)
  → decode to 16 kHz mono      ffmpeg — handles compressed codecs + containers
  → trim silence               edge silence + internal gaps; keeps ≥1.5 s speech
  → quality gate               voiced ratio + RMS → good / degraded / insufficient
  → normalize level            DC removal + RMS scaling
  → VoxLingua107 inference     ECAPA-TDNN, ~50 ms per clip on CPU
  → response                   language + confidence + quality + timing
```

**Model:** SpeechBrain `lang-id-voxlingua107-ecapa` — a pretrained
ECAPA-TDNN trained on VoxLingua107 covering **107 languages**. Public
weights (~86 MB) download once from Hugging Face into `MODEL_CACHE_DIR`;
no API keys required. Apache-2.0 license.

ECAPA-TDNN is a small neural network built for exactly this job: it listens
to the waveform and learns which acoustic patterns belong to which
language — no hand-crafted features needed. Its "attentive pooling" layer
weights clear speech frames higher than silence or noise, which is part of
why it survives real call audio. At ~20M parameters it runs in ~50 ms on a
CPU — fast enough for live streaming without a GPU.

Architecturally it's an encoder + classifier: the ECAPA-TDNN encodes the
clip into a fixed-size embedding (a "voice fingerprint"), and a small
fully-connected head maps that embedding to 107 language scores via
softmax. One forward pass, no decoding — that's where the speed comes
from.

**Language set:** the 107 VoxLingua107 labels, including legacy ISO codes
the model emits (`iw` for Hebrew, `nn` for Nynorsk, `jw`, `in`, `ji`).

### Why the audio pipeline looks like this

The model only accepts clean 16 kHz mono PCM — everything before inference
exists to get real-world call audio into that shape honestly. Three
decisions worth explaining:

**Decode with ffmpeg, not a Python audio lib.** Browsers and phones emit
WebM/Opus, M4A/AAC, MP3, OGG — no single Python package reads them all.
ffmpeg is the one system binary that decodes ~100 codecs/containers to raw
PCM in one subprocess call (~10–30 ms). It's the only non-pip dependency,
which is why it's called out in setup.

**Silence trimming is deliberately conservative.** An energy-based VAD
(25 ms frames, RMS threshold) removes leading/trailing silence and internal
gaps *only* when they're longer than 2 s. Short clips under ~1.5 s of speech
keep their pauses untouched — the model trained on natural speech with
pauses, and aggressively joining fragments creates audio it handles worse.
The goal isn't the shortest clip, it's the most natural one.

**The quality gate decides honesty, not the model.** Before inference,
the pipeline scores duration, RMS energy, clipping ratio, and voiced-frame ratio into
`good` / `degraded` / `insufficient`. Below-threshold audio returns
`unknown` rather than a guess. Then `normalize_level` RMS-normalizes every
surviving clip toward ~−26 dBFS (telephone speech level) with capped gain —
the model always sees consistent loudness whether the caller held the phone
to their face or across the room. dBFS is decibels relative to digital
full-scale: 0 dBFS = loudest possible sample, and the −26 dBFS target sits
in the healthy speech band. These thresholds are tunable constants in
`app/audio.py`, chosen conservatively and documented there.

## Tech stack

| Layer | Technology |
|---|---|
| API framework | FastAPI + Uvicorn (ASGI), Pydantic request/response models |
| Real-time transport | WebSocket (`/stream`) + `websockets` library |
| Language model | SpeechBrain `lang-id-voxlingua107-ecapa` (ECAPA-TDNN) on PyTorch/torchaudio |
| Audio decode | ffmpeg subprocess → raw PCM (handles wav/mp3/m4a/webm/ogg) |
| DSP | NumPy + SciPy — silence trim (energy VAD), RMS/voiced-ratio quality gate, level normalization |
| Audio I/O | SoundFile; browser mic via Web Audio API → PCM16 |
| Frontend | Vanilla JS + HTML/CSS (`app/static/`) — no build step |
| Testing | pytest + FastAPI TestClient (httpx) |
| Packaging | Docker + Docker Compose (CPU-only torch wheels) |
| Model weights | Hugging Face Hub — public download, no auth |

## Keeping the live display stable

Per-frame model output flickers — one frame says `hi`, the next `ur`, the
next `unknown`. Showing raw predictions would make the UI look broken, so
`app/static/app.js` smooths them client-side before rendering:

- **5-second sliding window** — only recent predictions count toward the
  decision; old evidence ages out
- **Eligibility gates** — a language must have ≥10 samples in the window,
  ≥0.70 average confidence, and majority status before it can even become
  a switch candidate
- **500 ms hold timer** — a challenger must *keep* winning for 500 ms
  before the display changes; any different leader or gate violation resets
  it
- **Freeze on ineligible frames** — silence, pauses, or low-confidence
  frames don't reset the timer — they pause it — so a caller hesitating
  mid-sentence doesn't restart the countdown
- **`unknown` handling** — frames below the confidence threshold vote for
  `unknown`, which the same gates apply to

The displayed "processing time" for streamed audio measures from first
eligible evidence to a stable display — directly reflecting these
parameters, so tuning them is observable in the UI.

The practical benefit: a caller switching languages mid-call is handled
naturally. For example, if someone starts in Hindi and then switches to
English, the Hindi predictions age out of the 5-second window while
English frames accumulate, and the display only flips after English is
the sustained majority for 500 ms. One borrowed English word inside a
Hindi sentence does not trigger a false switch.

## Measured performance

Evaluated end-to-end through the production pipeline (`eval_langid.py`)
on **2,793 labeled clips across 71 languages** — Common Voice scripted
speech plus Common Voice Spontaneous Speech (unscripted):

| Metric | Value | Meaning |
|---|---|---|
| Accuracy | 80.4% | correct on all clips incl. abstentions |
| Coverage | 91.7% | clips the model answered at all |
| Accuracy when answered | 87.7% | correct among non-`unknown` outputs |
| ECE | 0.050 | confidence calibration — 0 = perfectly honest |
| Latency | ~50 ms avg | decode + inference per clip |

**How latency is measured differs per endpoint:**

- `/analyze` → `processing_ms` is end-to-end server time: upload read +
  ffmpeg decode + silence trim + quality gate + normalize + inference,
  measured with `perf_counter` around the whole handler. Warm calls land
  ~150–500 ms depending on clip length and codec. The server runs a
  one-shot warmup inference on silence during startup so the first real
  request doesn't pay torch's ~1–3 s kernel/memory-pool initialization
  cost — that cost is absorbed at boot instead.
- `/stream` → the server reports `inference_ms` (model call only, ~50 ms)
  per prediction frame. The "processing time" shown in the UI is measured
  client-side: from the first eligible prediction of a language to when it
  stably displays — so it includes window accumulation and the 500 ms hold
  by design, reflecting real time-to-answer rather than raw inference.

**Confidence is trustworthy at the top end:** predictions above 0.9 are
~95% accurate. The 0.5–0.9 mid-band overclaims somewhat — treat it as
"leaning toward", not certainty.

**Where it struggles:** the model card already warns about accented speech
and low-resource languages — my eval confirms both and quantifies them
(English 42%, Igbo/Kyrgyz/Scots ≈0%). What I measured *beyond* the card:
confusion clusters between related languages (Kyrgyz→Kazakh,
Serbian→Croatian, Urdu→Hindi), a Hindi attractor effect on South Asian
pairs, ~8% abstention, and mid-range confidence that overclaims. None of
that is in the model documentation — it's what this eval surfaced.
`eval/RESULTS.md` has the full breakdown.

## Privacy

Caller audio is treated as PII and handled so that nothing persists:

- **Request-scoped memory only.** Uploaded bytes exist for the duration of
  the `/analyze` call and are discarded when it returns. There is no
  uploads directory, database, or queue — nothing to leak later.
- **The one temp file is deleted immediately.** ffmpeg can't decode
  MP4/M4A from a pipe (the index lives at the end of the file), so
  `load_audio` writes the upload to a temp file, decodes it, and removes
  it in a `finally` block — deleted even if decoding fails.
- **Streaming audio never touches disk at all.** WebSocket PCM chunks live
  in a 6-second in-memory ring buffer that is overwritten continuously.
- **Logs carry metadata, not audio.** `LOG_REQUESTS` records language,
  confidence, quality, and timing per request — never the audio itself or
  transcript content. `contact_id` is a random UUID, not a caller identity.
- **No external calls.** Inference is fully local against public model
  weights; audio never leaves the process.

Responses contain only the prediction fields above — the caller's voice
cannot be reconstructed from anything this service stores (which is
nothing).

## Project layout

```
app/
  main.py              FastAPI app — /analyze + /stream endpoints
  inference.py         Predictor interface; VoxLinguaPredictor (model),
                       MockPredictor (dev/tests)
  audio.py             decode → trim → quality gate → normalize
  models.py            request/response contract
  static/
    index.html         UI page
    app.js             upload/record logic + live-prediction smoothing
    audio-processor.js mic capture → PCM → WebSocket
    style.css
scripts/
  eval_langid.py       eval harness — scores model on labeled audio
  fetch_cv.py          Common Voice 22 download helper
  fetch_cv17.py        Common Voice 17 (parquet) download helper
  build_eval_set.py    assembles the labeled eval set
eval/
  README.md            eval pipeline overview
  DATASETS.md          data sources + licenses
  RESULTS.md           measured results and findings
  results/             per-clip eval output
tests/                 pytest suite (40 tests)
Dockerfile             container image
docker-compose.yml     one-command run
requirements.txt
```

## Running it

**Easiest — Docker (nothing else needed):**

```bash
docker compose up
```

Builds the image, installs everything (including ffmpeg), sets
`PREDICTOR=voxlingua`, and caches the ~86 MB model download in a named
volume. Then open http://localhost:8000.

**From source:**

Prerequisites: Python 3.11+ and `ffmpeg` on PATH
(`brew install ffmpeg` / `apt install ffmpeg` — audio decoding shells out
to it).

```bash
pip install -r requirements.txt

# real model — first run downloads ~86 MB of weights
PREDICTOR=voxlingua LOG_REQUESTS=true \
  uvicorn app.main:app --port 8000 \
    --ws-ping-interval 20 --ws-ping-timeout 60

# open http://localhost:8000 — upload a file or stream from the mic
```

The `--ws-ping-*` flags keep the `/stream` WebSocket alive through proxies
and NAT idle timeouts — the server pings every 20 s and drops the socket
after 60 s without a pong. (Docker uses the same flags via the image CMD.)

**Environment variables:**

| Variable | Default | Purpose |
|---|---|---|
| `PREDICTOR` | `mock` | `mock` for dev/tests, `voxlingua` for the real model |
| `LANGID_MIN_CONF` | `0.5` | min predicted probability — below this → `unknown` |
| `LANGID_MAX_SECONDS` | `10` | max audio duration analyzed per request |
| `MODEL_CACHE_DIR` | `~/.cache/models` | where model weights are cached |
| `LOG_REQUESTS` | `false` | log per-request timing |

## Tests

```bash
pytest tests/    # 40 tests — API contract, audio pipeline, predictor behavior
```
