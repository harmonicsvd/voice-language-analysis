# Caller Attribute Inference — Dialflo Engineering Assessment

Thanks for taking the time. This is a **hands-on, AI-assisted build**.

---

## Background

To personalize a voice AI call, our agents need to infer **caller attributes from audio alone**, with no prior data about the contact. Your task is a backend service that takes caller audio and returns an estimated attribute, with a confidence score.

## Your task

**Pick ONE** of these to implement well:

1. **Gender** — `male | female | unknown`
2. **Age bracket** — `18-30 | 31-45 | 46-60 | 60+ | unknown`
3. **Language / accent** — best-effort language or accent of the speaker

Build a service around the attribute you chose:

- **Task 1 — Audio ingestion.** Accept audio over HTTP (`multipart` upload is fine). Handle real-world conditions: noisy environments, compressed codecs.
- **Task 2 — Inference.** Estimate your chosen attribute from the audio. Any approach: a pretrained model, acoustic feature extraction, or a hybrid pipeline. Reason about your choice.
- **Task 3 — API.** Expose a clean `POST /analyze` returning the contract below, with a confidence score and an `audio_quality` flag. Low-latency enough for real-time calls.
- **Task 4 — A simple UI.** A small page where someone can **record or upload audio and see the prediction + confidence**. Wire it front-to-back. Keep it minimal — function over polish.
- **Task 5 — Reliability & ops.** Fail gracefully, add basic logging/timing, and containerize (`docker compose up` should work with only public model weights).

### API contract

`POST /analyze` — multipart audio upload. Return the attribute you implemented; leave the others as `"unknown"`.

```json
{
  "contact_id": "uuid",
  "gender":      { "prediction": "male|female|unknown", "confidence": 0.87 },
  "age_bracket": { "prediction": "18-30|31-45|46-60|60+|unknown", "confidence": 0.63 },
  "language":    { "prediction": "en|hi|...|unknown", "confidence": 0.5 },
  "processing_ms": 142,
  "audio_quality": "good|degraded|insufficient"
}
```

## Constraints & considerations

**Time:** up to **6 hours**\
· **AI:** [Gemini CLI](https://github.com/google-gemini/gemini-cli) routed through a key we give you (see [SETUP.md](https://github.com/digicrowapp/voice-attribute-assessment/blob/main/SETUP.md)).\
Use it however you'd actually work.

- **Real-world audio** — calls have background, road, and environmental noise. Degrade gracefully and surface `audio_quality` rather than silently returning garbage.
- **Latency** — aim for end-to-end inference under **500ms** on a 5-second chunk.
- **Privacy** — treat audio as PII; don't persist it beyond the request. Note how you ensure that.
- **Portability** — runs via `docker compose up` with no external deps beyond public model weights.

## Bonus

- **Real-time streaming** — a WebSocket endpoint emitting progressive predictions as chunks arrive.
- **A second attribute** — add one of the other two.
- **Eval harness** — a script that runs your model against a public dataset (e.g. Mozilla Common Voice) and prints accuracy + confidence calibration.

## Submitting your work

Reply to your invitation email with the repo link and we'll get back to you.

## What's here

```
app/
  main.py        FastAPI skeleton — POST /analyze returning the contract (stubbed)
  inference.py   predict() — IMPLEMENT your chosen attribute here
  audio.py       audio loading/decoding helpers (stubs)
tests/
  test_analyze.py  a stub test to extend
samples/
  README.md      how to grab a sample audio clip (we don't ship audio)
Dockerfile, docker-compose.yml, requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload       # on :8000
# then POST an audio file to /analyze, and build your UI against it
```

**Environment variables (optional):**

- `PREDICTOR` — which predictor to use: `mock` (default) or `voxlingua` (real SpeechBrain model)
- `LANGID_MIN_CONF` — confidence threshold for "unknown" (default: 0.5)
- `LANGID_MAX_SECONDS` — inference window cap in seconds (default: 10.0)
- `MODEL_CACHE_DIR` — where to cache downloaded SpeechBrain models (default: `~/.cache/dialflo`)
- `LOG_REQUESTS` — enable request logging (set to `true`, `1`, or `yes`)

Example with real model and logging:

```bash
PREDICTOR=voxlingua LANGID_MIN_CONF=0.5 LOG_REQUESTS=true uvicorn app.main:app --port 8000
```

## Suggested tools

`pyannote.audio` · `SpeechBrain` · `openSMILE` · `librosa` · `Whisper` · `FastAPI` · `ffmpeg` · Mozilla Common Voice · VoxCeleb — but use anything you like.

## A note

**Use the provided key** (see `SETUP.md`) for your AI usage.

Good luck, and have fun with it.

---

## Implementation notes

### Chosen attribute: Language identification

Implemented using **SpeechBrain's VoxLingua107** model (`lang-id-voxlingua107-ecapa`), which supports 107 languages with an ECAPA-TDNN architecture trained on YouTube speech data.

**Model rationale:**
- 107-language coverage exceeds most open-source alternatives.
- Proven architecture (ECAPA-TDNN) efficient for inference on CPU.
- Apache-2.0 licensed, no commercial restrictions.
- Public weights hosted on Hugging Face, no API keys required.

**Privacy:**
Audio is decoded and processed entirely in memory. No audio files are written to disk, persisted, or logged. The only data leaving the request is the structured prediction response (language code, confidence, quality flag).

**Known limitations:**
- The model struggles with foreign-accented English (tested with Indian-accented clips, confidence drops to 0.3–0.5, sometimes misclassifies).
- Short clips (<3s) may yield unreliable predictions.
- Confidence thresholds (`LANGID_MIN_CONF`) should be tuned with real caller data.

**Performance:**
- End-to-end latency: ~337ms on a 5-second clip (well under 500ms target).
- 10-second inference window (configurable via `LANGID_MAX_SECONDS`).

**Audio pipeline:**
- ffmpeg decoding (WAV, MP3, MP4/M4A/MOV, WebM).
- Conservative silence trimming (edges + internal gaps >2s, with 1.5s minimum speech guard).
- DC removal + RMS normalization.
- Quality gate: `good`, `degraded`, or `insufficient`.

