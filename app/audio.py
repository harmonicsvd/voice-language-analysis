"""Audio preprocessing pipeline — turns any uploaded audio into model-ready PCM.

Three stages, in order:
  1. load_audio()      — decode any format (mp3/m4a/webm/wav...) to 16 kHz mono
  2. trim_silence()    — drop silence so the model hears speech, not padding
  3. assess_quality()  — decide if the clip is clean enough to trust
  4. normalize_level() — scale loudness to a consistent target before inference

Everything here is NumPy + one ffmpeg subprocess — no ML, just signal math.
"""
from __future__ import annotations

import subprocess

import numpy as np
import os
import tempfile

TARGET_SR = 16000        # model was trained at 16 kHz — everything resamples to this
MAX_DECODE_SECONDS = 30.0  # cap decode length; callers only need a few seconds
FFMPEG_TIMEOUT_SECONDS = 15.0  # a hung ffmpeg must not stall a request forever

# Quality thresholds (tuned conservatively; revisit after real-audio evals)
MIN_DURATION_SECONDS = 1.0
MIN_RMS = 1e-4               # ~ -80 dBFS: effectively silence
CLIP_LEVEL = 0.99            # |sample| at/above this counts as clipped
CLIP_RATIO_INSUFFICIENT = 0.20
CLIP_RATIO_DEGRADED = 0.01
FRAME_SECONDS = 0.025   # each analysis window is 25 ms of audio
HOP_SECONDS = 0.010     # window slides forward 10 ms per step (75% overlap)
SILENCE_FRAME_FLOOR = 1e-3   # ~ -60 dBFS absolute frame RMS floor
MIN_VOICED_RATIO = 0.30      # below -> insufficient
DEGRADED_VOICED_RATIO = 0.60  # below -> degraded
GOOD_MIN_DURATION_SECONDS = 3.0    # shorter usable clips -> degraded

# Silence trimming via energy VAD — see trim_silence() for the rules
TRIM_PAD_SECONDS = 0.10          # keep this much audio around detected speech
TRIM_MIN_GAP_SECONDS = 2.0       # only drop internal silence longer than this
TRIM_MIN_SPEECH_SECONDS = 1.5    # below this much voiced audio, keep pauses (no joining)
TRIM_RELATIVE_FLOOR = 0.1  # frame is "voiced" if RMS > max(abs floor, this × global RMS)

# Level normalization
NORMALIZE_TARGET_RMS = 0.05  # ~ -26 dBFS, near telephone active-speech level
MAX_NORMALIZE_GAIN = 20.0    # cap boost so quiet clips don't get destroyed


class AudioDecodeError(Exception):
    """Raised when uploaded bytes cannot be decoded to PCM audio."""


def load_audio(raw: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Turn raw uploaded bytes into a clean waveform the model can use.

    Input:  the raw file bytes (mp3, m4a, webm, wav — whatever the browser sent)
    Output: (wave, sr) — a 1-D float32 numpy array of samples in [-1, 1],
            mono, at 16 kHz. `sr` is always TARGET_SR.

    How: shells out to ffmpeg, which knows every codec/container, and asks
    it for raw PCM on stdout. The upload is written to a temp file first
    because MP4/M4A files keep their index at the END of the file — ffmpeg
    can't read those from a pipe. The temp file is deleted in `finally`,
    so it never survives the request (privacy).

    Raises AudioDecodeError on: empty input, ffmpeg missing/failed/timeout,
    or output that isn't finite numbers. Decode is capped at
    MAX_DECODE_SECONDS so a huge file can't stall the request.
    """
    if not raw:
        raise AudioDecodeError("empty upload")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name

        cmd = [
            "ffmpeg", "-v", "error", "-i", tmp_path,
            "-t", str(MAX_DECODE_SECONDS),
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", "1", "-ar", str(target_sr), "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=FFMPEG_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("ffmpeg decode timed out") from exc
    except FileNotFoundError as exc:
        raise AudioDecodeError("ffmpeg executable not found") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", "replace").strip()[:200]
        raise AudioDecodeError(f"ffmpeg failed: {detail or 'no audio output'}")

    wave = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if wave.size == 0 or not np.isfinite(wave).all():
        raise AudioDecodeError("decoded audio is empty or non-finite")
    return wave, target_sr


def _voiced_ratio(wave: np.ndarray, sr: int) -> float:
    """Fraction of the clip that contains actual sound, 0.0–1.0.

    Splits the waveform into overlapping 25 ms frames (10 ms hop), measures
    each frame's loudness (RMS), and counts how many frames are louder than
    SILENCE_FRAME_FLOOR (~-60 dBFS — above room tone / mic noise). The
    result is "how much of this clip is voiced audio vs silence".

    Used by assess_quality(): mostly-silent clips (<30% voiced) are
    'insufficient', 30–60% are 'degraded', >60% can be 'good'. A pure
    tone/noise burst can also score high here — this is an energy check,
    not a speech detector; the model's confidence threshold is the second
    line of defense.
    """
    frame = int(FRAME_SECONDS * sr)
    hop = int(HOP_SECONDS * sr)

    if wave.size < frame:
        return 1.0 if np.sqrt(np.mean(wave * wave)) > SILENCE_FRAME_FLOOR else 0.0

    n = 1 + (wave.size - frame) // hop

    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    
    frame_rms = np.sqrt(np.mean(wave[idx] ** 2, axis=1))
    
    return float(np.mean(frame_rms > SILENCE_FRAME_FLOOR))


def assess_quality(wave: np.ndarray, sr: int) -> str:
    """Grade the clip: 'good' | 'degraded' | 'insufficient'.

    Checks four cheap signal properties — no ML involved:
      - duration      too short to identify a language -> insufficient
      - RMS energy    near-silence -> insufficient
      - voiced ratio  mostly silence -> insufficient; patchy -> degraded
      - clipping      samples pinned at ±1.0 (distortion) -> degraded/insufficient

    'insufficient' means "don't even run the model — the answer would be a
    guess". 'degraded' means "usable but marginal". This is an energy gate,
    NOT a speech detector: loud music or noise can pass as 'good' — the
    model's own confidence threshold is the second line of defense.
    """
    if wave is None or wave.size == 0:
        return "insufficient"

    duration = wave.size / sr
    rms = float(np.sqrt(np.mean(wave * wave)))
    clip_ratio = float(np.mean(np.abs(wave) >= CLIP_LEVEL))
    voiced_ratio = _voiced_ratio(wave, sr)

    if (
        duration < MIN_DURATION_SECONDS
        or rms < MIN_RMS
        or voiced_ratio < MIN_VOICED_RATIO
        or clip_ratio >= CLIP_RATIO_INSUFFICIENT
    ):
        return "insufficient"

    if (
        clip_ratio >= CLIP_RATIO_DEGRADED
        or voiced_ratio < DEGRADED_VOICED_RATIO
        or duration < GOOD_MIN_DURATION_SECONDS
    ):
        return "degraded"

    return "good"


def _frame_rms(wave: np.ndarray, sr: int) -> np.ndarray:
    """Loudness of every 25 ms frame — one RMS value per frame.

    Returns an array of length n_frames. Used by trim_silence() to find
    where speech starts/ends. Same frame/hop math as _voiced_ratio().
    """
    frame = int(FRAME_SECONDS * sr)
    hop = int(HOP_SECONDS * sr)
    n = 1 + (wave.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return np.sqrt(np.mean(wave[idx] ** 2, axis=1))


def trim_silence(wave: np.ndarray, sr: int) -> np.ndarray:
    """Remove silence so the model gets speech, not dead air.

    Rules (deliberately conservative — natural pauses are part of speech):
      - Leading/trailing silence: ALWAYS removed, keeping TRIM_PAD_SECONDS
        of breathing room so we don't clip word onsets.
      - Internal gaps: removed ONLY if longer than TRIM_MIN_GAP_SECONDS
        (2 s). A 1 s pause between phrases stays — cutting it would make
        the audio unnatural and can hurt the model.
      - Short clips (< TRIM_MIN_SPEECH_SECONDS of speech): internal pauses
        are kept entirely — joining fragments of a short clip creates
        choppy audio worse than the silence.
      - All-silent input: returned unchanged; assess_quality() flags it.

    Returns a new (shorter) array, or the input itself when nothing trims.
    """
    if wave is None or wave.size == 0:
        return wave

    frame = int(FRAME_SECONDS * sr)
    hop = int(HOP_SECONDS * sr)
    if wave.size < frame:
        return wave

    rms = _frame_rms(wave, sr)
    global_rms = float(np.sqrt(np.mean(wave * wave)))
    thr = max(SILENCE_FRAME_FLOOR, TRIM_RELATIVE_FLOOR * global_rms)
    voiced = np.flatnonzero(rms > thr)
    if voiced.size == 0:
        return wave

    pad = int(TRIM_PAD_SECONDS * sr)
    first, last = voiced[0], voiced[-1]

    speech_s = voiced.size * HOP_SECONDS
    min_gap_frames = int(TRIM_MIN_GAP_SECONDS / HOP_SECONDS)
    splits = np.where(np.diff(voiced) > min_gap_frames)[0]
    groups = np.split(voiced, splits + 1) if splits.size else [voiced]

    # guard: too little speech -> edges-only, keep everything between
    # first and last voiced frame (pauses included)
    if speech_s < TRIM_MIN_SPEECH_SECONDS or len(groups) == 1:
        start = max(0, first * hop - pad)
        end = min(wave.size, last * hop + frame + pad)
        return wave[start:end]

    # enough speech and real long gaps exist -> join the segments
    parts = []
    for g in groups:
        start = max(0, g[0] * hop - pad)
        end = min(wave.size, g[-1] * hop + frame + pad)
        parts.append(wave[start:end])
    return np.concatenate(parts)


def normalize_level(wave: np.ndarray, sr: int) -> np.ndarray:
    """Make every clip the same loudness before the model sees it.

    Step 1: subtract the DC offset (constant non-zero baseline some mics add).
    Step 2: scale so RMS hits NORMALIZE_TARGET_RMS (~-26 dBFS, normal
    telephone speech level). Quiet clips get boosted, loud clips attenuated.

    Safety caps: gain never exceeds MAX_NORMALIZE_GAIN (20x) and peaks stay
    under 0.95 — boosting a near-silent clip 700x would just amplify noise,
    and over-amplifying loud audio causes clipping distortion.

    Runs AFTER assess_quality() on purpose — loudness fixes must not change
    the quality verdict (a boosted silence clip is still silence).
    """
    if wave is None or wave.size == 0:
        return wave

    out = wave - float(wave.mean())  # DC removal
    rms = float(np.sqrt(np.mean(out * out)))
    if rms < 1e-8:
        return out

    peak = float(np.abs(out).max())
    gain = min(
        NORMALIZE_TARGET_RMS / rms,
        MAX_NORMALIZE_GAIN,
        0.95 / peak if peak > 0 else MAX_NORMALIZE_GAIN,
    )
    return np.clip(out * gain, -1.0, 1.0).astype(np.float32)