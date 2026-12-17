"""Audio loading / decoding helpers.

Decodes any uploaded audio (WAV, MP3, WebM/Opus, etc.) to a mono float32
waveform at 16 kHz via ffmpeg, then assesses whether the signal is usable
enough to trust a prediction.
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
    """Decode raw bytes to a mono float32 waveform at `target_sr`.

    Uses ffmpeg to decode arbitrary container/codec input to raw f32le PCM.
    Input is written to a temp file first because seek-dependent containers
    (MP4/M4A/MOV — index at end of file) cannot be demuxed from a pipe.
    Raises AudioDecodeError on empty input, ffmpeg failure, timeout, or
    non-finite output. Caps decoded duration at MAX_DECODE_SECONDS.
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
    """Fraction of 25 ms frames whose RMS exceeds the silence floor."""
    frame = int(FRAME_SECONDS * sr)
    hop = int(HOP_SECONDS * sr)

    if wave.size < frame:
        return 1.0 if np.sqrt(np.mean(wave * wave)) > SILENCE_FRAME_FLOOR else 0.0

    n = 1 + (wave.size - frame) // hop

    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    
    frame_rms = np.sqrt(np.mean(wave[idx] ** 2, axis=1))
    
    return float(np.mean(frame_rms > SILENCE_FRAME_FLOOR))


def assess_quality(wave: np.ndarray, sr: int) -> str:
    """Return 'good' | 'degraded' | 'insufficient'.

    Based on duration, RMS energy, clipping ratio, and voiced-frame ratio.
    This is an energy/signal gate, not a speech detector — non-speech signals
    with healthy energy can pass as 'good'; the model's confidence threshold
    is the second line of defense.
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
    """RMS of each 25 ms frame (10 ms hop); reuses FRAME_SECONDS/HOP_SECONDS."""
    frame = int(FRAME_SECONDS * sr)
    hop = int(HOP_SECONDS * sr)
    n = 1 + (wave.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return np.sqrt(np.mean(wave[idx] ** 2, axis=1))


def trim_silence(wave: np.ndarray, sr: int) -> np.ndarray:
    """Conservative silence trim: edges always, long internal gaps only.

    - Leading/trailing silence is always removed (with TRIM_PAD_SECONDS padding).
    - Internal silence is dropped ONLY when longer than TRIM_MIN_GAP_SECONDS
      (natural phrase pauses are preserved — the model trained on speech
      that has pauses, and joining fragments can create unnatural audio).
    - If total voiced audio is under TRIM_MIN_SPEECH_SECONDS, internal gaps are
      kept anyway — short clips keep their rhythm and words.
    - Returns input unchanged if nothing is voiced (quality gate flags it).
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
    """Remove DC offset, then RMS-normalize toward NORMALIZE_TARGET_RMS.

    Gain is capped (MAX_NORMALIZE_GAIN and peak ≤ 0.95) so quiet or
    near-clipped signals aren't pushed into distortion. Runs AFTER the
    quality gate — it must not influence quality metrics.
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