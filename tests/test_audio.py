"""Tests for audio decoding and quality assessment.

load_audio shells out to ffmpeg, so codec tests generate real encoded files
with ffmpeg (a hard dependency of the service anyway).
"""
from __future__ import annotations

import io
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest


from app.audio import (
    NORMALIZE_TARGET_RMS,
    AudioDecodeError,
    assess_quality,
    load_audio,
    normalize_level,
    trim_silence,
)

SR = 16000


def make_wav_bytes(seconds: float = 2.0, freq: float = 440.0,
                   amplitude: float = 0.5, sr: int = SR) -> bytes:
    n = int(seconds * sr)
    t = np.arange(n) / sr
    pcm = (amplitude * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def ffmpeg_encode(tmp_path: Path, args: list[str], out_name: str) -> bytes:
    out = tmp_path / out_name
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2:sample_rate=44100",
        *args, str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out.read_bytes()


# ---------- load_audio ----------

def test_load_audio_wav():
    wave, sr = load_audio(make_wav_bytes(seconds=2.0))
    assert sr == SR
    assert wave.dtype == np.float32
    assert wave.shape[0] == pytest.approx(2.0 * SR, rel=0.01)
    assert np.isfinite(wave).all()
    assert 0.0 < np.abs(wave).max() <= 1.0


def test_load_audio_mp3(tmp_path):
    raw = ffmpeg_encode(tmp_path, ["-ac", "1", "-b:a", "64k"], "tone.mp3")
    wave, sr = load_audio(raw)
    assert sr == SR
    # MP3 encoder padding makes duration approximate
    assert 1.5 < wave.shape[0] / sr < 2.5


def test_load_audio_webm_opus(tmp_path):
    raw = ffmpeg_encode(tmp_path, ["-ac", "1", "-c:a", "libopus", "-b:a", "24k"], "tone.webm")
    wave, sr = load_audio(raw)
    assert sr == SR
    assert 1.5 < wave.shape[0] / sr < 2.5


def test_load_audio_rejects_garbage():
    with pytest.raises(AudioDecodeError):
        load_audio(b"this is definitely not audio")


def test_load_audio_rejects_empty():
    with pytest.raises(AudioDecodeError):
        load_audio(b"")


# ---------- assess_quality ----------

def test_quality_silence_insufficient():
    silence = np.zeros(SR * 5, dtype=np.float32)
    assert assess_quality(silence, SR) == "insufficient"


def test_quality_too_short_insufficient():
    wave, sr = load_audio(make_wav_bytes(seconds=0.5))
    assert assess_quality(wave, sr) == "insufficient"


def test_quality_clean_tone_good():
    wave, sr = load_audio(make_wav_bytes(seconds=5.0, amplitude=0.5))
    assert assess_quality(wave, sr) == "good"


def test_quality_short_clip_degraded():
    # 2 s of clean audio: usable but below the 'good' duration bar
    wave, sr = load_audio(make_wav_bytes(seconds=2.0, amplitude=0.5))
    assert assess_quality(wave, sr) == "degraded"


def test_quality_heavy_clipping_insufficient():
    n = SR * 5
    t = np.arange(n) / SR
    clipped = np.clip(5.0 * np.sin(2 * np.pi * 440 * t), -1.0, 1.0).astype(np.float32)
    assert assess_quality(clipped, SR) == "insufficient"

def test_load_audio_m4a_container(tmp_path):
    """MP4-family containers need a seekable input — regression test for
    the stdin-pipe bug where ffmpeg reported 'partial file'."""
    src = tmp_path / "clip.m4a"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=3", "-c:a", "aac", str(src)],
        check=True,
    )
    wave, sr = load_audio(src.read_bytes())
    assert sr == 16000
    assert wave.size == pytest.approx(3 * 16000, rel=0.05)



# ---------- trim_silence / normalize_level ----------

def make_tone(seconds: float, sr: int = SR, freq: float = 440.0,
              amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_trim_silence_removes_edges():
    tone = make_tone(2.0)
    wave = np.concatenate(
        [np.zeros(SR, np.float32), tone, np.zeros(SR, np.float32)]
    )
    out = trim_silence(wave, SR)
    # ~2 s speech + 2 × 0.1 s padding
    assert out.size == pytest.approx(int(2.2 * SR), rel=0.1)
    assert np.abs(out).max() > 0.1


def test_trim_silence_drops_long_internal_gap():
    seg = make_tone(2.0)                    # 4 s speech total > 1.5 s guard
    gap = np.zeros(int(2.5 * SR), np.float32)  # 2.5 s > TRIM_MIN_GAP_S (2.0)
    wave = np.concatenate(
        [np.zeros(int(0.2 * SR), np.float32), seg, gap, seg,
         np.zeros(int(0.2 * SR), np.float32)]
    )
    out = trim_silence(wave, SR)
    # two ~2.1 s segments joined, 2.5 s gap removed — well under 6.4 s original
    assert int(3.5 * SR) < out.size < int(5.0 * SR)


def test_trim_silence_keeps_medium_pause():
    seg = make_tone(2.0)
    pause = np.zeros(SR, np.float32)        # 1.0 s < 2.0 s → kept now
    wave = np.concatenate(
        [np.zeros(int(0.2 * SR), np.float32), seg, pause, seg,
         np.zeros(int(0.2 * SR), np.float32)]
    )
    out = trim_silence(wave, SR)
    # edges trimmed but the 1 s pause survives → ~5.2 s of 5.4 s original
    assert out.size == pytest.approx(int(5.2 * SR), rel=0.05)


def test_trim_silence_keeps_short_pause():
    seg = make_tone(1.0)
    pause = np.zeros(int(0.3 * SR), np.float32)  # 0.3 s < 2.0 s → kept
    wave = np.concatenate([seg, pause, seg])
    out = trim_silence(wave, SR)
    assert out.size == pytest.approx(wave.size, rel=0.15)


def test_trim_silence_min_speech_guard_keeps_pauses():
    # only ~1.0 s of speech total (< 1.5 s guard) split by a 3 s gap
    seg = make_tone(0.5)
    gap = np.zeros(int(3.0 * SR), np.float32)
    wave = np.concatenate([seg, gap, seg])
    out = trim_silence(wave, SR)
    # guard fires → edges-only: the 3 s gap is PRESERVED
    assert out.size > int(3.0 * SR)


def test_trim_silence_all_silence_unchanged():
    wave = np.zeros(2 * SR, np.float32)
    assert trim_silence(wave, SR).size == wave.size


def test_trim_silence_empty():
    out = trim_silence(np.array([], dtype=np.float32), SR)
    assert out.size == 0


def test_normalize_removes_dc_and_hits_target_rms():
    wave = make_tone(2.0, amp=0.1) + 0.2  # heavy DC offset
    out = normalize_level(wave, SR)
    assert abs(float(out.mean())) < 1e-3
    rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
    assert rms == pytest.approx(NORMALIZE_TARGET_RMS, rel=0.1)


def test_normalize_boost_is_capped_on_quiet_input():
    wave = make_tone(1.0, amp=1e-4)  # very quiet — naive gain would be ~700x
    out = normalize_level(wave, SR)
    rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
    assert rms < NORMALIZE_TARGET_RMS  # capped well below target


def test_normalize_tames_loud_input():
    wave = make_tone(1.0, amp=0.9)
    out = normalize_level(wave, SR)
    rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
    assert rms == pytest.approx(NORMALIZE_TARGET_RMS, rel=0.1)
    assert np.abs(out).max() <= 1.0