"""Contract tests for POST /analyze.

Self-contained: generates WAV bytes in-memory, no audio fixtures needed.
Runs against the mock predictor (PREDICTOR unset = default) — the canned
outputs make the contract assertions deterministic. Real-model behavior is
covered by the eval harness in scripts/, not unit tests.
"""
from __future__ import annotations

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app
from app.models import Attribute

client = TestClient(app)


def make_wav_bytes(seconds: float = 4.0, freq: float = 440.0,
                   amplitude: float = 0.5, sr: int = 16000) -> bytes:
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


def post_audio(raw: bytes, name: str = "tone.wav", ctype: str = "audio/wav",
               fields: dict | None = None):
    return client.post(
        "/analyze",
        files={"audio": (name, io.BytesIO(raw), ctype)},
        data=fields or {},
    )


def test_healthz():
    assert client.get("/healthz").json()["ok"] is True


def test_analyze_returns_contract():
    res = post_audio(make_wav_bytes(seconds=4.0))
    assert res.status_code == 200
    body = res.json()
    assert set(["contact_id", "gender", "age_bracket", "language",
                "processing_ms", "audio_quality"]) <= body.keys()
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}
    assert body["processing_ms"] >= 0
    # default mock predictor returns en @ 0.92
    assert body["language"]["prediction"] == "en"
    assert body["language"]["confidence"] == pytest.approx(0.92)
    assert body["gender"]["prediction"] == "unknown"
    assert body["age_bracket"]["prediction"] == "unknown"


def test_analyze_mock_language_hi():
    res = post_audio(make_wav_bytes(seconds=4.0), fields={"mock_language": "hi"})
    assert res.status_code == 200
    body = res.json()
    assert body["language"]["prediction"] == "hi"
    assert body["language"]["confidence"] == pytest.approx(0.87)


def test_analyze_mock_language_unknown():
    res = post_audio(make_wav_bytes(seconds=4.0), fields={"mock_language": "unknown"})
    assert res.status_code == 200
    body = res.json()
    assert body["language"]["prediction"] == "unknown"
    assert body["language"]["confidence"] == pytest.approx(0.35)


def test_analyze_mock_language_invalid_falls_back():
    res = post_audio(make_wav_bytes(seconds=4.0), fields={"mock_language": "xx"})
    assert res.status_code == 200
    assert res.json()["language"]["prediction"] == "en"


def test_analyze_garbage_audio_is_insufficient_not_500():
    res = post_audio(b"definitely not audio data")
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "insufficient"
    assert body["language"]["prediction"] == "unknown"


def test_analyze_insufficient_skips_predictor(monkeypatch):
    class ExplodingPredictor:
        def predict(self, wave, sr, scenario=None):
            raise AssertionError("predict must not run on insufficient audio")

    monkeypatch.setattr(main_module, "predictor", ExplodingPredictor())
    res = post_audio(b"garbage")
    assert res.status_code == 200
    assert res.json()["audio_quality"] == "insufficient"


def test_analyze_populated_attribute_via_fake_predictor(monkeypatch):
    class FakePredictor:
        def predict(self, wave, sr, scenario=None):
            return {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": Attribute(prediction="ta", confidence=0.77),
            }

    monkeypatch.setattr(main_module, "predictor", FakePredictor())
    res = post_audio(make_wav_bytes(seconds=4.0))
    assert res.status_code == 200
    body = res.json()
    assert body["language"]["prediction"] == "ta"
    assert body["language"]["confidence"] == pytest.approx(0.77)
    assert body["gender"]["prediction"] == "unknown"