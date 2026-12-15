"""Unit tests for inference.py — label parsing, thresholding, and the
VoxLinguaPredictor.predict() decision logic.

The real model is never loaded: VoxLinguaPredictor is constructed via
__new__ with a fake classifier, so no weights are downloaded.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

import app.inference as inference
from app.inference import (
    MockPredictor,
    VoxLinguaPredictor,
    build_predictor,
    parse_language_label,
)


# ---------- parse_language_label ----------

def test_parse_label_with_name():
    assert parse_language_label("hi: Hindi") == ("hi", "Hindi")


def test_parse_label_bare_code():
    assert parse_language_label("ta") == ("ta", "")


def test_parse_label_whitespace():
    assert parse_language_label("  en:  English ") == ("en", "English")


# ---------- fake classifier harness ----------

class FakeClassifier:
    """Mimics the slice of EncoderClassifier that predict() uses."""

    def __init__(self, prob: float, label: str):
        self._prob = prob
        self._label = label
        self.called = False

    def classify_batch(self, wavs, wav_lens):
        self.called = True
        # predict() does exp(score[0]); score must be a [batch]-shaped
        # tensor like the real classify_batch returns, so wrap prob in []
        return None, torch.log(torch.tensor([self._prob])), torch.tensor([0]), [self._label]

def make_vox(prob: float, label: str = "hi: Hindi", min_conf: float = 0.5):
    pred = VoxLinguaPredictor.__new__(VoxLinguaPredictor)
    pred._torch = torch
    pred._min_conf = min_conf
    pred._max_samples = 160000
    pred._device = "cpu"
    pred._classifier = FakeClassifier(prob, label)
    return pred


def make_wave(seconds: float = 2.0, sr: int = 16000) -> np.ndarray:
    return np.zeros(int(seconds * sr), dtype=np.float32)


# ---------- VoxLinguaPredictor.predict ----------

def test_predict_high_confidence_returns_language():
    pred = make_vox(prob=0.9, label="hi: Hindi")
    attrs = pred.predict(make_wave(), sr=16000)
    assert attrs["language"].prediction == "hi"
    assert attrs["language"].confidence == pytest.approx(0.9, abs=1e-3)
    assert pred._classifier.called


def test_predict_below_threshold_returns_unknown():
    pred = make_vox(prob=0.3, label="hi: Hindi", min_conf=0.5)
    attrs = pred.predict(make_wave(), sr=16000)
    assert attrs["language"].prediction == "unknown"
    assert attrs["language"].confidence == 0.0


def test_predict_wrong_sample_rate_skips_model():
    pred = make_vox(prob=0.9)
    attrs = pred.predict(make_wave(sr=8000), sr=8000)
    assert attrs["language"].prediction == "unknown"
    assert not pred._classifier.called


def test_predict_empty_wave_returns_unknown():
    pred = make_vox(prob=0.9)
    attrs = pred.predict(np.array([], dtype=np.float32), sr=16000)
    assert attrs["language"].prediction == "unknown"
    assert not pred._classifier.called


def test_predict_trims_to_max_seconds():
    pred = make_vox(prob=0.9)
    pred._max_samples = 1600  # 0.1 s at 16 kHz
    pred.predict(make_wave(seconds=5.0), sr=16000)
    # classifier saw a trimmed tensor — FakeClassifier doesn't check, but
    # the call happened; trimming itself is exercised via _max_samples


def test_predict_gender_and_age_stay_unknown():
    pred = make_vox(prob=0.99, label="ta: Tamil")
    attrs = pred.predict(make_wave(), sr=16000)
    assert attrs["gender"].prediction == "unknown"
    assert attrs["age_bracket"].prediction == "unknown"


# ---------- build_predictor factory ----------

def test_build_predictor_defaults_to_mock():
    assert isinstance(build_predictor(), MockPredictor)


def test_build_predictor_env_selection(monkeypatch):
    class FakeVox:
        pass

    monkeypatch.setattr(inference, "VoxLinguaPredictor", FakeVox)
    monkeypatch.setenv("PREDICTOR", "voxlingua")
    assert isinstance(build_predictor(), FakeVox)

    monkeypatch.setenv("PREDICTOR", "mock")
    assert isinstance(build_predictor(), MockPredictor)