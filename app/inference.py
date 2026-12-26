"""The inference you implement.

Predictor is the interface every implementation must satisfy:
    predict(wave, sr, scenario=None) -> {"gender", "age_bracket", "language"}

MockPredictor is a deterministic stand-in for development and contract
testing — it returns canned predictions and must never be presented as
real model output. VoxLinguaPredictor wraps SpeechBrain's
lang-id-voxlingua107-ecapa model for real language identification.
"""
from __future__ import annotations

import os

import numpy as np

from app.models import Attribute

MODEL_ID = "speechbrain/lang-id-voxlingua107-ecapa"
DEFAULT_CACHE_DIR = os.path.expanduser("~/.cache/models")
DEFAULT_MIN_CONF = 0.5
DEFAULT_MAX_SECONDS = 10.0
SAMPLE_RATE = 16000

# Canned mock outputs. These are illustrative, NOT model results.
MOCK_SCENARIOS = {
    "en": ("en", 0.92),
    "hi": ("hi", 0.87),
    "unknown": ("unknown", 0.35),
}
MOCK_DEFAULT = "en"


class Predictor:
    """Base interface every predictor must satisfy.

    predict(wave, sr, scenario) -> {"gender", "age_bracket", "language"}
    The default returns all-"unknown" — the safe fallback if no model is
    configured. `scenario` is only used by MockPredictor for canned outputs.
    """

    def predict(
        self, wave: np.ndarray, sr: int, scenario: str | None = None
    ) -> dict[str, Attribute]:
        return {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": Attribute(),
        }


class MockPredictor(Predictor):
    """Deterministic predictor for development and contract testing.

    `scenario` selects a canned output from MOCK_SCENARIOS; anything
    unrecognized falls back to MOCK_DEFAULT.
    """

    def predict(
        self, wave: np.ndarray, sr: int, scenario: str | None = None
    ) -> dict[str, Attribute]:
        """Return a canned prediction — deterministic, no model involved.

        Used for dev and contract tests so the API can be exercised without
        downloading 86 MB of weights. `scenario` picks the canned output;
        anything unrecognized falls back to MOCK_DEFAULT ("en" @ 0.92).
        """
        key = scenario if scenario in MOCK_SCENARIOS else MOCK_DEFAULT
        prediction, confidence = MOCK_SCENARIOS[key]
        return {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": Attribute(prediction=prediction, confidence=confidence),
        }


def parse_language_label(text_lab: str) -> tuple[str, str]:
    """Parse a SpeechBrain label like 'hi: Hindi' -> ('hi', 'Hindi').

    Returns (code, name); name is '' if the label has no ': Name' part.
    """
    if ":" in text_lab:
        code, name = text_lab.split(":", 1)
        return code.strip(), name.strip()
    return text_lab.strip(), ""


class VoxLinguaPredictor(Predictor):
    """Real language ID via SpeechBrain VoxLingua107 ECAPA-TDNN.

    Downloads ~86 MB of weights on first use into MODEL_CACHE_DIR.
    Only `language` is populated; gender/age_bracket stay unknown.
    """

    def __init__(self) -> None:
        import torch
        from speechbrain.inference import EncoderClassifier

        self._torch = torch
        # Confidence floor: below this the model is guessing — return
        # "unknown" instead of a wrong answer.
        self._min_conf = float(os.environ.get("LANGID_MIN_CONF", DEFAULT_MIN_CONF))
        # Cap clip length: longer audio doesn't help language ID and only
        # costs latency — the model needs a few seconds, not minutes.
        max_seconds = float(os.environ.get("LANGID_MAX_SECONDS", DEFAULT_MAX_SECONDS))
        # print("max_seconds:", max_seconds)  # debug: verify LANGID_MAX_SECONDS override
        self._max_samples = int(max_seconds * SAMPLE_RATE)
        cache_dir = os.environ.get("MODEL_CACHE_DIR", DEFAULT_CACHE_DIR)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        self._classifier = EncoderClassifier.from_hparams(
            source=MODEL_ID,
            savedir=cache_dir,
            run_opts={"device": self._device},
        )
        self._classifier.eval()

    def predict(
        self, wave: np.ndarray, sr: int, scenario: str | None = None
    ) -> dict[str, Attribute]:
        """Run the real model on one clip.

        Input must already be preprocessed: 16 kHz mono float32, trimmed,
        quality-passed, level-normalized (the caller's job — see audio.py).
        Returns language + confidence; abstains to "unknown" below
        LANGID_MIN_CONF. gender/age_bracket always stay "unknown" — this
        model only does language ID.
        """
        attrs = {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": Attribute(),
        }
        if wave is None or wave.size == 0 or sr != SAMPLE_RATE:
            return attrs

        torch = self._torch
        clip = wave[: self._max_samples]  # trim to LANGID_MAX_SECONDS
        wavs = torch.from_numpy(clip).unsqueeze(0).to(self._device)
        wav_lens = torch.ones(1, device=self._device)  # all samples are real audio

        with torch.no_grad():
            _, score, _, text_lab = self._classifier.classify_batch(wavs, wav_lens)

        # score is a log-probability; exp() gives the predicted-class
        # probability (0-1) — this is the "confidence" we return.
        prob = float(torch.exp(score[0]).item())
        code, _name = parse_language_label(text_lab[0] if text_lab else "")

        # Abstain rather than guess: low confidence or unparseable label
        # leaves language as the default "unknown" Attribute.
        if prob < self._min_conf or not code:
            return attrs
        attrs["language"] = Attribute(prediction=code, confidence=round(prob, 4))
        return attrs


def build_predictor() -> Predictor:
    """Select the predictor implementation via the PREDICTOR env var.

    PREDICTOR=mock      -> MockPredictor   (default, safe for dev/tests)
    PREDICTOR=voxlingua -> VoxLinguaPredictor (real model)
    """
    kind = os.environ.get("PREDICTOR", "mock").lower()
    if kind == "voxlingua":
        return VoxLinguaPredictor()
    return MockPredictor()