# -*- coding: utf-8 -*-
import io
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from speech.asr import AsrError, load_audio_bytes, resample_mono, transcribe_samples  # noqa: E402


def _sine_wav(seconds=0.4, sr=16000) -> bytes:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    pcm = (0.2 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_load_wav_bytes():
    data = _sine_wav()
    samples, sr = load_audio_bytes(data, "a.wav")
    assert sr == 16000
    assert samples.dtype == np.float32
    assert samples.size > 1000
    assert float(np.max(np.abs(samples))) <= 1.0


def test_empty_audio_rejected():
    with pytest.raises(AsrError):
        load_audio_bytes(b"", "a.wav")


def test_resample_noop_and_up():
    x = np.ones(16000, dtype=np.float32)
    assert resample_mono(x, 16000).shape[0] == 16000
    y = resample_mono(x, 8000)
    assert y.shape[0] == 32000


def test_too_short_returns_empty_without_model():
    samples = np.zeros(100, dtype=np.float32)
    assert transcribe_samples(samples, 16000) == ""
