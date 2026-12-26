# -*- coding: utf-8 -*-
"""用交大 X-LANCE 的 X-ASR-zh-en（sherpa-onnx Zipformer）把语音转成文字。

权重需先下载到 models/x-asr-zh-en/，见 scripts/run/download_xasr.py。
识别失败或模型未就绪时抛错，由 API 转成 HTTP 状态，不编造文本。
"""
from __future__ import annotations

import io
import logging
import wave
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

TARGET_SR = 16000

try:
    from config import (
        ASR_MAX_BYTES,
        ASR_MAX_SECONDS,
        ASR_MODEL_DIR,
        ASR_NUM_THREADS,
        ASR_PROVIDER,
    )
except Exception:  # pragma: no cover - 单测未加载完整 config 时
    ASR_MODEL_DIR = ""
    ASR_PROVIDER = "cpu"
    ASR_NUM_THREADS = 2
    ASR_MAX_SECONDS = 30
    ASR_MAX_BYTES = 6 * 1024 * 1024


class AsrNotReady(RuntimeError):
    """模型文件或 sherpa-onnx 未安装。"""


class AsrError(ValueError):
    """音频无法解码，或时长超限。"""


_recognizer = None
_engine_label = "x-asr-zh-en"


def resolve_model_dir(root: Optional[str] = None) -> Optional[Path]:
    """找到含 encoder*.onnx / decoder*.onnx / joiner*.onnx / tokens.txt 的目录。"""
    base = Path(root or ASR_MODEL_DIR or "")
    if not base:
        return None
    candidates = [base]
    if base.exists():
        candidates.extend(sorted(p for p in base.rglob("tokens.txt")))
        extra = []
        for token in candidates[1:]:
            extra.append(token.parent)
        candidates = [base] + extra
    for folder in candidates:
        if _model_files(folder) is not None:
            return folder
    return None


def _model_files(folder: Path):
    if not folder or not folder.is_dir():
        return None
    tokens = folder / "tokens.txt"
    enc = next(folder.glob("encoder*.onnx"), None)
    dec = next(folder.glob("decoder*.onnx"), None)
    join = next(folder.glob("joiner*.onnx"), None)
    if tokens.is_file() and enc and dec and join:
        return {
            "tokens": str(tokens),
            "encoder": str(enc),
            "decoder": str(dec),
            "joiner": str(join),
        }
    return None


def model_ready() -> bool:
    return resolve_model_dir() is not None


def load_audio_bytes(data: bytes, filename: str = "") -> Tuple[np.ndarray, int]:
    """把上传的 wav/webm/mp3/m4a/aac 解成 float32 单声道波形。"""
    if not data:
        raise AsrError("空音频")
    if len(data) > ASR_MAX_BYTES:
        raise AsrError("录音过长，请控制在半分钟以内")

    name = (filename or "").lower()
    is_wav = data[:4] == b"RIFF" or name.endswith(".wav") or name.endswith(".wave")
    if is_wav:
        try:
            return _read_wav(data)
        except Exception as e:
            if name.endswith(".wav") or name.endswith(".wave"):
                raise AsrError(f"无法解析录音：{e}") from e

    errors = []
    try:
        return _read_with_ffmpeg(data, filename)
    except Exception as e:
        errors.append(f"ffmpeg:{e}")
    try:
        return _read_with_torchaudio(data)
    except Exception as e:
        errors.append(f"torchaudio:{e}")
    logger.warning("音频解码失败 %s %s", filename, errors)
    raise AsrError("无法解析这段录音，请再录一次")


def _read_wav(data: bytes) -> Tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise AsrError("不支持的 WAV 采样格式")
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm.astype(np.float32), int(sr)


def _read_with_ffmpeg(data: bytes, filename: str = "") -> Tuple[np.ndarray, int]:
    """用捆绑的 ffmpeg 解 webm/opus/mp3 等到 16k 单声道 float32。"""
    import subprocess
    import tempfile

    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        raise AsrError("未安装音频解码器") from e

    suffix = Path(filename or "").suffix.lower()
    if suffix not in {".webm", ".ogg", ".opus", ".mp3", ".m4a", ".aac", ".mp4", ".wav"}:
        if data[:4] == b"OggS":
            suffix = ".ogg"
        elif data[4:8] == b"ftyp":
            suffix = ".m4a"
        else:
            suffix = ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as src:
        src.write(data)
        src.flush()
        cmd = [
            exe, "-v", "error", "-nostdin", "-i", src.name,
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", "1", "-ar", str(TARGET_SR),
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        err = (proc.stderr or b"").decode("utf-8", "replace")[:200]
        raise AsrError(err or "ffmpeg 解码失败")
    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        raise AsrError("解码结果为空")
    return samples, TARGET_SR


def _read_with_torchaudio(data: bytes) -> Tuple[np.ndarray, int]:
    try:
        import torchaudio
        import torch
    except ImportError as e:
        raise AsrError("当前环境无法解码该音频格式，请改用 WAV") from e
    try:
        wav, sr = torchaudio.load(io.BytesIO(data))
    except Exception as e:
        raise AsrError(f"无法解析录音：{e}") from e
    if wav.ndim > 1:
        wav = wav.mean(dim=0)
    samples = wav.detach().cpu().numpy().astype(np.float32)
    return samples, int(sr)


def resample_mono(samples: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    if orig_sr == target_sr or samples.size == 0:
        return samples.astype(np.float32)
    n = max(1, int(round(len(samples) * target_sr / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def _get_recognizer():
    global _recognizer
    if _recognizer is not None:
        return _recognizer
    folder = resolve_model_dir()
    files = _model_files(folder) if folder else None
    if not files:
        raise AsrNotReady(
            "语音模型未下载。请运行：python scripts/run/download_xasr.py"
        )
    try:
        import sherpa_onnx
    except ImportError as e:
        raise AsrNotReady("未安装 sherpa-onnx，请执行：pip install sherpa-onnx") from e

    _recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=files["tokens"],
        encoder=files["encoder"],
        decoder=files["decoder"],
        joiner=files["joiner"],
        num_threads=int(ASR_NUM_THREADS or 2),
        sample_rate=TARGET_SR,
        feature_dim=80,
        decoding_method="greedy_search",
        provider=ASR_PROVIDER or "cpu",
        model_type="zipformer2",
    )
    logger.info("X-ASR 已加载：%s provider=%s", folder, ASR_PROVIDER)
    return _recognizer


def transcribe_samples(samples: np.ndarray, sample_rate: int) -> str:
    """对波形做识别，返回去空白后的文本；听不清则空串。"""
    if samples is None or samples.size == 0:
        return ""
    duration = len(samples) / float(sample_rate or TARGET_SR)
    if duration > ASR_MAX_SECONDS:
        raise AsrError("录音过长，请控制在半分钟以内")
    wave = resample_mono(np.asarray(samples, dtype=np.float32), int(sample_rate))
    if wave.size < int(0.2 * TARGET_SR):
        return ""

    recognizer = _get_recognizer()
    stream = recognizer.create_stream()
    stream.accept_waveform(TARGET_SR, wave)
    tail = np.zeros(int(0.5 * TARGET_SR), dtype=np.float32)
    stream.accept_waveform(TARGET_SR, tail)
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    text = (recognizer.get_result(stream) or "").strip()
    return text


def transcribe_bytes(data: bytes, filename: str = "") -> Tuple[str, int]:
    """识别上传字节。返回 (文本, 时长毫秒)。"""
    samples, sr = load_audio_bytes(data, filename)
    duration_ms = int(round(1000.0 * len(samples) / float(sr or TARGET_SR)))
    text = transcribe_samples(samples, sr)
    return text, duration_ms
