# -*- coding: utf-8 -*-
"""下载交大 X-LANCE X-ASR-zh-en（960ms Zipformer ONNX）到 models/x-asr-zh-en/。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DEST = ROOT / "models" / "x-asr-zh-en"
PATTERN = "deployment/models/chunk-960ms-model/*"
REPO_HF = "GilgameshWind/X-ASR-zh-en"
REPO_MS = "Gilgamesh-J/X-ASR-zh-en"


def _ok(folder: Path) -> bool:
    return (
        (folder / "tokens.txt").is_file()
        and any(folder.glob("encoder*.onnx"))
        and any(folder.glob("decoder*.onnx"))
        and any(folder.glob("joiner*.onnx"))
    )


def model_dir() -> Path:
    return DEST / "deployment" / "models" / "chunk-960ms-model"


def main() -> int:
    target = model_dir()
    if _ok(target):
        print(f"[OK] 已存在：{target}")
        return 0
    DEST.mkdir(parents=True, exist_ok=True)
    print("正在下载 X-ASR-zh-en（约数百 MB，仅 960ms 流式模型）…")
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=REPO_HF,
            allow_patterns=[PATTERN],
            local_dir=str(DEST),
        )
    except Exception as e:
        print(f"[WARN] HuggingFace 失败：{e}")
        print("改试 ModelScope…")
        try:
            from modelscope.hub.snapshot_download import snapshot_download as ms_dl

            ms_dl(REPO_MS, local_dir=str(DEST), allow_patterns=[PATTERN])
        except Exception as e2:
            print(f"[ERROR] 下载失败：{e2}")
            print("也可手动：")
            print(f"  hf download {REPO_HF} --include '{PATTERN}' --local-dir {DEST}")
            return 1
    if not _ok(target):
        print(f"[ERROR] 下载后仍找不到模型文件：{target}")
        return 1
    print(f"[OK] 已保存到 {target}")
    print("然后：pip install sherpa-onnx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
