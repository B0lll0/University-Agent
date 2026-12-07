"""One-command offline voice model installer for Jarvis (Piper AR/EN TTS + Whisper base STT).

Downloads all required offline voice models using verified certifi SSL certificates:
  - Piper English TTS: en_US-lessac-medium (.onnx + .onnx.json)
  - Piper Arabic TTS:  ar_JO-kareem-medium (.onnx + .onnx.json)
  - Whisper STT:       Systran/faster-whisper-base (INT8 CTranslate2)

Usage:
    python scripts/setup_offline_models.py
"""

from __future__ import annotations

import os
from pathlib import Path

import certifi
import requests

os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)

ROOT = Path(__file__).resolve().parent.parent
PIPER_DIR = ROOT / "data" / "piper_voices"
WHISPER_BASE_DIR = ROOT / "data" / "whisper_models" / "base"
WHISPER_SMALL_DIR = ROOT / "data" / "whisper_models" / "small"

PIPER_FILES = [
    ("en_US-lessac-medium.onnx", "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx"),
    ("en_US-lessac-medium.onnx.json", "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"),
    ("ar_JO-kareem-medium.onnx", "https://huggingface.co/rhasspy/piper-voices/resolve/main/ar/ar_JO/kareem/medium/ar_JO-kareem-medium.onnx"),
    ("ar_JO-kareem-medium.onnx.json", "https://huggingface.co/rhasspy/piper-voices/resolve/main/ar/ar_JO/kareem/medium/ar_JO-kareem-medium.onnx.json"),
]

WHISPER_BASE_FILES = [
    ("config.json", "https://huggingface.co/Systran/faster-whisper-base/resolve/main/config.json"),
    ("tokenizer.json", "https://huggingface.co/Systran/faster-whisper-base/resolve/main/tokenizer.json"),
    ("vocabulary.txt", "https://huggingface.co/Systran/faster-whisper-base/resolve/main/vocabulary.txt"),
    ("model.bin", "https://huggingface.co/Systran/faster-whisper-base/resolve/main/model.bin"),
]

WHISPER_SMALL_FILES = [
    ("config.json", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/config.json"),
    ("tokenizer.json", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/tokenizer.json"),
    ("vocabulary.txt", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/vocabulary.txt"),
    ("model.bin", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/model.bin"),
]


def download_file(session: requests.Session, url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 100:
        print(f"[SKIP] Already present: {dest.name} ({dest.stat().st_size:,} bytes)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[GET ] {dest.name} ...", flush=True)
    resp = session.get(url, verify=certifi.where(), stream=True, timeout=300)
    resp.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with tmp.open("wb") as fh:
        for chunk in resp.iter_content(chunk_size=1024 * 256):
            if chunk:
                fh.write(chunk)
    tmp.replace(dest)
    print(f"[DONE] {dest.name} ({dest.stat().st_size:,} bytes)")


def main() -> None:
    session = requests.Session()
    session.trust_env = False
    print("=== Downloading Offline Piper Neural Voices (EN + AR) ===")
    for name, url in PIPER_FILES:
        download_file(session, url, PIPER_DIR / name)
    print("\n=== Downloading Offline Faster-Whisper Base (English) ===")
    for name, url in WHISPER_BASE_FILES:
        download_file(session, url, WHISPER_BASE_DIR / name)
    print("\n=== Downloading Offline Faster-Whisper Small (Egyptian/MSA Arabic) ===")
    for name, url in WHISPER_SMALL_FILES:
        download_file(session, url, WHISPER_SMALL_DIR / name)
    print("\nAll offline voice models are ready!")


if __name__ == "__main__":
    main()
