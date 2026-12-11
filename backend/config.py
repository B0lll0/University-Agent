"""Central edge-AI configuration (one place to change models, ports and paths).

Everything here can be overridden with environment variables, so the same code runs
unchanged on a Windows laptop and on the Raspberry Pi kiosk.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- LLM brain (Ollama)
_host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip()
if not _host.startswith("http"):
    _host = "http://" + _host
OLLAMA_URL = _host.rstrip("/")

# The two models named in the project brief, both quantized to 4-bit (Q4_K_M).
LLM_LLAMA_1B = "llama3.2:1b-instruct-q4_K_M"          # ~0.75 GB, fastest  -> Raspberry Pi 4/5 default
LLM_PHI3_MINI = "phi3:3.8b-mini-4k-instruct-q4_K_M"   # ~2.2 GB, smarter   -> Raspberry Pi 5 (8 GB)
LLM_QWEN_1_5B = "qwen2.5:1.5b-instruct-q4_K_M"        # ~0.9 GB, strongest Arabic of the small models
EMBED_MODEL = "nomic-embed-text"                       # 137M-param embedding model for RAG

# Kiosk default chosen by our benchmark (see README): Qwen 2.5 1.5B Q4_K_M answered correctly where
# Llama 3.2 1B over-refused and Phi-3 Mini was 5-10x slower with broken Arabic. Override with EDGE_LLM.
EDGE_LLM = os.environ.get("EDGE_LLM", LLM_QWEN_1_5B)

# ---------------------------------------------------------------- Speech (offline)
TOOLS_DIR = Path(os.environ.get("EDGE_TOOLS_DIR", BASE_DIR / "tools"))
WHISPER_BIN_DIR = TOOLS_DIR / "whisper"
WHISPER_MODEL = Path(os.environ.get("WHISPER_MODEL", TOOLS_DIR / "models" / "ggml-small-q8_0.bin"))
PIPER_DIR = TOOLS_DIR / "piper"
PIPER_VOICES = {
    "en": TOOLS_DIR / "voices" / "en_US-ryan-medium.onnx",
}

# ---------------------------------------------------------------- Optional ESP32-S3 kiosk network
MQTT_BROKER = os.environ.get("MQTT_BROKER", "")   # e.g. "127.0.0.1" (Mosquitto on the Pi); empty = disabled
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_TOPIC_PREFIX = os.environ.get("MQTT_TOPIC_PREFIX", "campus/kiosk")
