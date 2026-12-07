# Jarvis — Option A: Distributed Edge Kiosk Node (Recommended · Matches Slide 5)

One central **Raspberry Pi 5 / Laptop Edge Server** runs the complete Jarvis AI brain (**Ollama v0.40.21 + Qwen 2.5 1.5B + ChromaDB 241 MSA vectors + faster-whisper `base`/`small` + Piper Neural TTS**), while multiple low-cost **`~$12` ESP32-S3 satellite kiosks** connect over **offline campus Wi-Fi LAN** (`0` internet requests).

---

## Architecture Overview

```
[ESP32-S3 Node @ Gate 1] ──┐
[ESP32-S3 Node @ Gate 2] ──┼── Offline Campus Wi-Fi LAN ──► [Pi 5 / Laptop: app.py on 0.0.0.0:5050]
[ESP32-S3 Node @ Bldg C] ──┘   POST /api/esp32/voice          ├── faster-whisper (base EN / small AR)
  • INMP441 I2S Mic                                           ├── ChromaDB (241 pure MSA vectors)
  • MAX98357A I2S Speaker                                     ├── Ollama v0.40.21 (qwen2.5:1.5b Q4_K_M)
  • Push-to-Talk EN (GPIO14) / AR (GPIO15)                    └── Piper Neural TTS (en_US + ar_JO)
```

---

## New ESP32-S3 Endpoints Added in `app.py`

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/esp32/voice?lang=en\|ar&node_id=ESP32-GATE-1&gate=1` | `POST` | 1-shot audio pipeline: accepts raw 16 kHz WAV from ESP32-S3 `INMP441`, runs Whisper → RAG + Qwen 2.5 → Piper TTS, and returns WAV audio directly with UTF-8 Base64 transcript & answer headers. |
| `/api/esp32/ask` | `POST` | Compact JSON Q&A endpoint for ESP32-S3 touchscreens/buttons (`{"question": "...", "node_id": "...", "entry_gate": "1"}`). |
| `/api/esp32/nodes` | `GET` | Live registry of active ESP32-S3 campus nodes, IP addresses, last seen time, and query count. |

---

## ESP32-S3 Hardware Pinout (`firmware/esp32_s3_kiosk_node/esp32_s3_kiosk_node.ino`)

| Component | Pin | ESP32-S3 GPIO |
|---|---|---|
| **English Push-to-Talk Button** (matches `K`) | Button → GND | `GPIO 14` (`INPUT_PULLUP`) |
| **Arabic Push-to-Talk Button** (matches `L`) | Button → GND | `GPIO 15` (`INPUT_PULLUP`) |
| **Status LED** | Anode | `GPIO 2` |
| **INMP441 I2S Mic** | `SCK` / `WS` / `SD` / `L/R` | `GPIO 4` / `GPIO 5` / `GPIO 6` / `GND` |
| **MAX98357A I2S Amp** | `BCLK` / `LRC` / `DIN` | `GPIO 16` / `GPIO 17` / `GPIO 18` |

---

## Quick Start

### 1. Run Central Edge Server (binds `0.0.0.0:5050` for LAN access)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\setup_offline_models.py
ollama pull qwen2.5:1.5b-instruct-q4_K_M
ollama pull nomic-embed-text
.\start_jarvis.ps1
```
Check your server LAN IP with `ipconfig` (e.g. `192.168.1.100`) and allow TCP port `5050` in Windows Firewall on your private LAN.

### 2. Flash ESP32-S3 Satellite Node
1. Open `firmware/esp32_s3_kiosk_node/esp32_s3_kiosk_node.ino` in Arduino IDE.
2. Select **Board:** `ESP32S3 Dev Module`, **PSRAM:** `OPI PSRAM` (or `QSPI PSRAM`).
3. Set `WIFI_SSID`, `WIFI_PASS`, `JARVIS_HOST` (your server LAN IP), `NODE_ID`, and `ENTRY_GATE`.
4. Upload, open Serial Monitor (`115200`), and hold **GPIO 14 (EN)** or **GPIO 15 (AR)** to talk to Jarvis!
