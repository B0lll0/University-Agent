# Jarvis — Option B: Standalone ESP32-S3 (No Pi / No Server / No Wi-Fi)

A **100% standalone microcontroller edition** of Jarvis that runs directly inside a single **ESP32-S3** chip with **no Raspberry Pi, no laptop, no server, and no Wi-Fi required**.

---

## What Runs On-Chip (Memory Budget)

| Component | On-Chip Storage | ESP32-S3 Capacity |
|---|---|---|
| **MSA 2026/27 Knowledge Base (`msa_knowledge_progmem.h`)** | `~22 KB` Flash (`PROGMEM`) | `8–16 MB` Flash (< 0.2% used) |
| **Deterministic C++ Engine (`esp32_s3_standalone.ino`)** | `~24 KB` SRAM | `512 KB` SRAM + `8 MB` PSRAM |
| **Response Latency** | **`< 1 millisecond`** (`~300 µs`) | Real-time on 240 MHz MCU |

---

## What Option B Supports vs. Honest Limits

| Capability | Option B (Standalone ESP32-S3) | Option A (ESP32-S3 + Pi 5 Server) |
|---|---|---|
| **Room & Building Locator** (`C111`, `D116`, `B205`, `K108`, Gates 1–4) | **Yes (`< 1 ms`, EN + AR)** | Yes |
| **2026/27 Tuition Categories A–D** (All 11 Faculties + UK £440/£335) | **Yes (`< 1 ms`, EN + AR)** | Yes |
| **Per-Semester Bus Fees, Food Court, Attendance 75%, ELPT** | **Yes (`< 1 ms`, EN + AR)** | Yes |
| **Anti-Hallucination Refusal → Student Affairs (Building B)** | **Yes** | Yes |
| **Free-Form Generative LLM (`Qwen 2.5 1.5B`) + Vector RAG** | **No** (986 MB model > 16 MB Flash) | **Yes** (`0.23 s` avg TTFT) |
| **Open-Ended Whisper Arabic/English STT & Piper Neural TTS** | Fixed ESP-SR MultiNet commands + pre-recorded SD WAVs only | **Yes** (Full Whisper `base`/`small` + Piper Neural TTS) |

---

## Quick Start

### 1. Regenerate Flash Header Whenever MSA Data Changes
```powershell
python scripts\export_msa_flash_header.py
```
This reads `backend/msa_curricula.py` and `backend/dataset_builder.py` and writes `firmware/esp32_s3_standalone/msa_knowledge_progmem.h`.

### 2. Flash to Any ESP32-S3 Board
1. Open `firmware/esp32_s3_standalone/esp32_s3_standalone.ino` in Arduino IDE (`Board: ESP32S3 Dev Module`).
2. Upload over USB — **no Wi-Fi credentials or server IP needed!**
3. Open **Serial Monitor at `115200` baud** and type any question in English or Arabic:
   - `Where is room C111?` → `Gate 2`
   - `فين قاعة D116؟`
   - `Dentistry tuition` / `مصاريف طب الأسنان`
   - `Food court` / `فود كورت`
   - `Bus fees` / `مصاريف الأتوبيس`
   - `Who won the World Cup?` → Refuses & directs to Student Affairs!
4. Optional physical buttons: **GPIO 10** (Food Court), **GPIO 11** (Tuition), **GPIO 12** (Bus Fees), **GPIO 13** (11 Faculties).
