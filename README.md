# Edge AI Avatar Campus Assistant: MSA University

An offline, bilingual (Egyptian Arabic and English) voice and touch kiosk that welcomes new students. It follows the project brief *"Edge AI Avatar for Campus Assistant for New Student Onboarding: An Offline LLM-Powered Voice Interactive System"*. Every AI step runs on the device, and no cloud API is used.

## How the brief maps to the code

| Brief requirement | Implementation | Where |
|---|---|---|
| Speech-to-Text: Whisper.cpp tiny/base | `whisper-cli` + `ggml-base.bin` (or `ggml-tiny.bin`), called locally | `backend/stt_engine.py`, `POST /api/stt` |
| Voice activity detection / push-to-talk | Tap to talk; recording stops 1.2 s after the student stops speaking | `static/js/app.js` (`VAD`) |
| LLM: Phi-3 Mini 3.8B / Llama 3.2 1B, 4-bit Q4_K_M, via Ollama | `qwen2.5:1.5b-instruct-q4_K_M` (kiosk default, chosen by benchmark), plus the brief's `llama3.2:1b-instruct-q4_K_M` and `phi3:3.8b-mini-4k-instruct-q4_K_M` | `backend/config.py`, `backend/rag_engine.py` |
| RAG: nomic-embed-text + ChromaDB | 10 MSA knowledge files, 147 chunks and 94 Q&A pairs, stored as 241 vectors in persistent ChromaDB (course PDFs removed; backup in `data/dataset_store.backup-with-course-pdfs.json`) | `backend/rag_engine.py`, `data/` |
| Anti-hallucination | Strict prompt, an "answer must come from the retrieved text" grounding check, a YES/NO relevance check, and a referral to Student Affairs | `backend/rag_engine.py` |
| Text-to-Speech (Arabic and English) | Piper neural TTS (`ar_JO-kareem`, `en_US-lessac`), with Windows SAPI or espeak as fallback | `backend/tts_engine.py`, `POST /api/tts` |
| Flask web UI + kiosk mode for a 7-inch touch screen | `/edge` kiosk with the animated avatar **Jarvis** with an offline “Jarvis” wake word, RTL Arabic layout, and Chromium `--kiosk` | `templates/edge.html`, `scripts/kiosk_start.sh` |
| Prepared answers | About 20 of the most common questions (attendance, exam lateness, GPA, credit hours, ELPT, admission papers, minimum scores, scholarships, fees payment, dual degree, transfer, buses, hotline...) are answered instantly in Arabic or English from the MSA guides, without the LLM, so the avatar starts talking in about 1-1.7 s. Matching uses key words plus a nomic meaning check; anything else goes to RAG + LLM | `backend/fast_answers.py` |
| Campus wayfinding | Main-building wings A-E, entrances I-IV and door-sign codes (E225 = wing E, floor 2, room 225) taken from the official wall map; each answer draws an offline map with a route from the kiosk, plus a QR code that opens Google Maps walking directions on the student's phone | `backend/campus_map.py`, `static/css/campus-map.css`, `static/img/qr/` |
| Avatar states: idle, listening, thinking, speaking | Jarvis floats and blinks, reacts to the live mic level, orbits while thinking, lip-syncs to the real voice, and its eyes follow touches | `static/css/avatar-jarvis.css` |
| 100 % offline | Fonts bundled locally, no browser speech services (Chrome sends those to Google), no CDNs | `static/fonts/` |
| ESP32-S3 nodes over MQTT (optional) | Mosquitto bridge plus an Arduino sketch | `backend/mqtt_bridge.py`, `esp32/` |
| Raspberry Pi deployment + systemd | Turnkey script | `scripts/deploy_raspberry_pi.sh` |

The colours come from MSA University's own site: green `#549648`, dark blue `#042B49` and gold `#FFB606`.

## Install on a new Windows PC (one command)

Open **PowerShell** and run:

```powershell
irm https://raw.githubusercontent.com/B0lll0/edge-ai-campus-assistant/main/install.ps1 | iex
```

Or download the repository and double-click `Install-Jarvis.cmd`. The installer puts the app in `%USERPROFILE%\Jarvis` and installs Python and Ollama if they are missing. It downloads the AI models (about 1.3 GB) and the offline speech tools (about 0.7 GB), then adds a **Jarvis** icon to the Desktop and Start menu. Run it again to update; downloaded models are kept. After installing, Jarvis runs with no internet.

The **Jarvis** icon runs `launcher\Jarvis.vbs`. That starts Ollama (port 11435) and the server (port 5050) hidden, and opens Jarvis in its own Edge app window. Closing the window stops what it started.

## Quick start (Windows, manual)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b-instruct-q4_K_M           # kiosk default
ollama pull llama3.2:1b-instruct-q4_K_M            # brief model, fastest
ollama pull phi3:3.8b-mini-4k-instruct-q4_K_M      # brief model, optional

powershell -ExecutionPolicy Bypass -File scripts\setup_offline_speech.ps1   # Whisper.cpp + Piper (one time)

python app.py
```

Open `http://127.0.0.1:5050/edge` for the kiosk or `http://127.0.0.1:5050/` for the studio. The first start embeds the knowledge base, which takes about 2 minutes once.

Settings, all optional, are passed as environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `EDGE_LLM` | `qwen2.5:1.5b-instruct-q4_K_M` | Model used by the kiosk (benchmark winner; set `llama3.2:1b-instruct-q4_K_M` or the Phi-3 tag to use the brief's models) |
| `OLLAMA_HOST` | `127.0.0.1:11434` | Ollama server address |
| `WHISPER_MODEL` | `tools/models/ggml-base.bin` | Use `ggml-tiny.bin` on a Pi 3/4 for speed |
| `MQTT_BROKER` | empty (off) | Enables the ESP32-S3 node network |
| `KIOSK_ENTRANCE` | `III` | Main-building entrance where this kiosk stands (`I`-`IV`); routes on the map start here |

## Measured on the development laptop (GTX 1050 3 GB, CPU Whisper)

`tests/latency_benchmark.py` speaks 86 questions with Piper, covering every answer type in English and Arabic. Each one is recognised with Whisper, answered through `/api/ask_stream`, and timed to the first audio. The full results are in [`tests/latency_report.md`](tests/latency_report.md).

| | Result |
|---|---|
| First voice under 2 s | **84 / 86**: all 67 English questions, 17 of 19 Arabic |
| Median time to first voice | 0.9 s |
| Speech-to-text | ~0.45 s English (Whisper base), ~1.2-1.9 s Arabic (Whisper small q5_1, CPU) |
| Prepared answers / room locator / RAG search | ~0.15-0.25 s |
| LLM answer (Qwen 2.5 1.5B), first checked sentence | ~1.5-3 s; Jarvis says "One moment." after 0.7 s while it waits |
| First Piper piece | ~0.01 s (cached at start-up) to ~0.4 s |

The Arabic questions that miss 2 s are limited by CPU speech-to-text. A CUDA build of Whisper.cpp would remove most of that time.

## Arabic voice (recorded Egyptian voice + Piper)

Fixed Arabic answers play in a human-sounding **Egyptian Arabic** voice: prepared answers, places, wings, faculties, tuition fees and the "not in my records" reply. They are recorded once with [Nile-XTTS](https://huggingface.co/KickItLikeShika/NileTTS-XTTS) (Egyptian fine-tune of XTTS-v2, Apache-2.0), using the built-in XTTS-v2 speaker "Damien Black" (`speakers_xtts.pth`, Coqui Public Model License: non-commercial use). The clips are in `data/voice_ar/`, and `backend/tts_engine.py` plays them instantly. Anything else in Arabic, such as LLM answers and room numbers, is spoken live by Piper (`ar_JO-kareem`).

To re-record after changing the answers (needs the 5.6 GB model in `tools/nile_xtts/` and a separate Python environment with PyTorch and `coqui-tts`, `transformers<5`):

```powershell
.venv\Scripts\python.exe -B scripts\list_arabic_speech.py                                  # 1. list the pieces to say
tools\xtts-venv\Scripts\python.exe -B scripts\render_arabic_voice.py --speaker "Damien Black"   # 2. record (CPU, resumable)
tools\xtts-venv\Scripts\python.exe -B scripts\render_arabic_voice.py --samples                  # audition 6 voices
```

## Raspberry Pi 4/5

```bash
chmod +x scripts/deploy_raspberry_pi.sh scripts/kiosk_start.sh
./scripts/deploy_raspberry_pi.sh
./scripts/kiosk_start.sh
```

## Tests

```powershell
python tests\verify_app.py
```

The tests back up and restore `data/dataset_store.json`. Some checks compare the LLM's exact wording, so with a 1B model they can fail on harmless paraphrases.
