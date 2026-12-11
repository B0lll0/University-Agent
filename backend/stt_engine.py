"""Offline Speech-to-Text with Whisper.cpp (tiny / base models).

The browser records the student's voice, converts it to a 16 kHz mono WAV file and
posts it to /api/stt. This module hands that WAV to the local `whisper-cli` program
(the official whisper.cpp command-line tool) and returns the recognised text.
No audio ever leaves the device.

Install (done by scripts/setup_offline_speech.ps1 on Windows or
scripts/deploy_raspberry_pi.sh on the Pi):
    tools/whisper/whisper-cli(.exe)       <- whisper.cpp binary
    tools/models/ggml-base.bin            <- 142 MB multilingual model (Arabic + English)
    tools/models/ggml-tiny.bin            <- 75 MB, faster, less accurate (Pi 3/4)
    tools/models/ggml-small-q5_1.bin      <- 182 MB, used for Arabic questions (base mishears
                                             Egyptian Arabic and spoken numbers badly)
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import requests

from backend.campus_map import spoken_room_codes
from backend.config import TOOLS_DIR, WHISPER_BIN_DIR, WHISPER_MODEL

# A short Egyptian-Arabic / English prompt nudges Whisper toward campus vocabulary.
_INITIAL_PROMPT = {
    "ar": "سؤال طالب عن جامعة MSA: المصاريف، الكليات، القاعات، البوابة، شؤون الطلاب.",
    "en": "A student asks about MSA University: tuition fees, faculties, rooms, gates, student affairs.",
}


def _find_whisper_binary() -> Optional[str]:
    names = ["whisper-cli.exe", "whisper-cli", "main.exe", "main"]
    if WHISPER_BIN_DIR.exists():
        for name in names:
            hits = sorted(WHISPER_BIN_DIR.rglob(name))
            if hits:
                return str(hits[0])
    for name in ("whisper-cli", "whisper-cpp", "whisper.cpp"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _find_model() -> Optional[Path]:
    if WHISPER_MODEL.exists():
        return WHISPER_MODEL
    for fallback in ("ggml-small-q8_0.bin", "ggml-small-q5_1.bin", "ggml-base.bin", "ggml-tiny.bin", "ggml-small.bin"):
        p = TOOLS_DIR / "models" / fallback
        if p.exists():
            return p
    return None


# Arabic questions use small-q8_0 (lossless 8-bit, ~0.85 s on CPU with OpenBLAS, far cleaner
# on Arabic consonants & spoken room codes than 5-bit small-q5_1; WHISPER_AR_MODEL overrides).
_AR_MODEL_ENV = os.environ.get("WHISPER_AR_MODEL", "").strip()
ARABIC_MODEL = Path(_AR_MODEL_ENV) if _AR_MODEL_ENV else (TOOLS_DIR / "models" / "ggml-small-q8_0.bin")


def _arabic_model() -> Optional[Path]:
    if ARABIC_MODEL.exists():
        return ARABIC_MODEL
    for fallback in ("ggml-small-q8_0.bin", "ggml-small-q5_1.bin", "ggml-small.bin", "ggml-large-v3-turbo-q5_0.bin"):
        p = TOOLS_DIR / "models" / fallback
        if p.exists():
            return p
    return None


def get_stt_capabilities() -> Dict[str, object]:
    binary = _find_whisper_binary()
    model = _find_model()
    ar_model = _arabic_model()
    return {
        "available": bool(binary and model),
        "engine": "whisper.cpp" if binary else "missing",
        "model": model.name if model else None,
        "arabic_model": (ar_model or model).name if (ar_model or model) else None,
    }


_THREADS = str(max(2, min(8, (os.cpu_count() or 4))))
_SERVER_PORTS = {
    "base": 8178,
    "tiny": 8179,
    "small-q5_1": 8180,
    "large-v3-turbo-q5_0": 8181,
    "medium-q5_0": 8182,
    "small-q8_0": 8183,
}
_servers: Dict[str, subprocess.Popen] = {}
_servers_lock = threading.Lock()


# Egyptian-Arabic words Whisper often misspells, especially spoken room questions ("فين قاعة C111")
# and campus terms. Fixing these before room/fast-answer matching keeps answers instant & accurate.
_AR_FIXES = [
    # "فين قاعة دي 116" often gets glued by Whisper into "فينقاعد 116" / "في انقاعد 116"
    (r"(^|\s)(?:في\s+[إا]?ن|ف[إا]?ن|فين|ف)\s*قاعد(?=\s+[0-5٠-٥][0-9٠-٩]{2}\b)", r"\1فين قاعة D"),
    # "فين قاعة" glued/misheard as "في انقاعت" / "فينقاعت" / "فانقاعت" / "فانقعت" / "فقاعت" / "في نقاعة"
    (r"(^|\s)(?:في\s+[إا]?ن|ف[إا]?ن|فين|ف)\s*ق[ا]?ع(?:ت|ة|ه|د|ات)?(?=\s|$)", r"\1فين قاعة"),
    # "فين غرفة" glued/misheard as "في نغرفة" / "في انغرفة" / "في نروفت"
    (r"(^|\s)(?:في\s+[إا]?ن|ف[إا]?ن|فين)\s*(?:غرف[ةهت]|روفت)(?=\s|$)", r"\1فين غرفة"),
    # "فين شؤون الطلاب" heard as "في نشؤون" / "فينا جناح": the ن of فين glued to the next word
    (r"(^|\s)(?:في\s+ن|فينا\s+)(?=(?:شؤون|جناح|قاع|مكتب|مبن|مكان|الم))", r"\1فين "),
    # Standalone "قاعة" misheard as "قاعت" / "قاعتا" / "قعدت" / "كاعة"
    (r"(^|\s)(?:قاعت[ا]?|قعدت|قعدة|كاع[ةه])(?=\s|$)", r"\1قاعة"),
    (r"(^|\s)قاعات(?=\s+(?:[A-Za-z]|[سيبيدافجكام]))", r"\1قاعة"),
    # "فود كورت" / "الأتوبيس" / "شؤون الطلاب" / "MSA"
    (r"(?:ال)?فو[تطد]\s*كور[تد]", "الفود كورت"),
    (r"شئون\s+الطلاب", "شؤون الطلاب"),
    (r"(?:ال|الأ|الإ)?اتوابي?س|الأتوابي?س", "الأتوبيس"),
    (r"(?:إم|ام)\s*(?:إس|اس)\s*(?:إيه|ايه|أي|اي)", "MSA"),
    (r"(?:ال)?مصريف|مساريف|مصارف(?=\s+(?:كلي|قلي|الكلي|الجامع|لكل))", lambda m: ("المصاريف" if m.group(0).startswith("ال") else "مصاريف")),
    (r"(^|\s)قلي(?=ة|ات)", r"\1كلي"),
    (r"(^|\s)كليت(?=\s|$)", r"\1كلية"),
    (r"(^|\s)الكلي(?=\s+(?:التي|اللي|دي|في))", r"\1الكلية"),
    (r"(^|\s)جمع[ةه](?=\s*MSA|\s+ال)", r"\1جامعة"),
    (r"(ال)?سيد[ا]?ل[ةه]", lambda m: (m.group(1) or "") + "صيدلة"),
    (r"التالب", "الطالب"),
    (r"الي?ن[ذظغز]ار", "الإنذار"),
    (r"الإ?كادي?مي", "الأكاديمي"),
    (r"(^|\s)(?:ل|ال)نش[تط]ة", r"\1الأنشطة"),
    (r"الحد\s+ال[يإا]?دن[اى]", "الحد الأدنى"),
    (r"\sب?ي?كان\s*([؟?]?)\s*$", r" بكام\1"),  # "... بكان" / "... كان" = "... بكام" (how much)
]


def fix_arabic_transcript(text: str) -> str:
    if not text or not re.search(r"[؀-ۿ]", text):
        return text
    for pattern, repl in _AR_FIXES:
        text = re.sub(pattern, repl, text)
    return text


def _preprocess_wav(wav_bytes: bytes) -> bytes:
    """Clean 16 kHz mono PCM WAV before Whisper: remove DC offset, trim long leading/trailing
    silence, and peak-normalize quiet mics to 0.85 (capped at 6x) for crisper Arabic consonants."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            if sr != 16000 or ch != 1 or sw != 2:
                return wav_bytes
            frames = w.readframes(w.getnframes())
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if pcm.size < 1600:
            return wav_bytes
        pcm = pcm - float(np.mean(pcm))
        # 20 ms frame energy trim (keep 180 ms lead-in, 220 ms tail)
        frame = 320
        n_frames = pcm.size // frame
        if n_frames > 0:
            rms = np.sqrt(np.mean(pcm[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
            active = np.flatnonzero(rms > 0.008)
            if active.size > 0:
                start = max(0, int(active[0]) * frame - 2880)
                end = min(pcm.size, int(active[-1] + 1) * frame + 3520)
                if end - start >= 1600:
                    pcm = pcm[start:end]
        peak = float(np.max(np.abs(pcm)))
        if 0.03 < peak < 0.65:
            gain = min(3.5, 0.80 / peak)
            pcm = np.clip(pcm * gain, -1.0, 1.0)
        out_pcm = np.clip(np.round(pcm * 32767.0), -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(out_pcm.tobytes())
        return buf.getvalue()
    except Exception:
        return wav_bytes


def _audio_ctx(wav_bytes: bytes, floor: int = 256) -> int:
    """Whisper normally encodes a full 30 s window (1500 frames, 50 per second) even for a
    2 s question. Encoding only the recorded length is 4-6x faster with the same words."""
    seconds = max(0.0, (len(wav_bytes) - 44) / (16000 * 2))
    # Floor of 256 frames for English: smaller windows made short questions less accurate
    # ("room E225" -> "Rumi 225"); 256 still runs in ~0.3 s on the laptop CPU. The Arabic
    # small model uses 192: same words on 10 test questions and ~0.25 s faster.
    return int(min(1500, max(floor, seconds * 50 + 64)))


def _server_url(size: str) -> str:
    return f"http://127.0.0.1:{_SERVER_PORTS[size]}"


def _server_alive(size: str) -> bool:
    try:
        requests.get(_server_url(size) + "/", timeout=0.5)
        return True
    except Exception:
        return False


def _ensure_server(size: str, wait_s: float = 20.0) -> bool:
    """Start whisper-server for this model once; it keeps the model loaded in memory."""
    if size not in _SERVER_PORTS:
        return False
    with _servers_lock:
        proc = _servers.get(size)
        if proc is not None and proc.poll() is None and _server_alive(size):
            return True
        if _server_alive(size):  # left running by an earlier app start: reuse it
            return True
        binary = _find_whisper_binary()
        model = TOOLS_DIR / "models" / f"ggml-{size}.bin"
        if not binary or not model.exists():
            return False
        server_bin = Path(binary).with_name("whisper-server.exe" if os.name == "nt" else "whisper-server")
        if not server_bin.exists():
            return False
        _servers[size] = subprocess.Popen(
            [str(server_bin), "-m", str(model), "--host", "127.0.0.1", "--port", str(_SERVER_PORTS[size]), "-t", _THREADS],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=str(server_bin.parent),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if _server_alive(size):
                return True
            time.sleep(0.25)
        return False


def warm_up_whisper() -> None:
    """Load the primary speech model (small-q8_0 for EN + AR) and tiny (wake word) at start-up."""
    sizes = ["tiny"]
    for m in (_find_model(), _arabic_model()):
        if m is not None:
            s = m.stem.replace("ggml-", "")
            if s not in sizes:
                sizes.append(s)
    for size in sizes:
        threading.Thread(target=_ensure_server, args=(size,), daemon=True).start()


def _transcribe_via_server(wav_bytes: bytes, lang: str, size: str, prompt: str) -> Optional[str]:
    if not _ensure_server(size, wait_s=8.0):
        return None
    data = {
        "language": lang,
        "response_format": "json",
        "temperature": "0.0",
        "audio_ctx": str(_audio_ctx(wav_bytes, 256 if "large" in size else (192 if lang.startswith("ar") and size.startswith("small") else 256))),
    }
    if prompt:
        data["prompt"] = prompt[:200]
    try:
        r = requests.post(
            _server_url(size) + "/inference",
            files={"file": ("speech.wav", wav_bytes, "audio/wav")},
            data=data,
            timeout=30,
        )
        if r.ok:
            return str(r.json().get("text", ""))
    except Exception:
        pass
    return None


def _clean_text(text: str) -> str:
    text = " ".join(line.strip() for line in (text or "").splitlines() if line.strip())
    # Whisper marks silence/noise like "[BLANK_AUDIO]" or "(music)"; treat those as empty.
    if not text or text.strip("[]() ").upper() in {"BLANK_AUDIO", "MUSIC", "NOISE", "SILENCE"}:
        return ""
    return text


def transcribe_wav(wav_bytes: bytes, lang: str = "auto", model_size: str = "", prompt: str = "") -> Dict[str, object]:
    """Transcribe a 16 kHz mono WAV. Returns {text, language, latency_ms, engine} or {error}.

    model_size: "tiny" or "base" to pick a specific Whisper model (the wake-word check uses the
    fast tiny model); prompt: optional hint text, e.g. "Jarvis" so the wake word is spelled right.
    """
    binary = _find_whisper_binary()
    model = _find_model()
    if model_size in {"tiny", "base"}:
        sized = TOOLS_DIR / "models" / f"ggml-{model_size}.bin"
        if sized.exists():
            model = sized
    elif not model_size and (lang or "").lower().startswith("ar") and _arabic_model() is not None:
        model = _arabic_model()
    if not binary or not model:
        return {"error": "Whisper.cpp is not installed. Run scripts/setup_offline_speech.ps1 (Windows) or deploy_raspberry_pi.sh."}
    if len(wav_bytes) < 1000:
        return {"error": "Recording was too short."}

    wav_bytes = _preprocess_wav(wav_bytes)

    lang = (lang or "auto").lower()[:2]
    if lang not in {"ar", "en"}:
        lang = "auto"

    size = model.stem.replace("ggml-", "")
    # Tested on Whisper.cpp Arabic (small-q8_0, small-q5_1, large-v3-turbo-q5_0):
    # passing an Arabic prompt causes repetition loops & stalls on short queries, so keep hint
    # empty unless the caller explicitly passed one (e.g. wake word).
    hint = prompt
    started = time.perf_counter()
    served = _transcribe_via_server(wav_bytes, lang, size, hint) if size in _SERVER_PORTS else None
    if served is not None:
        text = spoken_room_codes(fix_arabic_transcript(_clean_text(served)))  # 'سي مية وحداشر' -> C111
        detected = "ar" if any("؀" <= ch <= "ۿ" for ch in text) else ("en" if text else lang)
        return {
            "text": text,
            "language": detected,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "engine": f"whisper.cpp server ({size})",
        }

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        wav_path = Path(tmp.name)

    cmd = [
        binary,
        "-m", str(model),
        "-f", str(wav_path),
        "-l", lang,
        "-t", _THREADS,
        "-ac", str(_audio_ctx(wav_bytes)),
        "-nt",          # no timestamps, plain text only
        "-np",          # no progress / debug prints
    ]
    if prompt:
        cmd += ["--prompt", prompt[:200]]
    elif lang == "en":
        # Tested: the vocabulary prompt helps English, but makes the small models
        # return empty text for Arabic, so it is only used for English.
        cmd += ["--prompt", _INITIAL_PROMPT["en"]]
    started = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    except Exception as exc:  # pragma: no cover - depends on host
        wav_path.unlink(missing_ok=True)
        return {"error": f"Whisper.cpp failed to run: {exc}"}
    finally:
        latency_ms = int((time.perf_counter() - started) * 1000)
    wav_path.unlink(missing_ok=True)

    text = res.stdout.decode("utf-8", errors="ignore")
    text = " ".join(line.strip() for line in text.splitlines() if line.strip())
    # Whisper marks silence/noise like "[BLANK_AUDIO]" or "(music)"; treat those as empty.
    if not text or text.strip("[]() ").upper() in {"BLANK_AUDIO", "MUSIC", "NOISE", "SILENCE"}:
        return {"text": "", "language": lang, "latency_ms": latency_ms, "engine": "whisper.cpp"}
    if res.returncode != 0 and not text:
        return {"error": res.stderr.decode("utf-8", errors="ignore")[-400:] or "Whisper.cpp returned an error."}

    text = spoken_room_codes(fix_arabic_transcript(text))
    detected = "ar" if any("؀" <= ch <= "ۿ" for ch in text) else "en"
    return {
        "text": text,
        "language": detected,
        "latency_ms": latency_ms,
        "engine": f"whisper.cpp ({model.stem.replace('ggml-', '')})",
    }
