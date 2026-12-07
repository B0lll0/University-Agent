"""Offline Speech-to-Text engine powered by local faster-whisper (CTranslate2 INT8).

Supports both Egyptian/Modern Standard Arabic and English completely offline
with zero cloud API dependency and zero external ffmpeg binary required.
"""

from __future__ import annotations

import io
import os
import re
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def _decode_audio_to_16k_float32(audio_bytes: bytes) -> np.ndarray:
    """Decode WAV/WebM/Opus/OGG/MP4 bytes to 16 kHz mono float32 numpy array (compatible with PyAV 19+)."""
    # Fast path for standard RIFF WAV
    if audio_bytes[:4] == b"RIFF":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if n_ch > 1:
                    pcm = pcm.reshape(-1, n_ch).mean(axis=1)
                if sr != 16000 and len(pcm) > 0:
                    x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
                    new_len = max(1, int(round(len(pcm) * 16000.0 / sr)))
                    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
                    pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
                return pcm
        except Exception:
            pass

    # Universal path using PyAV (handles browser WebM/Opus, OGG, MP4, M4A, MP3, WAV)
    import av  # type: ignore

    chunks = []
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    with av.open(io.BytesIO(audio_bytes)) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1).astype(np.float32))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)

WHISPER_DIR = Path(__file__).resolve().parent.parent / "data" / "whisper_models"
WHISPER_MODEL_NAME = os.environ.get("JARVIS_WHISPER_MODEL", "base")
WHISPER_AR_MODEL_NAME = os.environ.get("JARVIS_WHISPER_AR_MODEL", "small")

_MODEL_CACHE: Dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()
_LAST_ERROR: str = ""

# Local host/kiosk microphone recorder state (Raspberry Pi USB mic / Windows PC — 1-click Siri mode)
_MIC_LOCK = threading.Lock()
_MIC_STREAM: Optional[Any] = None
_MIC_FRAMES: list[np.ndarray] = []
_MIC_STARTED_AT: float = 0.0
_MIC_HEARD_SPEECH: bool = False
_MIC_LAST_VOICE_AT: float = 0.0
_MIC_LAST_RMS: float = 0.0
_MIC_NOISE_FLOOR: float = 0.008
_MIC_NOISE_SAMPLES: list[float] = []


def _local_mic_available() -> bool:
    try:
        import sounddevice as sd  # type: ignore

        devs = sd.query_devices()
        return any(d.get("max_input_channels", 0) > 0 for d in devs)
    except Exception:
        return False


def start_local_mic_recording() -> Dict[str, Any]:
    """Start 1-click Siri-style 16 kHz mono capture with adaptive room-noise calibration."""
    global _MIC_STREAM, _MIC_FRAMES, _MIC_STARTED_AT, _MIC_HEARD_SPEECH, _MIC_LAST_VOICE_AT, _MIC_LAST_RMS
    global _MIC_NOISE_FLOOR, _MIC_NOISE_SAMPLES
    try:
        import sounddevice as sd  # type: ignore
    except Exception as exc:
        return {"ok": False, "error": f"Local microphone library unavailable: {exc}"}

    with _MIC_LOCK:
        if _MIC_STREAM is not None:
            try:
                _MIC_STREAM.stop()
                _MIC_STREAM.close()
            except Exception:
                pass
            _MIC_STREAM = None
        _MIC_FRAMES = []
        _MIC_HEARD_SPEECH = False
        _MIC_LAST_VOICE_AT = 0.0
        _MIC_LAST_RMS = 0.0
        _MIC_NOISE_FLOOR = 0.008
        _MIC_NOISE_SAMPLES = []

        def _cb(indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
            global _MIC_HEARD_SPEECH, _MIC_LAST_VOICE_AT, _MIC_LAST_RMS, _MIC_NOISE_FLOOR
            chunk = indata[:, 0].copy()
            _MIC_FRAMES.append(chunk)
            rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
            _MIC_LAST_RMS = rms
            now = time.perf_counter()
            elapsed = now - _MIC_STARTED_AT if _MIC_STARTED_AT else 0.0

            # Calibrate room background noise during the first 0.25s
            if elapsed < 0.25:
                _MIC_NOISE_SAMPLES.append(rms)
                _MIC_NOISE_FLOOR = max(0.005, float(np.median(_MIC_NOISE_SAMPLES)))
                return

            speech_thresh = max(0.018, min(0.075, _MIC_NOISE_FLOOR * 2.3))
            if rms > speech_thresh:
                _MIC_HEARD_SPEECH = True
                _MIC_LAST_VOICE_AT = now

        try:
            stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=1024, callback=_cb)
            stream.start()
            _MIC_STREAM = stream
            _MIC_STARTED_AT = time.perf_counter()
            dev_info = sd.query_devices(sd.default.device[0]) if sd.default.device else {}
            return {"ok": True, "recording": True, "device": dev_info.get("name", "Default Microphone")}
        except Exception as exc:
            _MIC_STREAM = None
            return {"ok": False, "error": f"Could not open local microphone: {exc}"}


def get_local_mic_status() -> Dict[str, Any]:
    """Return live Siri status: normalized mic level (0..1), heard_speech, and 1.15s post-speech auto-stop."""
    with _MIC_LOCK:
        active = _MIC_STREAM is not None
        now = time.perf_counter()
        dur = round(now - _MIC_STARTED_AT, 2) if (active and _MIC_STARTED_AT) else 0.0
        silent_after_speech = (now - _MIC_LAST_VOICE_AT) if (_MIC_HEARD_SPEECH and _MIC_LAST_VOICE_AT) else 0.0
        # Snappy Siri auto-stop:
        # - 1.15s of silence after user finishes speaking (once >= 0.7s recorded)
        # - 5.5s timeout if user never spoke
        # - 12s max single-turn cap
        timed_out_silent = active and (not _MIC_HEARD_SPEECH) and dur >= 5.5
        finished_speaking = active and _MIC_HEARD_SPEECH and dur >= 0.7 and silent_after_speech >= 1.15
        should_stop = active and (dur >= 12.0 or finished_speaking or timed_out_silent)
        # Visual 0..1 level above room noise floor for smooth live waveform bars
        norm_level = min(1.0, max(0.0, (_MIC_LAST_RMS - _MIC_NOISE_FLOOR * 0.8) / max(0.04, _MIC_NOISE_FLOOR * 4.5)))
        return {
            "active": active,
            "duration_s": dur,
            "rms": round(_MIC_LAST_RMS, 4),
            "level": round(norm_level, 3),
            "heard_speech": _MIC_HEARD_SPEECH,
            "timed_out": timed_out_silent,
            "should_stop": should_stop,
        }


def stop_local_mic_recording(lang_hint: str = "auto") -> Dict[str, Any]:
    """Stop local PC / Raspberry Pi microphone capture, trim dead silence, and transcribe offline."""
    global _MIC_STREAM, _MIC_FRAMES, _MIC_STARTED_AT, _MIC_HEARD_SPEECH, _MIC_LAST_VOICE_AT, _MIC_LAST_RMS
    global _MIC_NOISE_FLOOR, _MIC_NOISE_SAMPLES
    with _MIC_LOCK:
        stream = _MIC_STREAM
        _MIC_STREAM = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        frames = list(_MIC_FRAMES)
        _MIC_FRAMES = []
        rec_dur = round(time.perf_counter() - _MIC_STARTED_AT, 2) if _MIC_STARTED_AT else 0.0
        noise_floor = _MIC_NOISE_FLOOR
        _MIC_STARTED_AT = 0.0
        _MIC_HEARD_SPEECH = False
        _MIC_LAST_VOICE_AT = 0.0
        _MIC_LAST_RMS = 0.0
        _MIC_NOISE_SAMPLES = []

    if not frames:
        return {"ok": False, "error": "No microphone audio captured. Please click Speak to Jarvis and try again."}

    audio_arr = np.concatenate(frames).astype(np.float32)
    # Trim leading/trailing silence (keeps 0.25s padding) so Whisper transcribes ~35% faster
    win = 400  # 25ms at 16kHz
    if audio_arr.size > win * 4:
        n_wins = audio_arr.size // win
        rms_wins = np.sqrt(np.mean(audio_arr[: n_wins * win].reshape(n_wins, win) ** 2, axis=1))
        active_idx = np.where(rms_wins > max(0.015, noise_floor * 1.9))[0]
        if active_idx.size > 0:
            pad = 10  # 250ms padding
            s_idx = max(0, (int(active_idx[0]) - pad) * win)
            e_idx = min(audio_arr.size, (int(active_idx[-1]) + pad + 1) * win)
            audio_arr = audio_arr[s_idx:e_idx]

    res = transcribe_float32_audio(audio_arr, lang_hint=lang_hint)
    res["recorded_s"] = rec_dur
    res["source"] = "local_kiosk_mic"
    return res


def _resolve_model_name(language: Optional[str]) -> str:
    """Use larger Whisper small for Egyptian/MSA Arabic accuracy when downloaded; fast base for English."""
    if language == "ar" and (WHISPER_DIR / WHISPER_AR_MODEL_NAME / "model.bin").exists():
        return WHISPER_AR_MODEL_NAME
    return WHISPER_MODEL_NAME


def _load_whisper_model(model_name: Optional[str] = None) -> Optional[Any]:
    global _LAST_ERROR
    name = model_name or WHISPER_MODEL_NAME
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]
    with _MODEL_LOCK:
        if name in _MODEL_CACHE:
            return _MODEL_CACHE[name]
        try:
            from faster_whisper import WhisperModel  # type: ignore

            WHISPER_DIR.mkdir(parents=True, exist_ok=True)
            local_dir = WHISPER_DIR / name
            if (local_dir / "model.bin").exists():
                loaded = WhisperModel(
                    str(local_dir),
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=4,
                    local_files_only=True,
                )
            else:
                loaded = WhisperModel(
                    name,
                    device="cpu",
                    compute_type="int8",
                    download_root=str(WHISPER_DIR),
                    cpu_threads=4,
                )
            _MODEL_CACHE[name] = loaded
            _LAST_ERROR = ""
            return loaded
        except Exception as exc:
            _LAST_ERROR = str(exc)
            return None


def preload_whisper_model() -> bool:
    """Warm-load local Whisper EN (base) and AR (small) models into RAM on server startup."""
    ok_en = _load_whisper_model(WHISPER_MODEL_NAME) is not None
    if (WHISPER_DIR / WHISPER_AR_MODEL_NAME / "model.bin").exists():
        _load_whisper_model(WHISPER_AR_MODEL_NAME)
    return ok_en


def get_stt_capabilities() -> Dict[str, Any]:
    try:
        import faster_whisper  # type: ignore  # noqa: F401

        ar_name = _resolve_model_name("ar")
        return {
            "available": True,
            "engine": "faster_whisper",
            "model": WHISPER_MODEL_NAME,
            "arabic_model": ar_name,
            "loaded": bool(_MODEL_CACHE),
            "local_mic": _local_mic_available(),
            "error": _LAST_ERROR or None,
        }
    except Exception as exc:
        return {
            "available": False,
            "engine": "browser_only",
            "model": None,
            "arabic_model": None,
            "loaded": False,
            "local_mic": _local_mic_available(),
            "error": str(exc),
        }


_ARABIC_INDIC_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

_AR_DIGIT_WORDS = {
    "صفر": "0", "زيرو": "0",
    "واحد": "1", "واحدة": "1", "أحد": "1", "احد": "1", "وان": "1",
    "اثنين": "2", "اتنين": "2", "اثنان": "2", "تنين": "2", "تو": "2",
    "ثلاثة": "3", "تلاتة": "3", "تلاته": "3", "ثلاث": "3", "ثري": "3",
    "أربعة": "4", "اربعة": "4", "اربعه": "4", "أربع": "4", "فور": "4",
    "خمسة": "5", "خمسه": "5", "خمس": "5", "فايف": "5",
    "ستة": "6", "سته": "6", "ست": "6", "سيكس": "6",
    "سبعة": "7", "سبعه": "7", "سبع": "7", "سيفن": "7",
    "ثمانية": "8", "تمانية": "8", "تمانيه": "8", "ثمان": "8", "ايت": "8",
    "تسعة": "9", "تسعه": "9", "تسع": "9", "ناين": "9",
}

_AR_HUNDREDS_WORDS = {
    "مية": 100, "ميه": 100, "مئة": 100, "مائة": 100, "مئت": 100, "ميت": 100,
    "متين": 200, "ميتين": 200, "مئتان": 200, "مائتان": 200, "مئتين": 200,
    "تلتمية": 300, "تلتميه": 300, "ثلاثمئة": 300, "ثلاثمائة": 300, "ثلاثمية": 300,
    "ربعمية": 400, "ربعميه": 400, "أربعمئة": 400, "اربعمئة": 400, "أربعمائة": 400,
    "خمسمية": 500, "خمسميه": 500, "خمسمئة": 500, "خمسمائة": 500,
}

_AR_SUB100_WORDS = {
    "واحد": 1, "احد": 1, "أحد": 1, "اثنين": 2, "اتنين": 2, "اثنان": 2,
    "ثلاثة": 3, "تلاتة": 3, "تلاته": 3, "أربعة": 4, "اربعة": 4, "اربعه": 4,
    "خمسة": 5, "خمسه": 5, "ستة": 6, "سته": 6, "سبعة": 7, "سبعه": 7,
    "ثمانية": 8, "تمانية": 8, "تمانيه": 8, "تسعة": 9, "تسعه": 9,
    "عشرة": 10, "عشره": 10,
    "حداشر": 11, "احداشر": 11, "إحداشر": 11, "أحد عشر": 11, "احد عشر": 11,
    "اتناشر": 12, "اثناشر": 12, "اثنا عشر": 12, "اثني عشر": 12,
    "تلتاشر": 13, "تلاتاشر": 13, "ثلاثة عشر": 13,
    "اربعتاشر": 14, "أربعتاشر": 14, "أربعة عشر": 14, "اربعة عشر": 14,
    "خمستاشر": 15, "خمسة عشر": 15,
    "ستاشر": 16, "ستة عشر": 16, "سته عشر": 16,
    "سبعتاشر": 17, "سبعة عشر": 17,
    "تمنتاشر": 18, "تمانتاشر": 18, "ثمانية عشر": 18,
    "تسعتاشر": 19, "تسعة عشر": 19,
    "عشرين": 20, "عشرون": 20, "تلاتين": 30, "ثلاثين": 30, "ثلاثون": 30,
    "اربعين": 40, "أربعين": 40, "خمسين": 50, "خمسون": 50,
}

_AR_BLDG_LETTER_PATTERNS = [
    (r"(?:إس\s*إس\s*بي|اس\s*اس\s*بي)", "SSB"),
    (r"(?:إيه|ايه|أيه|آيه|أي)", "A"),
    (r"(?:بي|بيه)", "B"),
    (r"(?:سي|سيه|صي)", "C"),
    (r"(?:دي|ديه|ذي)", "D"),
    (r"(?:إي|اي)", "E"),
    (r"(?:إف|اف|أف)", "F"),
    (r"(?:جي|جيه)", "G"),
    (r"(?:إتش|اتش|أتش|هيتش)", "H"),
    (r"(?:كي|كيه)", "K"),
    (r"(?:إل|ال|أل)", "L"),
    (r"(?:إم|ام|أم)", "M"),
    (r"(?:إن|ان|أن)", "N"),
]


def normalize_arabic_room_codes(text: str) -> str:
    """Convert Egyptian/MSA spoken Arabic room codes (e.g. 'سي مية وحداشر', 'دي ١١٦') into standard codes ('C111', 'D116')."""
    out = (text or "").translate(_ARABIC_INDIC_MAP)
    if not out.strip():
        return out

    # 1. Convert 3 consecutive spoken Arabic single digits (e.g. "واحد واحد ستة" -> "116")
    d_pat = "|".join(sorted(_AR_DIGIT_WORDS.keys(), key=len, reverse=True))
    out = re.sub(
        rf"(?<!\w)({d_pat})\s+({d_pat})\s+({d_pat})(?!\w)",
        lambda m: _AR_DIGIT_WORDS[m.group(1)] + _AR_DIGIT_WORDS[m.group(2)] + _AR_DIGIT_WORDS[m.group(3)],
        out,
    )

    # 2. Convert spoken Arabic hundreds + optional "و" + sub-100 (e.g. "مية وحداشر" -> "111", "مية وستاشر" -> "116", "متين وخمسة" -> "205")
    h_pat = "|".join(sorted(_AR_HUNDREDS_WORDS.keys(), key=len, reverse=True))
    s_pat = "|".join(sorted(_AR_SUB100_WORDS.keys(), key=len, reverse=True))
    out = re.sub(
        rf"(?<!\w)({h_pat})\s+و?\s*({s_pat})(?!\w)",
        lambda m: str(_AR_HUNDREDS_WORDS[m.group(1)] + _AR_SUB100_WORDS[m.group(2)]),
        out,
    )
    out = re.sub(
        rf"(?<!\w)({h_pat})\s*و({s_pat})(?!\w)",
        lambda m: str(_AR_HUNDREDS_WORDS[m.group(1)] + _AR_SUB100_WORDS[m.group(2)]),
        out,
    )

    # 3. Collapse spaced 3-digit room numbers ("1 1 6" -> "116", "2 0 5" -> "205")
    out = re.sub(r"\b([0-5])\s+(\d)\s+(\d)\b", r"\1\2\3", out)

    # 4. Convert Arabic-spelled building letter immediately before a 3-digit room number ("سي 111" -> "C111", "دي 116" -> "D116")
    for ar_pat, code in _AR_BLDG_LETTER_PATTERNS:
        out = re.sub(rf"(?<!\w){ar_pat}\s*[-#]?\s*([0-5]\d{{2}})\b", rf"{code}\1", out)
    # Also handle single Arabic consonant attached to 3 digits right after قاعة/غرفة/مبنى (e.g. "قاعة س 111" / "قاعة د 116" / "قاعة ب 205")
    single_letter_map = {"س": "C", "د": "D", "ب": "B", "ج": "G", "ك": "K", "م": "M", "ف": "F", "ه": "H", "ن": "N"}
    out = re.sub(
        r"(قاع[ةه]|غرف[ةه]|مبن[ىي]|مدرج)\s+([سدبجكمفهن])\s*([0-5]\d{2})\b",
        lambda m: f"{m.group(1)} {single_letter_map[m.group(2)]}{m.group(3)}",
        out,
    )
    # Collapse Latin letter + space + 3 digits ("C 111" -> "C111", "D 116" -> "D116")
    out = re.sub(r"\b(SSB|[ABCDEFGHKLMN])\s+([0-5]\d{2})\b", r"\1\2", out, flags=re.IGNORECASE)
    return out


def _clean_stt_transcript(text: str, language: Optional[str]) -> str:
    """Fix common Whisper phonetic quirks for Egyptian/MSA Arabic campus terms & room codes."""
    out = (text or "").strip()
    if not out:
        return out
    out = normalize_arabic_room_codes(out)
    if language == "ar" or re.search(r"[\u0600-\u06FF]", out):
        fixes = [
            (r"\b(?:في\s+نقاع[ةه]|فينقاع[ةه]|فينا\s+قاع[ةه]|فين\s+كاع[ةه]|فين\s+قعد[ةه])\b", "فين قاعة"),
            (r"\bفوت\s*كورت\b", "فود كورت"),
            (r"\bفودكورت\b", "فود كورت"),
            (r"\b(?:إم|ام)\s*(?:إس|اس)\s*(?:إيه|ايه|أي|اي)\b", "MSA"),
            (r"\bام\s*اس\s*ايه\b", "MSA"),
            (r"\bشئون\s+الطلاب\b", "شؤون الطلاب"),
        ]
        for pat, rep in fixes:
            out = re.sub(pat, rep, out, flags=re.IGNORECASE)
        out = normalize_arabic_room_codes(out)
    return re.sub(r"\s+", " ", out).strip()


def transcribe_float32_audio(
    audio_arr: np.ndarray,
    lang_hint: str = "auto",
) -> Dict[str, Any]:
    """Transcribe a 16 kHz mono float32 numpy array into text 100% offline via faster-whisper."""
    t0 = time.perf_counter()
    hint = (lang_hint or "auto").strip().lower()
    language: Optional[str] = None
    if hint.startswith("ar"):
        language = "ar"
    elif hint.startswith("en"):
        language = "en"

    chosen_model_name = _resolve_model_name(language)
    model = _load_whisper_model(chosen_model_name)
    if model is None:
        return {
            "ok": False,
            "error": f"Offline Whisper STT model is not ready yet ({_LAST_ERROR or 'loading'}).",
        }

    if audio_arr is None or audio_arr.size < 800:
        return {
            "ok": False,
            "error": "Recording was too short. Please speak clearly and try again.",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    campus_prompt = (
        "فين قاعة C111؟ فين قاعة D116؟ فين قاعة B205؟ فين غرفة K108؟ مبنى A، مبنى B، مبنى C، مبنى D، مطاعم الفود كورت، كليات جامعة MSA، المصاريف الدراسية، شؤون الطلاب، المكتبة."
        if language == "ar"
        else "MSA University, Room C111, D116, B205, K108, Building C, Building D, Student Affairs, food court, tuition fees, Faculty of Engineering, Computer Science, Dentistry, ELPT."
    )

    try:
        arr = audio_arr.astype(np.float32)
        # Check real speech energy so room hum never triggers Whisper initial_prompt hallucinations
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        if peak < 0.018 or rms < 0.004:
            return {
                "ok": False,
                "error": "No speech detected in the recording. Please speak clearly into the microphone.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        if peak < 0.65:
            gain = min(8.0, 0.85 / peak)
            arr = np.clip(arr * gain, -1.0, 1.0).astype(np.float32)

        segments, info = model.transcribe(
            arr,
            language=language,
            beam_size=1,
            best_of=1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350},
            condition_on_previous_text=False,
            no_speech_threshold=0.65,
            initial_prompt=campus_prompt,
        )
        kept = [
            seg.text.strip()
            for seg in segments
            if seg.text and seg.text.strip() and getattr(seg, "no_speech_prob", 0.0) < 0.70
        ]
        text = _clean_stt_transcript(" ".join(kept), language=language)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if not text:
            return {
                "ok": False,
                "error": "No speech detected in the recording. Please speak closer to the microphone.",
                "latency_ms": latency_ms,
            }
        return {
            "ok": True,
            "text": text,
            "language": getattr(info, "language", language or "en"),
            "latency_ms": latency_ms,
            "engine": f"faster_whisper:{chosen_model_name}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Audio transcription failed: {exc}",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "recording.webm",
    lang_hint: str = "auto",
) -> Dict[str, Any]:
    """Transcribe browser-recorded audio bytes (WebM/WAV/OGG) into text 100% offline."""
    t0 = time.perf_counter()
    if not audio_bytes or len(audio_bytes) < 200:
        return {"ok": False, "error": "Recording was too short. Please speak clearly and try again."}

    try:
        audio_arr = _decode_audio_to_16k_float32(audio_bytes)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Could not decode audio bytes: {exc}",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    return transcribe_float32_audio(audio_arr, lang_hint=lang_hint)
