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

_MODEL_CACHE: Optional[Any] = None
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


def _load_whisper_model() -> Optional[Any]:
    global _MODEL_CACHE, _LAST_ERROR
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    with _MODEL_LOCK:
        if _MODEL_CACHE is not None:
            return _MODEL_CACHE
        try:
            from faster_whisper import WhisperModel  # type: ignore

            WHISPER_DIR.mkdir(parents=True, exist_ok=True)
            local_dir = WHISPER_DIR / WHISPER_MODEL_NAME
            if (local_dir / "model.bin").exists():
                _MODEL_CACHE = WhisperModel(
                    str(local_dir),
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=4,
                    local_files_only=True,
                )
            else:
                _MODEL_CACHE = WhisperModel(
                    WHISPER_MODEL_NAME,
                    device="cpu",
                    compute_type="int8",
                    download_root=str(WHISPER_DIR),
                    cpu_threads=4,
                )
            _LAST_ERROR = ""
            return _MODEL_CACHE
        except Exception as exc:
            _LAST_ERROR = str(exc)
            return None


def preload_whisper_model() -> bool:
    """Warm-load local Whisper model into RAM on server startup for sub-second STT."""
    return _load_whisper_model() is not None


def get_stt_capabilities() -> Dict[str, Any]:
    try:
        import faster_whisper  # type: ignore  # noqa: F401

        return {
            "available": True,
            "engine": "faster_whisper",
            "model": WHISPER_MODEL_NAME,
            "loaded": _MODEL_CACHE is not None,
            "local_mic": _local_mic_available(),
            "error": _LAST_ERROR or None,
        }
    except Exception as exc:
        return {
            "available": False,
            "engine": "browser_only",
            "model": None,
            "loaded": False,
            "local_mic": _local_mic_available(),
            "error": str(exc),
        }


def _clean_stt_transcript(text: str, language: Optional[str]) -> str:
    """Fix common Whisper phonetic quirks for Egyptian/MSA Arabic campus terms."""
    out = (text or "").strip()
    if not out:
        return out
    if language == "ar" or re.search(r"[\u0600-\u06FF]", out):
        fixes = [
            (r"\bفي\s+نقاع[ةه]\b", "فين قاعة"),
            (r"\bفينقاع[ةه]\b", "فين قاعة"),
            (r"\bفوت\s*كورت\b", "فود كورت"),
            (r"\bفودكورت\b", "فود كورت"),
            (r"\b(?:إم|ام)\s*(?:إس|اس)\s*(?:إيه|ايه|أي|اي)\b", "MSA"),
            (r"\bام\s*اس\s*ايه\b", "MSA"),
            (r"\bشئون\s+الطلاب\b", "شؤون الطلاب"),
        ]
        for pat, rep in fixes:
            out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


def transcribe_float32_audio(
    audio_arr: np.ndarray,
    lang_hint: str = "auto",
) -> Dict[str, Any]:
    """Transcribe a 16 kHz mono float32 numpy array into text 100% offline via faster-whisper."""
    t0 = time.perf_counter()
    model = _load_whisper_model()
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

    hint = (lang_hint or "auto").strip().lower()
    language: Optional[str] = None
    if hint.startswith("ar"):
        language = "ar"
    elif hint.startswith("en"):
        language = "en"

    campus_prompt = (
        "فين قاعة C111؟ فين قاعة B205؟ فين غرفة الأتوبيس K108؟ ما هي مطاعم الفود كورت؟ ما هي كليات جامعة MSA؟ ما هي المصاريف الدراسية؟ فين شؤون الطلاب؟ فين المكتبة؟ كلية الهندسة، علوم الحاسب، طب الأسنان."
        if language == "ar"
        else "MSA University, Room C111, B205, K108, Building C, Student Affairs, food court, tuition fees, Faculty of Engineering, Computer Science, Dentistry, ELPT."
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
            beam_size=2 if language == "ar" else 1,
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
            "engine": f"faster_whisper:{WHISPER_MODEL_NAME}",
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
