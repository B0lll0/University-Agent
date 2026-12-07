"""Offline Speech-to-Text engine powered by local faster-whisper (CTranslate2 INT8).

Supports both Egyptian/Modern Standard Arabic and English completely offline
with zero cloud API dependency and zero external ffmpeg binary required.
"""

from __future__ import annotations

import io
import os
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

# Local host/kiosk microphone recorder state (Raspberry Pi USB mic / Windows PC)
_MIC_LOCK = threading.Lock()
_MIC_STREAM: Optional[Any] = None
_MIC_FRAMES: list[np.ndarray] = []
_MIC_STARTED_AT: float = 0.0
_MIC_HEARD_SPEECH: bool = False
_MIC_LAST_VOICE_AT: float = 0.0
_MIC_LAST_RMS: float = 0.0


def _local_mic_available() -> bool:
    try:
        import sounddevice as sd  # type: ignore

        devs = sd.query_devices()
        return any(d.get("max_input_channels", 0) > 0 for d in devs)
    except Exception:
        return False


def start_local_mic_recording() -> Dict[str, Any]:
    """Start non-blocking 16 kHz mono capture from the local PC / Raspberry Pi USB microphone."""
    global _MIC_STREAM, _MIC_FRAMES, _MIC_STARTED_AT, _MIC_HEARD_SPEECH, _MIC_LAST_VOICE_AT, _MIC_LAST_RMS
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

        def _cb(indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
            global _MIC_HEARD_SPEECH, _MIC_LAST_VOICE_AT, _MIC_LAST_RMS
            chunk = indata[:, 0].copy()
            _MIC_FRAMES.append(chunk)
            rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
            _MIC_LAST_RMS = rms
            if rms > 0.012:
                _MIC_HEARD_SPEECH = True
                _MIC_LAST_VOICE_AT = time.perf_counter()

        try:
            stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=_cb)
            stream.start()
            _MIC_STREAM = stream
            _MIC_STARTED_AT = time.perf_counter()
            dev_info = sd.query_devices(sd.default.device[0]) if sd.default.device else {}
            return {"ok": True, "recording": True, "device": dev_info.get("name", "Default Microphone")}
        except Exception as exc:
            _MIC_STREAM = None
            return {"ok": False, "error": f"Could not open local microphone: {exc}"}


def get_local_mic_status() -> Dict[str, Any]:
    """Return live recording duration, RMS level, and auto-stop flag after 1.8s silence post-speech."""
    with _MIC_LOCK:
        active = _MIC_STREAM is not None
        now = time.perf_counter()
        dur = round(now - _MIC_STARTED_AT, 2) if (active and _MIC_STARTED_AT) else 0.0
        silent_after_speech = (now - _MIC_LAST_VOICE_AT) if (_MIC_HEARD_SPEECH and _MIC_LAST_VOICE_AT) else 0.0
        should_stop = active and (dur >= 12.0 or (_MIC_HEARD_SPEECH and dur >= 1.2 and silent_after_speech >= 1.8))
        return {
            "active": active,
            "duration_s": dur,
            "rms": round(_MIC_LAST_RMS, 4),
            "heard_speech": _MIC_HEARD_SPEECH,
            "should_stop": should_stop,
        }


def stop_local_mic_recording(lang_hint: str = "auto") -> Dict[str, Any]:
    """Stop local PC / Raspberry Pi microphone capture and transcribe offline with faster-whisper."""
    global _MIC_STREAM, _MIC_FRAMES, _MIC_STARTED_AT, _MIC_HEARD_SPEECH, _MIC_LAST_VOICE_AT, _MIC_LAST_RMS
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
        _MIC_STARTED_AT = 0.0
        _MIC_HEARD_SPEECH = False
        _MIC_LAST_VOICE_AT = 0.0
        _MIC_LAST_RMS = 0.0

    if not frames:
        return {"ok": False, "error": "No microphone audio captured. Please click Speak to Jarvis and try again."}

    audio_arr = np.concatenate(frames).astype(np.float32)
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
        "جامعة MSA، قاعة C111، قاعة B205، غرفة K108، مبنى A، مبنى B، مبنى C، فود كورت، شؤون الطلاب، المصاريف الدراسية، كلية الهندسة، علوم الحاسب، طب الأسنان."
        if language == "ar"
        else "MSA University, Room C111, B205, K108, Building C, Student Affairs, food court, tuition fees, Faculty of Engineering, Computer Science, Dentistry, ELPT."
    )

    try:
        arr = audio_arr.astype(np.float32)
        # Auto-gain normalization so quiet laptop/USB mics transcribe accurately
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak < 0.002:
            return {
                "ok": False,
                "error": "No speech detected in the recording. Check your microphone input level and speak clearly.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        if 0.002 <= peak < 0.65:
            gain = min(12.0, 0.85 / peak)
            arr = np.clip(arr * gain, -1.0, 1.0).astype(np.float32)

        segments, info = model.transcribe(
            arr,
            language=language,
            beam_size=1,
            best_of=1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350},
            initial_prompt=campus_prompt,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
        if not text:
            # Retry without strict VAD in case quiet speech was trimmed
            segments2, info = model.transcribe(
                arr,
                language=language,
                beam_size=1,
                best_of=1,
                vad_filter=False,
                initial_prompt=campus_prompt,
            )
            text = " ".join(seg.text.strip() for seg in segments2 if seg.text and seg.text.strip()).strip()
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
