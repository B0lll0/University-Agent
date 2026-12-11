"""Offline Text-to-Speech synthesizer for local workstation and Raspberry Pi.

Supports (in priority order):
- Piper neural TTS (offline, Arabic ar_JO-kareem + English en_US-lessac voices) - the
  engine recommended in the project brief; runs on Windows and Raspberry Pi
- Windows built-in SAPI via PowerShell System.Speech (zero external dependencies)
- Linux / Raspberry Pi: piper or espeak-ng when installed
Returns WAV bytes for local audio playback when browser SpeechSynthesis is unavailable
or when offline server TTS is explicitly selected.
"""

from __future__ import annotations

import os
import platform
import re
import queue
import shutil
import subprocess
import tempfile
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

from backend.config import PIPER_DIR, PIPER_VOICES


@lru_cache(maxsize=1)
def _find_piper() -> Optional[str]:
    if PIPER_DIR.exists():
        for name in ("piper.exe", "piper"):
            hits = sorted(PIPER_DIR.rglob(name))
            hits = [h for h in hits if h.is_file()]
            if hits:
                return str(hits[0])
    return shutil.which("piper")


def _piper_voice(lang: str) -> Optional[Path]:
    key = "ar" if lang.startswith("ar") else "en"
    voice = PIPER_VOICES.get(key)
    if voice and voice.exists():
        return voice
    if key == "en":
        fallback = PIPER_VOICES["en"].parent / "en_US-lessac-medium.onnx"
        if fallback.exists():
            return fallback
    return None


class _PiperWorker:
    """One Piper process that stays alive with its voice already loaded.

    Starting piper.exe and loading the .onnx voice costs about 2 s on every call, so the
    process is started once and fed one line of text per request (``--output_dir`` mode:
    Piper writes a WAV file and prints its path).
    """

    def __init__(self, piper_bin: str, voice: Path, length_scale: str) -> None:
        self.cmd = [piper_bin, "--model", str(voice), "--output_dir", "", "--length_scale", length_scale, "--quiet"]
        self.cwd = str(Path(piper_bin).parent)
        self.out_dir = Path(tempfile.mkdtemp(prefix="piper_"))
        self.cmd[4] = str(self.out_dir)
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.lines: "queue.Queue[str]" = queue.Queue()

    def _start(self) -> None:
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=self.cwd,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.lines = queue.Queue()
        proc, lines = self.proc, self.lines

        def _reader() -> None:
            for raw in proc.stdout:  # type: ignore[union-attr]
                lines.put(raw.decode("utf-8", "replace").strip())

        threading.Thread(target=_reader, daemon=True).start()

    def _stop(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None

    def synthesize(self, text: str, timeout: float = 30.0) -> Optional[bytes]:
        one_line = " ".join(text.split())
        with self.lock:
            for _attempt in range(2):
                if self.proc is None or self.proc.poll() is not None:
                    self._start()
                try:
                    self.proc.stdin.write((one_line + "\n").encode("utf-8"))  # type: ignore[union-attr]
                    self.proc.stdin.flush()  # type: ignore[union-attr]
                    path = Path(self.lines.get(timeout=timeout))
                    data = path.read_bytes()
                    path.unlink(missing_ok=True)
                    if len(data) > 44:
                        return data
                except Exception:
                    self._stop()  # broken pipe or timeout: restart once
            return None


_WORKERS: Dict[Tuple[str, str], _PiperWorker] = {}
_WORKERS_LOCK = threading.Lock()
_CACHE: "OrderedDict[Tuple[str, str, str], bytes]" = OrderedDict()
_CACHE_MAX = 600  # pre-warmed answer openings + recent pieces


# The Arabic voice (ar_JO kareem) speaks slowly, ~8 characters/s against ~16 for English,
# so Arabic runs 20 % faster at the same "rate" setting (~10 chars/s).
_ARABIC_SPEED = 0.8


def _length_scale(rate: float, lang: str = "en") -> str:
    # length_scale > 1 = slower speech, < 1 = faster
    scale = 1.0 / max(0.5, rate) * (_ARABIC_SPEED if lang.startswith("ar") else 1.0)
    return f"{max(0.6, min(1.6, scale)):.2f}"


def _piper_worker(lang: str, rate: float) -> Optional[_PiperWorker]:
    piper_bin, voice = _find_piper(), _piper_voice(lang)
    if not piper_bin or not voice:
        return None
    key = (str(voice), _length_scale(rate, lang))
    with _WORKERS_LOCK:
        if key not in _WORKERS:
            _WORKERS[key] = _PiperWorker(piper_bin, voice, key[1])
        return _WORKERS[key]


_PY_VOICES: Dict[str, object] = {}
_PY_LOCKS: Dict[str, threading.Lock] = {"ar": threading.Lock(), "en": threading.Lock()}
_PY_FAILED = False


_FINAL_HARAKAT = re.compile(r"[\u064C-\u0650]+(?=[^\u0621-\u0652]|$)")


class _PausalDiacritizer:
    """Piper's Arabic diacritizer, minus the case ending on the last letter of each word.

    The model writes full classical endings ("maktabu alqabuuli fii jihati ..."), which makes
    Egyptian sentences sound like formal recitation and ~8 % longer. People (and Egyptian
    Arabic) say words in pausal form: "maktab alqabuul fii jihat ...". Tanween fath (-an,
    as in "أولاً") is kept."""

    def __init__(self) -> None:
        from piper_tts.tashkeel import TashkeelDiacritizer  # type: ignore

        self._model = TashkeelDiacritizer()

    def __call__(self, text: str, taskeen_threshold: Optional[float] = None) -> str:
        return _FINAL_HARAKAT.sub("", self._model(text, taskeen_threshold=taskeen_threshold))


_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")


def _speakable(text: str) -> str:
    """Say e-mail addresses the way people read them out ("info at msa dot edu dot E G");
    the voices otherwise read ".eg" as "for example"."""

    def _say(m: "re.Match[str]") -> str:
        user, domain = m.group(0).split("@", 1)
        parts = [("E G" if part.lower() == "eg" else part) for part in domain.split(".")]
        return f"{user} at {' dot '.join(parts)}"

    return _EMAIL.sub(_say, text)


def _decode_wav_pcm(wav_bytes: bytes):
    """Decode mono/stereo 16-bit WAV bytes to (float32 array in [-1, 1], sample_rate)."""
    import io
    import wave
    import numpy as np

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2 or not raw:
        return np.zeros(0, dtype=np.float32), sr or 22050
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr


def _trim_silence_pcm(x, sr: int, pad_ms: int = 30):
    import numpy as np

    if x.size == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if peak < 1e-4:
        return x
    idx = np.nonzero(np.abs(x) > max(0.012, 0.02 * peak))[0]
    if idx.size == 0:
        return x
    pad = int(sr * pad_ms / 1000)
    return x[max(0, int(idx[0]) - pad) : min(x.size, int(idx[-1]) + pad)]


def _resample_pcm(x, src_sr: int, dst_sr: int):
    import numpy as np

    if src_sr == dst_sr or x.size == 0:
        return x
    n_out = max(1, int(round(x.size * dst_sr / src_sr)))
    t_old = np.linspace(0.0, 1.0, x.size, endpoint=False)
    t_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(t_new, t_old, x).astype(np.float32)


def _encode_wav_pcm(x, sr: int) -> bytes:
    import io
    import wave
    import numpy as np

    clipped = np.clip(x, -0.98, 0.98)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _stitch_bilingual_ar(text: str, rate: float) -> Optional[bytes]:
    """Synthesize a mixed Arabic+English sentence cleanly by routing Arabic runs to the Arabic
    voice and English emails/domains/acronyms/phrases to the native English Piper voice, matched
    in sample rate and RMS loudness with natural micro-pauses."""
    import numpy as np
    from backend.arabic_speech import split_bilingual_ar

    cache_key = ("ar_mix", _length_scale(rate, "ar"), text)
    if cache_key in _CACHE:
        _CACHE.move_to_end(cache_key)
        return _CACHE[cache_key]

    segments = split_bilingual_ar(text)
    if not segments or not any(lang == "en" for lang, _ in segments):
        return None

    rendered = []
    target_sr = 22050
    ar_rms_vals = []

    for seg_lang, seg_text in segments:
        seg_rate = rate if seg_lang == "ar" else max(0.85, rate * 0.95)
        wav_bytes = _synthesize_piper_fast(seg_text, seg_lang, seg_rate)
        if not wav_bytes:
            continue
        pcm, sr = _decode_wav_pcm(wav_bytes)
        pcm = _trim_silence_pcm(pcm, sr, pad_ms=30)
        if pcm.size == 0:
            continue
        if seg_lang == "ar":
            target_sr = sr
            rms = float(np.sqrt(np.mean(pcm * pcm)))
            if rms > 0.005:
                ar_rms_vals.append(rms)
        rendered.append((seg_lang, pcm, sr))

    if not rendered:
        return None

    ref_rms = float(np.median(ar_rms_vals)) if ar_rms_vals else 0.14
    gap = np.zeros(int(target_sr * 0.045), dtype=np.float32)  # 45 ms natural breath between languages
    parts = []
    for idx, (seg_lang, pcm, sr) in enumerate(rendered):
        pcm = _resample_pcm(pcm, sr, target_sr)
        if seg_lang == "en":
            en_rms = float(np.sqrt(np.mean(pcm * pcm)))
            if en_rms > 0.005:
                gain = max(0.55, min(1.55, ref_rms / en_rms))
                pcm = np.tanh((pcm * gain) * 1.05) / 1.05
        # Soft 6 ms fade-in/out on edges to prevent any click at stitch points
        fade = min(int(target_sr * 0.006), pcm.size // 4)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            pcm = pcm.copy()
            pcm[:fade] *= ramp
            pcm[-fade:] *= ramp[::-1]
        if idx > 0:
            parts.append(gap)
        parts.append(pcm)

    out_wav = _encode_wav_pcm(np.concatenate(parts), target_sr)
    if len(out_wav) <= 44:
        return None
    _CACHE[cache_key] = out_wav
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return out_wav


def _py_voice(key: str):
    """Load (once) the in-process Piper voice for "en"/"ar"; None if unavailable."""
    voice_path = _piper_voice(key)
    if not voice_path:
        return None
    from piper_tts import PiperVoice  # type: ignore

    with _PY_LOCKS[key]:
        if key not in _PY_VOICES:
            _PY_VOICES[key] = PiperVoice.load(str(voice_path))
            if key == "ar":
                _PY_VOICES[key].tashkeel_diacritizier = _PausalDiacritizer()
    return _PY_VOICES[key]


def _synthesize_python_piper(text: str, lang: str, rate: float) -> Optional[bytes]:
    """In-process Piper (pip package piper-tts): the voice AND the Arabic diacritics (tashkeel)
    model stay in memory. piper.exe reloads the tashkeel model on every call, which costs
    ~1.1 s per Arabic phrase; in-process it is ~0.1-0.5 s."""
    global _PY_FAILED
    if _PY_FAILED:
        return None
    key = "ar" if lang.startswith("ar") else "en"
    voice_path = _piper_voice(key)
    if not voice_path:
        return None
    try:
        import io
        import wave

        from piper_tts import SynthesisConfig  # type: ignore

        _py_voice(key)
        with _PY_LOCKS[key]:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav_file:
                _PY_VOICES[key].synthesize_wav(  # type: ignore[attr-defined]
                    text, wav_file, syn_config=SynthesisConfig(length_scale=float(_length_scale(rate, key)))
                )
        data = buf.getvalue()
        return data if len(data) > 44 else None
    except ImportError:
        _PY_FAILED = True  # package not installed: use piper.exe
        return None
    except Exception:
        return None


def _synthesize_piper_fast(text: str, lang: str, rate: float) -> Optional[bytes]:
    key = ("ar" if lang.startswith("ar") else "en", _length_scale(rate, lang), text)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    data = _synthesize_python_piper(text, lang, rate)
    if not data:
        worker = _piper_worker(lang, rate)
        data = worker.synthesize(text) if worker else None
    if data:
        _CACHE[key] = data
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return data


def warm_up_piper() -> None:
    """Load both voices in the background when the app starts, so the first answer is fast."""

    def _run() -> None:
        for lang, text in (("en", "Hello."), ("ar", "أهلاً.")):
            try:
                _synthesize_piper_fast(text, lang, 1.0)
            except Exception:
                pass

    threading.Thread(target=_run, daemon=True).start()


def _synthesize_piper(text: str, lang: str, rate: float, wav_path: Path) -> bool:
    piper_bin, voice = _find_piper(), _piper_voice(lang)
    if not piper_bin or not voice:
        return False
    length_scale = _length_scale(rate, lang)
    res = subprocess.run(
        [piper_bin, "--model", str(voice), "--output_file", str(wav_path), "--length_scale", length_scale],
        input=text.encode("utf-8"),
        capture_output=True,
        timeout=30,
        check=False,
        cwd=str(Path(piper_bin).parent),
    )
    return res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44


def get_tts_capabilities() -> Dict[str, object]:
    system = platform.system().lower()
    if _find_piper() and (_piper_voice("en") or _piper_voice("ar")):
        voices = [k for k in ("ar", "en") if _piper_voice(k)]
        return {"available": True, "engine": "piper", "voices": voices}
    if system == "windows":
        return {"available": True, "engine": "windows_sapi"}
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return {"available": True, "engine": "espeak"}
    return {"available": False, "engine": "browser_only"}


# Said at once when an answer needs the LLM and nothing is ready after ~0.7 s (see app.js).
THINKING_PHRASES = {"en": "One moment.", "ar": "لحظة واحدة."}


def speech_pieces(text: str, arabic: bool, short_opener: bool = True) -> "list[str]":
    """Python copy of splitForSpeech() in static/js/app.js: the pieces the page asks /api/tts
    for, in order (sentences, long ones cut at ~140 chars, a short first clause)."""
    clean = re.sub(r"https?://\S+", "", text or "")
    clean = re.sub(r"[•*#_`]", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        return []
    pieces: "list[str]" = []
    for sentence in re.findall(r"(?:[^.!?؟\n]|\.(?=\S))+[.!?؟]*", clean) or [clean]:
        rest = sentence.strip()
        while len(rest) > 140:
            probe = re.sub(r"(\d),(?=\d)", "\\1\0", rest)  # never cut "274,680" at its comma
            cut = max(probe.rfind("،", 0, 141), probe.rfind(",", 0, 141), probe.rfind(":", 0, 141), probe.rfind(" ", 0, 141))
            at = cut + 1 if cut > 40 else 140
            pieces.append(rest[:at].strip())
            rest = rest[at:].strip()
        if rest:
            pieces.append(rest)
    max_words = 5 if arabic else 8
    words = pieces[0].split(" ")
    if short_opener and len(words) > max_words + 2:
        cut_at = max_words
        for i in range(2, max_words + 1):
            if re.search(r"[,،:;]$", words[i - 1]):
                cut_at = i
                break
        pieces[0:1] = [" ".join(words[:cut_at]), " ".join(words[cut_at:])]
    return [p for p in pieces if re.search(r"[^\W_]", p)]


def first_speech_piece(text: str, arabic: bool) -> str:
    """The piece the page plays first (splitForSpeech(text)[0] in app.js)."""
    pieces = speech_pieces(text, arabic)
    return pieces[0] if pieces else ""


# ---------------------------------------------------------------- recorded Arabic voice
# Clips made once by scripts/render_arabic_voice.py with the Egyptian Nile-XTTS voice (too
# slow to run live on the kiosk laptop). Every piece of the prepared / location answers is
# recorded, so those answers play in the human voice from the first word to the last; any
# other Arabic text (LLM answers, room numbers) is spoken by Piper.
VOICE_AR_DIR = Path(__file__).resolve().parent.parent / "data" / "voice_ar"
_VOICE_AR_INDEX: Dict[str, str] = {}
_VOICE_AR_MTIME = -1.0


def voice_key(text: str) -> str:
    return " ".join((text or "").split()).strip().rstrip(":：.،, ")


_XTTS_URL = "http://127.0.0.1:8185"
_XTTS_PROC: Optional[subprocess.Popen] = None
_XTTS_LOCK = threading.Lock()


def _xtts_alive() -> bool:
    try:
        import requests

        r = requests.get(_XTTS_URL + "/health", timeout=0.6)
        return r.ok
    except Exception:
        return False


def _ensure_xtts_server(wait_s: float = 45.0) -> bool:
    """Start the local Damien Black Egyptian Arabic Nile-XTTS server on demand."""
    global _XTTS_PROC
    if _xtts_alive():
        return True
    root = Path(__file__).resolve().parent.parent
    py = root / "tools" / "xtts-venv" / "Scripts" / ("python.exe" if os.name == "nt" else "python")
    srv = root / "backend" / "xtts_ar_server.py"
    if not py.exists() or not srv.exists():
        return False
    with _XTTS_LOCK:
        if _xtts_alive():
            return True
        if _XTTS_PROC is None or _XTTS_PROC.poll() is not None:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            _XTTS_PROC = subprocess.Popen(
                [str(py), "-B", str(srv)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=str(root),
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    import time

    deadline = time.time() + wait_s
    while time.time() < deadline:
        if _xtts_alive():
            return True
        if _XTTS_PROC is not None and _XTTS_PROC.poll() is not None:
            return False
        time.sleep(0.5)
    return False


def _live_nile_xtts(text: str) -> Optional[bytes]:
    """Synthesize a brand-new Arabic sentence in the Damien Black Egyptian voice and cache it."""
    if not _ensure_xtts_server():
        return None
    try:
        import requests

        r = requests.post(_XTTS_URL + "/tts", json={"text": text}, timeout=90)
        if r.ok and len(r.content) > 44:
            return r.content
    except Exception:
        pass
    return None


def _recorded_arabic(text: str) -> Optional[bytes]:
    global _VOICE_AR_INDEX, _VOICE_AR_MTIME
    index_path = VOICE_AR_DIR / "index.json"
    try:
        mtime = index_path.stat().st_mtime
    except OSError:
        return None
    if mtime != _VOICE_AR_MTIME:  # re-read after new clips are recorded (no restart needed)
        try:
            import json

            _VOICE_AR_INDEX = {voice_key(k): v for k, v in json.loads(index_path.read_text(encoding="utf-8")).items()}
            _VOICE_AR_MTIME = mtime
        except Exception:
            return None
    name = _VOICE_AR_INDEX.get(voice_key(text))
    if not name:
        return None
    try:
        return (VOICE_AR_DIR / name).read_bytes()
    except OSError:
        return None


def prewarm_tts_cache(texts: "list[Tuple[str, str]]") -> None:
    """Synthesize English Piper pieces in the background so they are cached before anyone asks.
    Arabic already plays in ~10 ms from pre-recorded Damien Black clips in data/voice_ar/."""

    def _run() -> None:
        for text, lang in texts:
            if (lang or "").startswith("ar"):
                continue
            try:
                synthesize_wav(text, lang=lang, rate=1.0)
            except Exception:
                pass

    threading.Thread(target=_run, daemon=True).start()


def synthesize_wav(text: str, lang: str = "en", rate: float = 1.0) -> Optional[bytes]:
    """Generate offline WAV audio bytes for the given text."""
    clean = " ".join((text or "").split()).strip()
    if not clean:
        return None
    if lang.startswith("ar"):
        recorded = _recorded_arabic(clean)  # human Egyptian voice (Damien Black AR + male Ryan EN)
        if recorded:
            return recorded
        # Live Egyptian Arabic via Damien Black Nile-XTTS (auto-cached into data/voice_ar/).
        # Old slow/robotic Jordanian Piper (ar_JO-kareem) and Windows SAPI are never used for Arabic.
        return _live_nile_xtts(clean[:350])
    else:
        clean = _speakable(clean[:700])

    # Piper keeps the last 600 pieces (the opening of every prepared answer is cached at
    # start-up), so a repeated answer starts playing in ~10 ms instead of 0.2-0.5 s.
    fast = _synthesize_piper_fast(clean, lang, rate)
    if fast:
        return fast

    system = platform.system().lower()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)

    try:
        if _synthesize_piper(clean, lang, rate, wav_path):
            return wav_path.read_bytes()

        if system == "windows":
            sapi_rate = max(-5, min(5, int(round((rate - 1.0) * 6))))
            lang_prefix = "ar" if lang.startswith("ar") else "en"
            ps_script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Rate = {sapi_rate}; "
                f"$v = $s.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq '{lang_prefix}' }} | Select-Object -First 1; "
                "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
                "$s.SetOutputToWaveFile($env:CAMPUS_TTS_OUT); "
                "$s.Speak($env:CAMPUS_TTS_TEXT); "
                "$s.Dispose();"
            )
            env = os.environ.copy()
            env["CAMPUS_TTS_OUT"] = str(wav_path)
            env["CAMPUS_TTS_TEXT"] = clean
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                env=env,
                capture_output=True,
                timeout=12,
                check=False,
            )
            if res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44:
                return wav_path.read_bytes()
            return None

        espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak_bin:
            voice = "ar" if lang.startswith("ar") else "en"
            wpm = str(max(110, min(240, int(165 * rate))))
            res = subprocess.run(
                [espeak_bin, "-v", voice, "-s", wpm, "-w", str(wav_path), clean],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44:
                return wav_path.read_bytes()
        return None
    except Exception:
        return None
    finally:
        try:
            wav_path.unlink(missing_ok=True)
        except Exception:
            pass
