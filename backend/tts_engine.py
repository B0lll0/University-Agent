"""Offline Neural Text-to-Speech synthesizer (Piper ONNX + Windows SAPI / espeak fallback).

Prioritizes local Piper neural ONNX voices for natural Arabic (`ar_JO-kareem-medium`)
and English (`en_US-lessac-medium`) speech with zero internet required and zero
letter-by-letter pronunciation glitches.
"""

from __future__ import annotations

import io
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Dict, Optional

VOICES_DIR = Path(__file__).resolve().parent.parent / "data" / "piper_voices"
_VOICE_CACHE: Dict[str, Any] = {}
_VOICE_LOCK = threading.Lock()


def _find_piper_model(lang: str) -> Optional[Path]:
    if not VOICES_DIR.exists():
        return None
    is_ar = lang.lower().startswith("ar")
    patterns = ("ar_*.onnx", "*kareem*.onnx") if is_ar else ("en_*.onnx", "*lessac*.onnx")
    for pat in patterns:
        matches = sorted(VOICES_DIR.glob(pat))
        if matches:
            return matches[0]
    return None


def _load_piper_voice(lang: str) -> Optional[Any]:
    key = "ar" if lang.lower().startswith("ar") else "en"
    if key in _VOICE_CACHE:
        return _VOICE_CACHE[key]
    model_path = _find_piper_model(key)
    if not model_path:
        return None
    with _VOICE_LOCK:
        if key in _VOICE_CACHE:
            return _VOICE_CACHE[key]
        try:
            from piper import PiperVoice  # type: ignore

            voice = PiperVoice.load(str(model_path))
            _VOICE_CACHE[key] = voice
            return voice
        except Exception:
            return None


def preload_piper_voices() -> Dict[str, bool]:
    """Warm-load Arabic and English Piper ONNX voices into RAM for sub-second TTS."""
    return {
        "ar": _load_piper_voice("ar") is not None,
        "en": _load_piper_voice("en") is not None,
    }


def get_tts_capabilities() -> Dict[str, object]:
    ar_model = _find_piper_model("ar")
    en_model = _find_piper_model("en")
    if ar_model or en_model:
        return {
            "available": True,
            "engine": "piper_neural",
            "arabic_voice": ar_model.stem if ar_model else None,
            "english_voice": en_model.stem if en_model else None,
        }
    system = platform.system().lower()
    if system == "windows":
        return {"available": True, "engine": "windows_sapi"}
    if shutil.which("piper"):
        return {"available": True, "engine": "piper_cli"}
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return {"available": True, "engine": "espeak"}
    return {"available": False, "engine": "browser_only"}


def _prepare_speech_text(text: str, is_ar: bool) -> str:
    """Clean markdown/symbols so Arabic & English neural voices speak smoothly without spelling out tokens."""
    t = text or ""

    # If the answer is a long multi-row table/directory (e.g. 11 faculties or 11-faculty tuition fees table),
    # speak the intro + closing prompt concisely (~5s) instead of droning through dozens of table numbers for 45s.
    bullet_lines = [ln.strip() for ln in t.splitlines() if ln.strip().startswith(("•", "-", "*"))]
    if len(bullet_lines) >= 5 and len(t) > 360:
        non_bullets = [ln.strip() for ln in t.splitlines() if ln.strip() and not ln.strip().startswith(("•", "-", "*"))]
        intro = non_bullets[0].rstrip(":") if non_bullets else ""
        outro = non_bullets[-1].rstrip(":") if len(non_bullets) >= 2 else ""
        if intro and outro and intro != outro:
            t = f"{intro}. {outro}"
        elif intro:
            t = f"{intro}، التفاصيل الكاملة معروضة أمامك على الشاشة." if is_ar else f"{intro}. The full details are shown on screen."

    # Remove markdown formatting & bullet symbols
    t = re.sub(r"[`*_#>\[\]]+", " ", t)
    t = re.sub(r"[•·|]+", "، " if is_ar else ", ", t)
    t = re.sub(r"https?://\S+", "", t)

    if is_ar:
        # Convert common campus Latin abbreviations, currency codes & loanwords into natural vocalized Arabic
        replacements = [
            (r"\bMSA\b", "إمْ إِسْ أَيْ"),
            (r"\bSSB\b", "مبنى خدمات الطلاب"),
            (r"\bEGP\b", "جنيه مصري"),
            (r"\bUSD\b", "دولار أمريكي"),
            (r"\bGPA\b", "المعدل التراكمي"),
            (r"\bCGPA\b", "المعدل التراكمي"),
            (r"\bELPT\b", "اختبار تحديد مستوى الإنجليزية"),
            (r"\bCat\s*([A-D])\b", r"فئة \1"),
            (r"£\s*(\d+)", r"\1 جنيه إسترليني"),
            (r"\$\s*([\d,]+)", r"\1 دولار"),
            (r"\b1st\s*Sem\b", "الترم الأول"),
            (r"\b2nd\s*Sem\b", "الترم الثاني"),
            (r"فود\s+كورت", "فُود كُورت"),
            (r"غرفة\s+0(\d)\b", r"غرفة \1"),
        ]
        for pat, rep in replacements:
            t = re.sub(pat, rep, t, flags=re.IGNORECASE)
        # Strip Latin-only parentheticals (e.g. "(Krispy Kreme)" after "كريسبي كريم") so Arabic Piper reads smoothly
        t = re.sub(r"\([A-Za-z0-9\s\-&'.]+\)", "", t)
        # Collapse double punctuation (e.g. ": ، " from heading + first bullet) so Piper does not insert extra long pauses
        t = re.sub(r":\s*[،,]+", ": ", t)
        t = re.sub(r"[،,]+\s*[،,]+", "، ", t)
        # Keep spoken Arabic concise and natural (first ~320 chars up to sentence/item end so long tables don't drag)
        t = re.sub(r"\s+", " ", t).strip()
        if len(t) > 320:
            cut = t[:320]
            for sep in (". ", "، ", "؟ ", "\n"):
                idx = cut.rfind(sep)
                if idx > 140:
                    cut = cut[: idx + 1]
                    break
            t = cut.strip()
        return t

    # English cleanups for smooth natural reading
    en_replacements = [
        (r"\bEGP\b", "Egyptian pounds"),
        (r"\b1st Sem\b", "First semester"),
        (r"\b2nd Sem\b", "Second semester"),
        (r"\bCat\s+([A-D])\b", r"Category \1"),
        (r"£\s*(\d+)", r"\1 British pounds"),
        (r"\$\s*([\d,]+)", r"\1 dollars"),
        (r"\bMSA\b", "M S A"),
        (r"\bSSB\b", "Student Services Building"),
    ]
    for pat, rep in en_replacements:
        t = re.sub(pat, rep, t, flags=re.IGNORECASE)
    # Remove any Arabic parentheticals from English speech so English voice never stutters on Arabic script
    t = re.sub(r"\([\u0600-\u06FF\s\d\-،؟!]+\)", "", t)
    t = re.sub(r"[\u0600-\u06FF]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > 360:
        cut = t[:360]
        for sep in (". ", "? ", ", "):
            idx = cut.rfind(sep)
            if idx > 160:
                cut = cut[: idx + 1]
                break
        t = cut.strip()
    return t


def synthesize_wav(text: str, lang: str = "en", rate: float = 1.0) -> Optional[bytes]:
    """Generate offline WAV audio bytes using Piper neural TTS (ar_JO-kareem / en_US-lessac) with fallback."""
    raw = text or ""
    ar_chars = len(re.findall(r"[\u0600-\u06FF]", raw))
    en_chars = len(re.findall(r"[A-Za-z]", raw))
    # Decide language by dominant script (handles Arabic answers with English parentheticals AND English with stray Arabic)
    if (ar_chars >= 3 and ar_chars > en_chars) or (ar_chars >= 20 and ar_chars >= en_chars * 0.35):
        is_ar = True
    elif en_chars >= 3 and en_chars > ar_chars:
        is_ar = False
    else:
        is_ar = lang.lower().startswith("ar")
    clean = _prepare_speech_text(raw, is_ar=is_ar)
    if not clean:
        return None

    # 1. Primary: Local Piper Neural ONNX Voice (fast, 100% offline, natural Arabic & English)
    voice = _load_piper_voice("ar" if is_ar else "en")
    if voice is not None:
        try:
            from piper.config import SynthesisConfig  # type: ignore

            # Piper length_scale < 1.0 speaks faster; ar_JO-kareem defaults slow, so 0.76 gives natural conversational Arabic
            clamped_rate = max(0.75, min(1.35, float(rate or 1.0)))
            base_scale = 0.76 if is_ar else 0.96
            syn_cfg = SynthesisConfig(
                length_scale=round(base_scale / clamped_rate, 3),
                noise_scale=0.55 if is_ar else 0.667,
                noise_w_scale=0.65 if is_ar else 0.8,
            )
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav_file:
                voice.synthesize_wav(clean, wav_file, syn_config=syn_cfg)
            data = buf.getvalue()
            if len(data) > 44:
                return data
        except Exception:
            # Fallback to default Piper synthesize_wav without syn_config if older piper API
            try:
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wav_file:
                    voice.synthesize_wav(clean, wav_file)
                data = buf.getvalue()
                if len(data) > 44:
                    return data
            except Exception:
                pass

    # 2. Fallback: Windows SAPI (English) or Linux espeak-ng
    system = platform.system().lower()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)

    try:
        if system == "windows" and not is_ar:
            sapi_rate = max(-5, min(5, int(round((rate - 1.0) * 6))))
            ps_script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Rate = {sapi_rate}; "
                "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'en' } | Select-Object -First 1; "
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
            voice_code = "ar" if is_ar else "en"
            wpm = str(max(110, min(240, int(165 * rate))))
            res = subprocess.run(
                [espeak_bin, "-v", voice_code, "-s", wpm, "-w", str(wav_path), clean],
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
