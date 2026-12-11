"""Record the kiosk's fixed Arabic answers in a human Egyptian voice (Nile-XTTS).

Step 2 of the recorded Arabic voice (step 1: scripts/list_arabic_speech.py). Run with the
separate voice environment (PyTorch + coqui-tts, see README):
    tools\\xtts-venv\\Scripts\\python.exe -B scripts\\render_arabic_voice.py
Needs tools/nile_xtts/ (model from huggingface.co/KickItLikeShika/NileTTS-XTTS, Apache-2.0)
and tools/nile_xtts/reference.wav: 10-15 s of a consenting speaker in Egyptian Arabic.

Writes data/voice_ar/<id>.wav + index.json (piece text -> file). backend/tts_engine.py plays
these instead of Piper. Already recorded pieces are skipped, so it can be stopped and re-run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODEL_DIR = ROOT / "tools" / "nile_xtts"
OUT_DIR = ROOT / "data" / "voice_ar"
PIPER_BIN = ROOT / "tools" / "piper" / "piper.exe"
EN_VOICE = ROOT / "tools" / "voices" / "en_US-ryan-medium.onnx"
RATE = 24000

from backend.arabic_speech import spoken_ar, split_bilingual_ar  # noqa: E402  (shared with the live voice)


def _synth_en_ryan_24k(text: str) -> np.ndarray:
    """Synthesize an English email/acronym/phrase with male en_US-ryan-medium at 24 kHz float32."""
    if not text.strip() or not PIPER_BIN.exists() or not EN_VOICE.exists():
        return np.zeros(0, dtype=np.float32)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    try:
        res = subprocess.run(
            [str(PIPER_BIN), "--model", str(EN_VOICE), "--output_file", str(wav_path), "--length_scale", "1.05"],
            input=text.encode("utf-8"),
            capture_output=True,
            timeout=30,
            check=False,
            cwd=str(PIPER_BIN.parent),
        )
        if res.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size <= 44:
            return np.zeros(0, dtype=np.float32)
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if sr != RATE and pcm.size > 0:
            n_out = max(1, int(round(pcm.size * RATE / sr)))
            pcm = np.interp(np.linspace(0.0, 1.0, n_out, endpoint=False), np.linspace(0.0, 1.0, pcm.size, endpoint=False), pcm).astype(np.float32)
        return trim(pcm, pad_ms=35)
    finally:
        wav_path.unlink(missing_ok=True)


def chunks(text: str, limit: int = 150) -> "list[str]":
    """XTTS reads Arabic well up to ~160 characters; numbers written out can push a piece past
    that, so split at a comma (or space) near the limit."""
    out = []
    while len(text) > limit:
        cut = max(text.rfind("،", 0, limit), text.rfind(",", 0, limit), text.rfind(":", 0, limit))
        if cut < limit // 3:
            cut = text.rfind(" ", 0, limit)
        cut = cut if cut > 0 else limit
        out.append(text[: cut + 1].strip())
        text = text[cut + 1:].strip()
    return out + ([text] if text else [])


# ---------------------------------------------------------------- audio helpers
def trim(x: np.ndarray, pad_ms: int = 80) -> np.ndarray:
    if not len(x):
        return x
    thr = 0.02 * np.max(np.abs(x))
    idx = np.nonzero(np.abs(x) > thr)[0]
    if len(idx):
        pad = RATE * pad_ms // 1000
        x = x[max(0, idx[0] - pad): idx[-1] + pad]
    return x


def _audio_quality_ok(x: np.ndarray, text: str) -> tuple[bool, str]:
    """Reject XTTS hallucinations (excessive length) or female voice drift (>165 Hz) on male speakers."""
    dur = len(x) / RATE
    if dur > max(2.6, len(text) * 0.16):
        return False, f"too long ({dur:.1f}s for {len(text)}ch)"
    step = int(RATE * 0.03)
    win = int(RATE * 0.04)
    min_lag, max_lag = int(RATE / 320), int(RATE / 70)
    f0s = []
    for start in range(0, len(x) - win, step):
        seg = x[start : start + win]
        if float(np.sqrt(np.mean(seg * seg))) < 0.035:
            continue
        seg = seg - np.mean(seg)
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        if ac[0] <= 0:
            continue
        sub = ac[min_lag:max_lag]
        if sub.size == 0:
            continue
        best = int(np.argmax(sub)) + min_lag
        if ac[best] / ac[0] > 0.50:
            f0s.append(RATE / best)
    if f0s:
        arr = np.array(f0s)
        med = float(np.median(arr))
        frac_hi = float(np.mean(arr > 165))
        if med > 148 or frac_hi >= 0.20:
            return False, f"pitch drift (med={med:.0f}Hz, hi={frac_hi*100:.0f}%)"
    return True, "ok"


def write_wav(path: Path, x: np.ndarray) -> None:
    # Consistent RMS loudness (0.16) across all clips so pace/volume never jumps between pieces
    if len(x):
        rms = float(np.sqrt(np.mean(x * x)))
        if rms > 1e-4:
            gain = min(0.95 / max(1e-4, float(np.max(np.abs(x)))), 0.16 / rms)
            x = np.tanh((x * gain) * 1.05) / 1.05
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(pcm.tobytes())


# Built-in XTTS-v2 studio voices to audition (3 male, 3 female); any name in speakers_xtts.pth works.
SAMPLE_SPEAKERS = ["Damien Black", "Viktor Eka", "Craig Gutsy", "Ana Florence", "Claribel Dervla", "Daisy Studious"]


def find_reference() -> Path:
    for ext in ("wav", "mp3", "m4a", "flac", "ogg"):
        p = MODEL_DIR / f"reference.{ext}"
        if p.exists():
            return p
    return None  # type: ignore[return-value]


def voice_latents(model, speaker_name: str):
    """(gpt_cond_latent, speaker_embedding): a built-in XTTS studio speaker
    (tools/nile_xtts/speakers_xtts.pth, from coqui/XTTS-v2) or tools/nile_xtts/reference.wav."""
    import torch

    if speaker_name:
        speakers = torch.load(str(MODEL_DIR / "speakers_xtts.pth"), map_location="cpu", weights_only=False)
        if speaker_name not in speakers:
            sys.exit(f"Unknown speaker {speaker_name!r}. Built-in speakers: {', '.join(sorted(speakers))}")
        s = speakers[speaker_name]
        return s["gpt_cond_latent"], s["speaker_embedding"]
    ref = find_reference()
    if ref is None:
        sys.exit(f"Give --speaker NAME (built-in voice) or put a 10-15 s recording at {MODEL_DIR / 'reference.wav'}.")
    return model.get_conditioning_latents(audio_path=[str(ref)], gpt_cond_len=12, max_ref_length=20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", default="", help="built-in XTTS speaker name, e.g. 'Damien Black' (no recording needed)")
    ap.add_argument("--samples", action="store_true", help="say one sentence with several built-in speakers into data/voice_ar/samples/")
    ap.add_argument("--limit", type=int, default=0, help="record only the first N new pieces (for a quick listen)")
    ap.add_argument("--redo", action="store_true", help="record every piece again (e.g. after changing the reference voice)")
    ap.add_argument("--pieces-file", default="", help="optional JSON list of specific pieces to record/re-record first")
    ap.add_argument("--show-text", action="store_true", help="only print how each piece will be read")
    args = ap.parse_args()

    pieces_src = Path(args.pieces_file) if args.pieces_file else (OUT_DIR / "pieces.json")
    pieces = json.loads(pieces_src.read_text(encoding="utf-8"))
    if args.show_text:
        for p in pieces:
            print(f"{p}\n   -> {split_bilingual_ar(p)}")
        return

    import torch
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))
    config = XttsConfig()
    config.load_json(str(MODEL_DIR / "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_path=str(MODEL_DIR / "model.pth"), vocab_path=str(MODEL_DIR / "vocab.json"),
                          use_deepspeed=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    if args.samples:  # audition: the same sentence in several built-in voices
        sample_dir = OUT_DIR / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        text = spoken_ar("أهلاً بيك في جامعة MSA، أنا جارفيس. مكتب القبول في جهة كليات الآداب، وتقدر تسأليني عن المصاريف والأوراق المطلوبة.")
        names = sorted(torch.load(str(MODEL_DIR / "speakers_xtts.pth"), map_location="cpu", weights_only=False))
        picks = [n for n in SAMPLE_SPEAKERS if n in names] or names[:6]
        for name in picks:
            lat, emb = voice_latents(model, name)
            with torch.inference_mode():
                out = model.inference(text, "ar", lat, emb, temperature=0.65, repetition_penalty=5.0, top_p=0.85)
            path = sample_dir / f"{name.replace(' ', '_')}.wav"
            write_wav(path, trim(np.asarray(out["wav"], dtype=np.float32)))
            print("sample:", path, flush=True)
        return

    latent, speaker = voice_latents(model, args.speaker)

    index_path = OUT_DIR / "index.json"
    index = {} if args.redo or not index_path.exists() else json.loads(index_path.read_text(encoding="utf-8"))
    todo = pieces if args.pieces_file else [p for p in pieces if p not in index]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(pieces)} pieces, {len(todo)} to record on {device}, voice {args.speaker or 'reference.wav'}", flush=True)
    started = time.perf_counter()
    for i, piece in enumerate(todo, 1):
        name = hashlib.sha1(piece.encode("utf-8")).hexdigest()[:16] + ".wav"
        t0 = time.perf_counter()
        rendered_segs = []
        ar_rms_vals = []
        for seg_lang, seg_text in split_bilingual_ar(piece):
            if seg_lang == "en":
                en_arr = _synth_en_ryan_24k(seg_text)
                if en_arr.size:
                    rendered_segs.append(("en", en_arr))
                continue
            for chunk in chunks(seg_text):
                clean_chunk = chunk.rstrip(":،, ").strip()
                if not clean_chunk:
                    continue
                wav_arr = None
                for attempt_idx, temp in enumerate((0.35, 0.28, 0.22)):
                    torch.manual_seed(42 + attempt_idx)
                    with torch.inference_mode():
                        out = model.inference(
                            clean_chunk, "ar", latent, speaker,
                            temperature=temp, repetition_penalty=5.0, top_k=30, top_p=0.75, speed=1.0,
                        )
                    cand = trim(np.asarray(out["wav"], dtype=np.float32), pad_ms=45)
                    ok, reason = _audio_quality_ok(cand, clean_chunk)
                    wav_arr = cand
                    if ok:
                        break
                    print(f"    retry ({reason}) -> {clean_chunk[:40]}", flush=True)
                if wav_arr is not None and wav_arr.size:
                    rms = float(np.sqrt(np.mean(wav_arr * wav_arr)))
                    if rms > 0.005:
                        ar_rms_vals.append(rms)
                    rendered_segs.append(("ar", wav_arr))
        if not rendered_segs:
            continue
        ref_rms = float(np.median(ar_rms_vals)) if ar_rms_vals else 0.14
        parts = []
        gap = np.zeros(int(RATE * 0.055), dtype=np.float32)
        for idx_s, (seg_lang, arr_s) in enumerate(rendered_segs):
            if seg_lang == "en":
                en_rms = float(np.sqrt(np.mean(arr_s * arr_s)))
                if en_rms > 0.005:
                    gain = max(0.55, min(1.55, ref_rms / en_rms))
                    arr_s = np.tanh((arr_s * gain) * 1.05) / 1.05
            if idx_s > 0:
                parts.append(gap)
            parts.append(arr_s)
        audio = trim(np.concatenate(parts), pad_ms=60)
        write_wav(OUT_DIR / name, audio)
        index[piece] = name
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=0), encoding="utf-8")
        dt = time.perf_counter() - t0
        left = (time.perf_counter() - started) / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] {len(audio) / RATE:4.1f}s audio in {dt:4.1f}s  (~{left / 60:.0f} min left)  {piece[:50]}", flush=True)
    print(f"done: {len(index)} recorded pieces in {OUT_DIR}")


if __name__ == "__main__":
    main()
