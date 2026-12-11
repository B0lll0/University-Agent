"""Local Damien Black Egyptian Arabic TTS server (Nile-XTTS + male Ryan EN stitching).

Launched automatically by backend/tts_engine.py inside tools/xtts-venv whenever a brand-new
Arabic sentence is not yet cached in data/voice_ar/. Every generated sentence is saved into
data/voice_ar/ + index.json so subsequent requests play in ~10 ms.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.render_arabic_voice import (  # noqa: E402
    MODEL_DIR,
    OUT_DIR,
    RATE,
    _audio_quality_ok,
    _synth_en_ryan_24k,
    chunks,
    trim,
    voice_latents,
    write_wav,
)
from backend.arabic_speech import split_bilingual_ar  # noqa: E402

SPEAKER = "Damien Black"
PORT = 8185

_LOCK = threading.Lock()
_MODEL = None
_LATENT = None
_SPEAKER_EMB = None


def _load_model() -> None:
    global _MODEL, _LATENT, _SPEAKER_EMB
    import torch
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    torch.set_num_threads(max(2, min(8, (torch.get_num_threads() or 4))))
    cfg = XttsConfig()
    cfg.load_json(str(MODEL_DIR / "config.json"))
    m = Xtts.init_from_config(cfg)
    m.load_checkpoint(
        cfg,
        checkpoint_path=str(MODEL_DIR / "model.pth"),
        vocab_path=str(MODEL_DIR / "vocab.json"),
        use_deepspeed=False,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m.to(device).eval()
    lat, emb = voice_latents(m, SPEAKER)
    _MODEL, _LATENT, _SPEAKER_EMB = m, lat, emb
    print(f"[xtts_ar_server] Ready on {device} with speaker={SPEAKER}", flush=True)


def synthesize_damien_wav(text: str) -> bytes:
    import torch

    clean = " ".join((text or "").split()).strip()
    if not clean:
        return b""

    with _LOCK:
        rendered_segs = []
        ar_rms_vals = []
        for seg_lang, seg_text in split_bilingual_ar(clean):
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
                        out = _MODEL.inference(
                            clean_chunk,
                            "ar",
                            _LATENT,
                            _SPEAKER_EMB,
                            temperature=temp,
                            repetition_penalty=5.0,
                            top_k=30,
                            top_p=0.75,
                            speed=1.0,
                        )
                    cand = trim(np.asarray(out["wav"], dtype=np.float32), pad_ms=45)
                    ok, _reason = _audio_quality_ok(cand, clean_chunk)
                    wav_arr = cand
                    if ok:
                        break
                if wav_arr is not None and wav_arr.size:
                    rms = float(np.sqrt(np.mean(wav_arr * wav_arr)))
                    if rms > 0.005:
                        ar_rms_vals.append(rms)
                    rendered_segs.append(("ar", wav_arr))

        if not rendered_segs:
            return b""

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
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:16] + ".wav"
        dst = OUT_DIR / name
        write_wav(dst, audio)

        # Persist into index.json so future requests play in ~10 ms without XTTS inference
        index_path = OUT_DIR / "index.json"
        try:
            index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
        except Exception:
            index = {}
        index[clean] = name
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=0), encoding="utf-8")
        return dst.read_bytes()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true,"speaker":"Damien Black"}')
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path != "/tts":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        text = str(body.get("text", "")).strip()
        wav_bytes = synthesize_damien_wav(text)
        if not wav_bytes:
            self.send_response(500)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(wav_bytes)))
        self.end_headers()
        self.wfile.write(wav_bytes)


def main() -> None:
    _load_model()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), _Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
