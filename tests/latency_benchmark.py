"""End-to-end response-time benchmark for the running kiosk (http://127.0.0.1:5050).

For every question it repeats what the kiosk page does after the student stops talking:
  1. STT   - the question is spoken with the Piper voice and sent to /api/stt
  2. ANSWER - the heard text goes to /api/ask_stream; we wait for the first piece the page
             can speak (a streamed sentence, or the final answer)
  3. TTS   - the first speakable piece (same split as splitForSpeech in app.js) -> /api/tts
TOTAL = STT + ANSWER + TTS = time from "question recorded" to "first audio ready".
(The page also waits 0.7 s of silence before it sends the recording; that is not included.)

Run with the app running:
    .venv\\Scripts\\python.exe -B tests\\latency_benchmark.py            # everything
    .venv\\Scripts\\python.exe -B tests\\latency_benchmark.py --typed    # skip STT (typed questions)
Writes tests/latency_report.md.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np
import requests

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend import fast_answers  # noqa: E402
from backend.tts_engine import THINKING_PHRASES, first_speech_piece  # noqa: E402

BASE = "http://127.0.0.1:5050"
LIMIT_S = 2.0
THINKING_AFTER_S = 0.7  # app.js says "One moment." if nothing is ready by then

# (category, question). English prepared-answer examples are added from fast_answers.
EXTRA = [
    ("room", "Where is room C111?"), ("room", "Room C - 120."), ("room", "Where is room B201?"), ("room", "E225"),
    ("room", "فين قاعة سي مية وحداشر؟"), ("room", "فين قاعة B205؟"), ("room", "قاعة دي ميه واربعه"),
    ("wing", "Where is wing D?"), ("wing", "فين جناح A؟"),
    ("ssb", "Where is Student Affairs?"), ("ssb", "فين شؤون الطلاب؟"), ("ssb", "Where is the SSB?"),
    ("location", "Where is MSA on Google Maps?"), ("location", "Where is the library?"), ("location", "Where is the bus room?"),
    ("faculties", "What are the faculties MSA University has?"), ("faculties", "ايه هي كليات الجامعة؟"),
    ("tuition", "What are the tuition fees for each faculty?"), ("tuition", "How much is engineering per year?"),
    ("tuition", "مصاريف كلية الهندسة كام؟"), ("tuition", "How much are dentistry fees?"),
    ("faculty_faq", "What does the Faculty of Computer Science teach?"), ("faculty_faq", "Tell me about the Faculty of Pharmacy."),
    ("prepared_ar", "لو اتأخرت على الامتحان أقدر أدخل؟"), ("prepared_ar", "نسبة الحضور كام؟"), ("prepared_ar", "ايه الاوراق المطلوبة للتقديم؟"),
    ("prepared_ar", "فين مكتب القبول؟"), ("prepared_ar", "اشتراك الاتوبيس بكام؟"), ("prepared_ar", "ايه هو الانذار الاكاديمي؟"),
    ("prepared_ar", "الحد الادنى لكلية الصيدلة كام؟"), ("prepared_ar", "ايه المطاعم اللي في الفود كورت؟"),
    ("prepared_ar", "رقم الجامعة ايه؟"), ("prepared_ar", "فيه منح في الجامعة؟"),
    ("llm", "What is the architectural design and campus layout of MSA University?"),
    ("llm", "Does MSA have a gym?"), ("llm", "What clubs and student activities are there?"),
    ("llm", "What is the Opera House used for?"), ("llm", "Can I study abroad for a semester?"),
    ("llm", "ايه الانشطة الطلابية في الجامعة؟"), ("llm", "هل في سكن للطلاب؟"),
    ("unknown", "What is the WiFi password?"), ("unknown", "Who won the football match yesterday?"),
]


def questions() -> list[tuple[str, str]]:
    qs = [("prepared_en", ex) for e in fast_answers.ENTRIES for ex in e["examples"][:2]]
    return qs + EXTRA


def is_ar(text: str) -> bool:
    return bool(re.search(r"[؀-ۿ]", text))


def first_piece(text: str, arabic: bool) -> str:
    return first_speech_piece(text, arabic)


_voices: dict = {}


def speak_wav16k(text: str) -> bytes:
    from piper import PiperVoice, SynthesisConfig

    lang = "ar" if is_ar(text) else "en"
    if lang not in _voices:
        from backend.tts_engine import _piper_voice
        _voices[lang] = PiperVoice.load(str(_piper_voice(lang)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        _voices[lang].synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=1.0))
    buf.seek(0)
    with wave.open(buf, "rb") as wf:
        rate = wf.getframerate()
        x = np.frombuffer(wf.readframes(wf.getnframes()), "<i2").astype(float)
    t = np.arange(0, len(x) * 16000 / rate) * rate / 16000
    y = np.interp(t, np.arange(len(x)), x).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000); wf.writeframes(y.tobytes())
    return out.getvalue()


def run_one(cat: str, q: str, typed: bool) -> dict:
    arabic = is_ar(q)
    row = {"cat": cat, "q": q, "lang": "ar" if arabic else "en"}
    heard = q
    row["stt"] = 0.0
    if not typed:
        audio = speak_wav16k(q)
        t0 = time.perf_counter()
        r = requests.post(f"{BASE}/api/stt?lang={row['lang']}", files={"audio": ("q.wav", audio, "audio/wav")}, timeout=60).json()
        row["stt"] = time.perf_counter() - t0
        heard = r.get("text") or q
    row["heard"] = heard

    t0 = time.perf_counter()
    first_text, final = None, None
    with requests.post(f"{BASE}/api/ask_stream", json={"question": heard}, stream=True, timeout=120) as resp:
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("type") == "sentence" and first_text is None:
                first_text, row["answer"] = ev["text"], time.perf_counter() - t0
            if ev.get("type") == "final":
                final = ev
                if first_text is None:
                    first_text, row["answer"] = ev.get("answer", ""), time.perf_counter() - t0
    row["answer_full"] = time.perf_counter() - t0
    row["mode"] = (final or {}).get("mode", "?")
    row["reply"] = (final or {}).get("answer", "")[:110].replace("\n", " ")

    piece = first_piece(first_text or "", is_ar(first_text or ""))
    t0 = time.perf_counter()
    if piece:
        requests.post(f"{BASE}/api/tts", json={"text": piece, "lang": "ar" if is_ar(piece) else "en", "rate": 1.0}, timeout=60)
    row["tts"] = time.perf_counter() - t0
    row["total"] = row["stt"] + row["answer"] + row["tts"]  # real answer starts playing
    row["first_voice"] = row["total"]
    if row["answer"] > THINKING_AFTER_S:  # the page plays "One moment." first
        t0 = time.perf_counter()
        requests.post(f"{BASE}/api/tts", json={"text": THINKING_PHRASES[row["lang"]], "lang": row["lang"], "rate": 1.0}, timeout=60)
        row["first_voice"] = min(row["total"], row["stt"] + THINKING_AFTER_S + (time.perf_counter() - t0))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--typed", action="store_true", help="skip speech recognition")
    ap.add_argument("--only", help="only categories (comma separated)")
    args = ap.parse_args()

    qs = questions()
    if args.only:
        keep = set(args.only.split(","))
        qs = [x for x in qs if x[0] in keep]
    requests.post(f"{BASE}/api/ask", json={"question": "hello"}, timeout=120)  # warm-up

    rows = []
    for i, (cat, q) in enumerate(qs, 1):
        r = run_one(cat, q, args.typed)
        rows.append(r)
        flag = "SLOW" if r["first_voice"] > LIMIT_S else ("ok* " if r["total"] > LIMIT_S else "ok  ")
        print(f"[{i:2}/{len(qs)}] {flag} voice {r['first_voice']:.2f}s  answer-audio {r['total']:.2f}s = stt {r['stt']:.2f} + answer {r['answer']:.2f} + tts {r['tts']:.2f}"
              f"  [{r['mode']}]  {q}", flush=True)

    slow = [r for r in rows if r["first_voice"] > LIMIT_S]
    late = [r for r in rows if r["total"] > LIMIT_S]
    med = lambda k: statistics.median(r[k] for r in rows)  # noqa: E731
    lines = [
        "# Jarvis response-time benchmark",
        "",
        f"{len(rows)} questions ({'typed' if args.typed else 'spoken with Piper, recognised by Whisper'}). Times run from the end of "
        f"the recording (the page's 0.7 s silence wait is not included).",
        "",
        f"- **First voice under {LIMIT_S:.0f} s: {len(rows) - len(slow)} / {len(rows)}** (the answer itself, or \"One moment.\" "
        f"when the answer needs the LLM and is not ready after {THINKING_AFTER_S} s)",
        f"- Real answer audio under {LIMIT_S:.0f} s: {len(rows) - len(late)} / {len(rows)}",
        f"- Median first voice {med('first_voice'):.2f} s, median answer audio {med('total'):.2f} s, worst answer audio {max(r['total'] for r in rows):.2f} s",
        f"- Median parts: speech-to-text {med('stt'):.2f} s · RAG/answer {med('answer'):.2f} s · first text-to-speech piece {med('tts'):.2f} s",
        "",
        "| # | category | lang | first voice s | answer audio s | STT | answer | TTS | mode | question | heard |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        mark = " ⚠" if r["first_voice"] > LIMIT_S else ""
        lines.append(f"| {i} | {r['cat']} | {r['lang']} | **{r['first_voice']:.2f}**{mark} | {r['total']:.2f} | {r['stt']:.2f} | {r['answer']:.2f} | "
                     f"{r['tts']:.2f} | {r['mode']} | {r['q']} | {r['heard']} |")
    out = ROOT / "tests" / "latency_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nfirst voice under {LIMIT_S} s: {len(rows) - len(slow)}/{len(rows)} · "
          f"answer audio under {LIMIT_S} s: {len(rows) - len(late)}/{len(rows)}. Report: {out}")


if __name__ == "__main__":
    main()
