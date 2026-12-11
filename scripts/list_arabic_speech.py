"""List every Arabic piece of speech the kiosk says for its fixed answers.

Step 1 of the recorded Egyptian voice (step 2 is scripts/render_arabic_voice.py):
    .venv\\Scripts\\python.exe -B scripts\\list_arabic_speech.py
writes data/voice_ar/pieces.json with the exact pieces the page asks /api/tts for
(splitForSpeech in app.js = speech_pieces in backend/tts_engine.py).

Fixed answers = prepared answers (every variant), place / wing / faculty / tuition answers
and the "not in my records" reply. LLM answers change every time and stay on Piper.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import app  # noqa: E402  (loads the store and the RAG engine, does not start the server)
from backend import dataset_builder, fast_answers  # noqa: E402
from backend.tts_engine import VOICE_AR_DIR, speech_pieces  # noqa: E402

FACULTIES = ["الهندسة", "الصيدلة", "طب الأسنان", "علوم الحاسب", "إدارة الأعمال", "الإعلام", "اللغات",
             "الفنون والتصميم", "التكنولوجيا الحيوية", "العلاج الطبيعي", "الطب", "الاقتصاد والعلوم السياسية"]
PLACES = ["الفود كورت", "المكتبة", "شؤون الطلاب", "مكتب القبول", "المسجد", "العيادة", "أوضة الأتوبيسات",
          "مبنى خدمات الطلاب", "الخزنة", "الكافيتريا"]
QUESTIONS = (
    ["ايه هي كليات الجامعة؟", "مصاريف الكليات كام؟", "ايه المطاعم اللي في الفود كورت؟", "الجامعة فين على الخريطة؟"]
    + [f"فين {p}؟" for p in PLACES]
    + [f"فين جناح {w}؟" for w in "ABCDE"]
    + [f"مصاريف كلية {f} كام؟" for f in FACULTIES]
    + [f"كلية {f} بتدرس ايه؟" for f in FACULTIES]
    + [q for q in (x for e in fast_answers.ENTRIES for x in e["examples"]) if any("؀" <= c <= "ۿ" for c in q)]
)


def main() -> None:
    answers: dict = {}
    for entry in fast_answers.ENTRIES:  # every prepared answer and variant, in Arabic
        if entry.get("builder"):
            for ex in entry["examples"]:
                answers.setdefault(fast_answers._BUILDERS[entry["builder"]](fast_answers.norm(ex), True), f"prepared:{entry['id']}")
        else:
            answers.setdefault(entry["ar"], f"prepared:{entry['id']}")
    answers.setdefault(dataset_builder._build_not_in_records_response("", True, {}, 0.0)["answer"], "not_in_records")

    store = app.load_store()
    for q in QUESTIONS:
        res = dataset_builder.query_local_rag(
            question=q, chunks=store.get("chunks", []), qa_pairs=store.get("qa_pairs", []),
            top_k=3, use_ollama=False, rag_engine=app.RAG_ENGINE,
        )
        text = str(res.get("answer", ""))
        if str(res.get("mode", "")).startswith("msa_") and any("؀" <= c <= "ۿ" for c in text):
            answers.setdefault(text, f"{res['mode']}: {q}")

    pieces: list = []
    seen = set()
    for text in answers:
        for p in speech_pieces(text, True):
            if p not in seen:
                seen.add(p)
                pieces.append(p)
    VOICE_AR_DIR.mkdir(parents=True, exist_ok=True)
    out = VOICE_AR_DIR / "pieces.json"
    out.write_text(json.dumps(pieces, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(answers)} fixed Arabic answers -> {len(pieces)} pieces, {sum(len(p) for p in pieces)} characters -> {out}")
    for text, src in answers.items():
        print(f"  [{src}] {text[:70]!r}")


if __name__ == "__main__":
    main()
