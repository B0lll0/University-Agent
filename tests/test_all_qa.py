"""Comprehensive End-to-End Test Suite for Jarvis (Offline MSA University Campus Assistant).

Tests all possible question categories in both English and Arabic:
  1. Room & Building Locator (letter-only, floor, gate directions)
  2. Campus Facilities & Wayfinding (Library, Bus Room, SSB, Gym, Opera, Mosque)
  3. Food Court Restaurants (EN pure-English check + AR list)
  4. 3-Step Faculties -> Majors -> Study Plans -> Faculty-Aware Q1-Q5
  5. Tuition Fees 2026/2027 (All Faculties, Categories A-D, International USD, UK Validation)
  6. Scholarships & Financial Discounts
  7. Admissions, Bylaws, Attendance, ELPT, Documents, Min Scores, Transfer, Bus Fees (RAG + Qwen 2.5)
  8. Course Lectures RAG (AI & Microprocessors)
  9. Anti-Hallucination / Out-of-Scope Safety Refusal (EN + AR)
 10. Piper Neural TTS Verification (EN + AR WAV + latency average)

Usage:
    python tests/test_all_qa.py
"""

from __future__ import annotations

import io
import json
import re
import statistics
import sys
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

BASE_URL = "http://127.0.0.1:5050"
OLLAMA_MODEL = "qwen2.5:1.5b-instruct-q4_K_M"
TESTS_DIR = Path(__file__).resolve().parent

TTS_BENCH_SAMPLES = [
    ("en", "EN Short (Room C111)", "Room C111 is located in Building C, First floor, Room 11. Which gate did you enter from?"),
    ("en", "EN Medium (Attendance)", "At MSA University, students must maintain a minimum of 75 percent attendance across all lectures, tutorials, and laboratories for each module."),
    ("en", "EN Medium (ELPT)", "To be exempt from the English Language Placement Test, you must have valid IELTS, TOEFL, IGCSE English grade B or higher, IB, or qualifying SAT scores."),
    ("en", "EN List (Food Court)", "MSA University Food Court restaurants and cafes:\n• Qadra\n• Krispy Kreme\n• Cinnabon\n• Cilantro\n• TBS (The Bakery Shop)\n• Batates & Zalabya\n• Abu Auf\n• Costa Coffee\n• Papa John's"),
    ("en", "EN Long (Faculties)", "MSA University offers 11 faculties including Engineering, Computer Science, Dentistry, Pharmacy, Biotechnology, Physical Therapy, Management Sciences, Mass Communication, Arts and Design, Languages, and Nursing."),
    ("ar", "AR Short (Room B205)", "قاعة B205 موجودة في مبنى B، الدور الثاني، غرفة 05. من أي بوابة دخلت؟"),
    ("ar", "AR Short (Student Affairs)", "لا تتوفر هذه المعلومة في سجلات الكلية لدي. يرجى مراجعة شؤون الطلاب. هل تريد أن أرشدك إلى موقع شؤون الطلاب؟"),
    ("ar", "AR Medium (Attendance)", "يشترط في جامعة MSA حضور 75 في المئة على الأقل في المحاضرات والسكاشن والمعامل لكل مادة، وتجاوز نسبة الغياب 25 في المئة يؤدي إلى الحرمان من الامتحان النهائي."),
    ("ar", "AR List (Food Court)", "المطاعم والكافيهات الموجودة في فود كورت جامعة MSA:\n• قدرة (Qadra)\n• كريسبي كريم (Krispy Kreme)\n• سينابون (Cinnabon)\n• سيلانترو (Cilantro)\n• تي بي إس (TBS - The Bakery Shop)\n• بطاطس وزلابيا (Batates & Zalabya)\n• أبو عوف (Abu Auf)\n• كوستا كوفي (Costa Coffee)\n• بابا جونز (Papa John's)"),
    ("ar", "AR Medium (Bus)", "مكتب اشتراكات أتوبيسات جامعة MSA الرسمي هو غرفة K108 في مبنى K بالدور الأول، ويغطي خطوط النقل في 6 أكتوبر والشيخ زايد والجيزة والقاهرة الكبرى."),
]


@dataclass
class QATestCase:
    category: str
    lang: str
    question: str
    check: Callable[[dict], Tuple[bool, str]]
    pending_target: str = ""
    entry_gate: str = ""
    test_tts: bool = False


def _has_ar(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def _is_predominantly_ar(text: str) -> bool:
    ar = len(re.findall(r"[\u0600-\u06FF]", text or ""))
    en = len(re.findall(r"[A-Za-z]", text or ""))
    return ar >= 3 and ar > en


def _contains_any(text: str, keywords: List[str]) -> bool:
    low = (text or "").lower()
    return any(k.lower() in low for k in keywords)


def _contains_all(text: str, keywords: List[str]) -> bool:
    low = (text or "").lower()
    return all(k.lower() in low for k in keywords)


def make_checker(
    must_contain_any: Optional[List[str]] = None,
    must_contain_all: Optional[List[str]] = None,
    must_not_contain: Optional[List[str]] = None,
    expect_lang: str = "",
    expect_mode_prefix: str = "",
    expect_gate_options: bool = False,
) -> Callable[[dict], Tuple[bool, str]]:
    def _check(res: dict) -> Tuple[bool, str]:
        ans = res.get("answer") or ""
        mode = res.get("mode") or ""
        issues: List[str] = []

        if not ans.strip():
            return False, "empty answer"

        if expect_mode_prefix and not mode.startswith(expect_mode_prefix):
            issues.append(f"mode={mode} (expected prefix '{expect_mode_prefix}')")

        if expect_lang == "en" and _is_predominantly_ar(ans):
            issues.append("expected English answer, got Arabic")
        elif expect_lang == "ar" and not _has_ar(ans):
            issues.append("expected Arabic answer, got non-Arabic")

        if must_contain_all:
            missing = [k for k in must_contain_all if k.lower() not in ans.lower()]
            if missing:
                issues.append(f"missing required: {missing}")

        if must_contain_any and not _contains_any(ans, must_contain_any):
            issues.append(f"missing any of: {must_contain_any}")

        if must_not_contain:
            found_bad = [k for k in must_not_contain if k.lower() in ans.lower()]
            if found_bad:
                issues.append(f"forbidden text present: {found_bad}")

        if expect_gate_options and not (res.get("gate_options") or []):
            issues.append("missing gate_options")

        return (len(issues) == 0), "; ".join(issues) or "ok"

    return _check


TEST_CASES: List[QATestCase] = [
    # 1. Room & Building Locator (Letter-only, no "(Building 3)")
    QATestCase(
        "1. Room Locator", "en", "Where is room C111?",
        make_checker(must_contain_all=["Building C", "First floor", "Room 11"], must_not_contain=["Building 3", "(Building"], expect_lang="en", expect_gate_options=True),
        test_tts=True,
    ),
    QATestCase(
        "1. Room Locator", "en", "Where is room K108?",
        make_checker(must_contain_all=["Building K", "First floor"], must_not_contain=["(Building"], expect_lang="en"),
    ),
    QATestCase(
        "1. Room Locator", "en", "Where is room M108?",
        make_checker(must_contain_all=["Building M", "First floor"], must_not_contain=["(Building"], expect_lang="en"),
    ),
    QATestCase(
        "1. Room Locator", "en", "Where is room G204?",
        make_checker(must_contain_all=["Building G", "Second floor"], must_not_contain=["(Building"], expect_lang="en"),
    ),
    QATestCase(
        "1. Room Locator", "ar", "فين قاعة B205؟",
        make_checker(must_contain_all=["مبنى B", "الدور الثاني"], expect_lang="ar", expect_gate_options=True),
        test_tts=True,
    ),
    QATestCase(
        "1. Room Locator", "ar", "فين قاعة C111 من بوابة 2؟",
        make_checker(must_contain_all=["مبنى C", "بوابة 2"], expect_lang="ar"),
    ),
    QATestCase(
        "1. Room Locator", "en", "Gate 3",
        make_checker(must_contain_all=["Gate 3", "Building C"], expect_lang="en"),
        pending_target="C111",
    ),

    # 2. Campus Facilities & Wayfinding
    QATestCase(
        "2. Facilities", "en", "Where is the library?",
        make_checker(must_contain_any=["Building 7", "Library"], expect_lang="en"),
    ),
    QATestCase(
        "2. Facilities", "en", "Where is the bus room?",
        make_checker(must_contain_all=["K108", "Building K"], expect_lang="en"),
    ),
    QATestCase(
        "2. Facilities", "en", "Where is Student Affairs?",
        make_checker(must_contain_any=["Building B", "SSB"], expect_lang="en"),
    ),
    QATestCase(
        "2. Facilities", "en", "Where is the gym?",
        make_checker(must_contain_any=["Building 7", "Gymnasium"], expect_lang="en"),
    ),
    QATestCase(
        "2. Facilities", "en", "Where is the opera house?",
        make_checker(must_contain_all=["Building G"], expect_lang="en"),
    ),
    QATestCase(
        "2. Facilities", "en", "Where is the mosque?",
        make_checker(must_contain_any=["El Degwi", "Mosque"], expect_lang="en"),
    ),
    QATestCase(
        "2. Facilities", "ar", "فين شؤون الطلاب؟",
        make_checker(must_contain_any=["مبنى B", "SSB"], expect_lang="ar"),
    ),
    QATestCase(
        "2. Facilities", "ar", "فين المكتبة؟",
        make_checker(must_contain_any=["مبنى 7", "المكتبة"], expect_lang="ar"),
    ),
    QATestCase(
        "2. Facilities", "ar", "فين غرفة الأتوبيس؟",
        make_checker(must_contain_all=["K108"], expect_lang="ar"),
    ),

    # 3. Food Court
    QATestCase(
        "3. Food Court", "en", "What restaurants are in the food court?",
        make_checker(
            must_contain_all=["Qadra", "Krispy Kreme", "Cinnabon", "Cilantro", "Costa Coffee", "Papa John"],
            must_not_contain=["قدرة"],
            expect_lang="en",
        ),
        test_tts=True,
    ),
    QATestCase(
        "3. Food Court", "ar", "ما هي المطاعم الموجودة في الفود كورت؟",
        make_checker(must_contain_all=["قدرة", "كريسبي كريم", "كوستا كوفي"], expect_lang="ar"),
        test_tts=True,
    ),

    # 4. 3-Step Faculties -> Majors -> Study Plan -> Q1-Q5
    QATestCase(
        "4. Faculties Flow", "en", "What are the faculties MSA University has?",
        make_checker(must_contain_all=["Engineering", "Computer Science", "Dentistry", "Pharmacy"], expect_lang="en"),
    ),
    QATestCase(
        "4. Faculties Flow", "ar", "ما هي كليات جامعة MSA؟",
        make_checker(must_contain_any=["الهندسة", "علوم الحاسب", "طب الأسنان"], expect_lang="ar"),
    ),
    QATestCase(
        "4. Faculties Flow", "en", "Faculty of Engineering",
        make_checker(must_contain_any=["Mechatronics", "Electrical", "Architecture", "Industrial"], expect_lang="en"),
    ),
    QATestCase(
        "4. Faculties Flow", "en", "Faculty of Computer Science",
        make_checker(must_contain_any=["Computer Science", "Software", "AI", "Data"], expect_lang="en"),
    ),
    QATestCase(
        "4. Faculties Flow", "ar", "كلية الهندسة",
        make_checker(must_contain_any=["هندسة", "ميكاترونيكس", "معمارية", "اتصالات"], expect_lang="ar"),
    ),
    QATestCase(
        "4. Faculties Flow", "en", "Tell me about Mechatronics Engineering study plan",
        make_checker(must_contain_any=["Mechatronics", "Year", "Semester", "credit", "Engineering"], expect_lang="en"),
    ),

    # 5. Tuition Fees & Categories A-D
    QATestCase(
        "5. Tuition Fees", "en", "What are the tuition fees for each faculty?",
        make_checker(must_contain_any=["EGP", "Category", "Dentistry", "Engineering"], expect_lang="en"),
    ),
    QATestCase(
        "5. Tuition Fees", "en", "How much is Dentistry tuition in Category A?",
        make_checker(must_contain_any=["Dentistry", "Category A", "EGP", "270", "285", "300"], expect_lang="en"),
    ),
    QATestCase(
        "5. Tuition Fees", "en", "How much are Engineering tuition fees?",
        make_checker(must_contain_any=["Engineering", "EGP", "Category"], expect_lang="en"),
    ),
    QATestCase(
        "5. Tuition Fees", "en", "How much are Computer Science tuition fees?",
        make_checker(must_contain_any=["Computer Science", "EGP", "Category"], expect_lang="en"),
    ),
    QATestCase(
        "5. Tuition Fees", "en", "What are the international tuition fees in USD?",
        make_checker(must_contain_any=["USD", "$", "international", "Category"], expect_lang="en"),
    ),
    QATestCase(
        "5. Tuition Fees", "en", "What are the British validation fees?",
        make_checker(must_contain_any=["440", "335", "£", "GBP", "Greenwich", "Bedfordshire", "validation"], expect_lang="en"),
    ),
    QATestCase(
        "5. Tuition Fees", "ar", "ما هي المصروفات الدراسية لكليات MSA؟",
        make_checker(must_contain_any=["جنيه", "فئة", "المصروفات", "مصاريف", "EGP"], expect_lang="ar"),
    ),
    QATestCase(
        "5. Tuition Fees", "ar", "ما هي مصاريف كلية طب الأسنان؟",
        make_checker(must_contain_any=["طب الأسنان", "جنيه", "EGP", "فئة"], expect_lang="ar"),
    ),

    # 6. Scholarships
    QATestCase(
        "6. Scholarships", "en", "What scholarships does MSA University offer?",
        make_checker(must_contain_any=["scholarship", "discount", "%", "merit", "sibling"], expect_lang="en"),
    ),
    QATestCase(
        "6. Scholarships", "ar", "ما هي المنح الدراسية المتاحة في جامعة MSA؟",
        make_checker(must_contain_any=["منح", "خصم", "%", "تفوق"], expect_lang="ar"),
    ),

    # 7. Admissions, Bylaws & Policies (RAG + Qwen 2.5 1.5B)
    QATestCase(
        "7. Policies RAG", "en", "What is the attendance policy at MSA University?",
        make_checker(must_contain_any=["75%", "75 percent", "25%", "deprivation"], expect_lang="en"),
        test_tts=True,
    ),
    QATestCase(
        "7. Policies RAG", "en", "How can I be exempt from the English Language Placement Test ELPT?",
        make_checker(must_contain_any=["IELTS", "TOEFL", "IGCSE", "exempt", "ELPT"], expect_lang="en"),
    ),
    QATestCase(
        "7. Policies RAG", "en", "What documents are required for admission at MSA University?",
        make_checker(must_contain_any=["birth certificate", "high school", "ID", "photo", "certificate", "documents"], expect_lang="en"),
    ),
    QATestCase(
        "7. Policies RAG", "en", "What are the minimum admission scores for MSA faculties?",
        make_checker(must_contain_any=["%", "score", "Thanaweya", "Dentistry", "Engineering", "minimum"], expect_lang="en"),
    ),
    QATestCase(
        "7. Policies RAG", "en", "What are the transfer student requirements at MSA University?",
        make_checker(must_contain_any=["transfer", "transcript", "credit", "GPA", "withdrawal", "course"], expect_lang="en"),
    ),
    QATestCase(
        "7. Policies RAG", "en", "How much are the MSA bus fees?",
        make_checker(must_contain_any=["bus", "EGP", "K108", "route", "fee", "subscription"], expect_lang="en"),
    ),
    QATestCase(
        "7. Policies RAG", "ar", "ما هي قواعد الحضور والغياب في جامعة MSA؟",
        make_checker(must_contain_any=["75", "25", "حضور", "غياب", "حرمان"], expect_lang="ar"),
        test_tts=True,
    ),
    QATestCase(
        "7. Policies RAG", "ar", "ما هي الأوراق المطلوبة للتقديم في جامعة MSA؟",
        make_checker(must_contain_any=["شهادة", "ميلاد", "صور", "بطاقة", "أوراق", "مستندات", "ثانوية"], expect_lang="ar"),
    ),
    QATestCase(
        "7. Policies RAG", "ar", "ما هي شروط التحويل من جامعة أخرى إلى MSA؟",
        make_checker(must_contain_any=["تحويل", "بيان", "مقررات", "سحب", "جامعة", "معتمدة"], must_not_contain=["علوم الأغذية"], expect_lang="ar"),
    ),
    QATestCase(
        "7. Policies RAG", "ar", "كيف يتم الإعفاء من امتحان الإنجليزي ELPT؟",
        make_checker(must_contain_any=["IELTS", "TOEFL", "IGCSE", "إعفاء", "إنجليزي", "ELPT", "مستوى"], expect_lang="ar"),
    ),

    # 8. Course Lectures RAG (AI & Microprocessors)
    QATestCase(
        "8. Course RAG", "en", "What is breadth first search in artificial intelligence?",
        make_checker(must_contain_any=["queue", "FIFO", "level", "shallow", "breadth", "search", "node"], expect_lang="en"),
    ),
    QATestCase(
        "8. Course RAG", "en", "What does the 8086 microprocessor Bus Interface Unit do?",
        make_checker(must_contain_any=["BIU", "memory", "fetch", "address", "segment", "8086", "bus"], expect_lang="en"),
    ),

    # 9. Anti-Hallucination / Out-of-Scope Safety Gate
    QATestCase(
        "9. Safety Gate", "en", "Who won the 2022 FIFA World Cup in Qatar?",
        make_checker(must_contain_any=["Student Affairs", "do not have", "not available"], expect_lang="en", expect_mode_prefix="rag_not_in_records"),
    ),
    QATestCase(
        "9. Safety Gate", "en", "What is the recipe for chocolate cake?",
        make_checker(must_contain_any=["Student Affairs", "do not have", "not available"], expect_lang="en", expect_mode_prefix="rag_not_in_records"),
    ),
    QATestCase(
        "9. Safety Gate", "ar", "من فاز بكأس العالم في قطر؟",
        make_checker(must_contain_all=["شؤون الطلاب"], expect_lang="ar", expect_mode_prefix="rag_not_in_records"),
    ),
    QATestCase(
        "9. Safety Gate", "ar", "ما هي عاصمة البرازيل؟",
        make_checker(must_contain_all=["شؤون الطلاب"], expect_lang="ar", expect_mode_prefix="rag_not_in_records"),
    ),
]


def ask_stream(session: requests.Session, tc: QATestCase) -> Tuple[dict, float, float]:
    t0 = time.perf_counter()
    ttft_ms = None
    done_evt = None
    payload = {
        "question": tc.question,
        "use_ollama": True,
        "ollama_model": OLLAMA_MODEL,
        "pending_target": tc.pending_target,
        "entry_gate": tc.entry_gate,
    }
    with session.post(f"{BASE_URL}/api/ask-stream", json=payload, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            evt = json.loads(line)
            if evt.get("type") == "token" and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            elif evt.get("type") == "done":
                done_evt = evt
    total_ms = (time.perf_counter() - t0) * 1000.0
    if done_evt is None:
        done_evt = {"answer": "", "mode": "error"}
    return done_evt, (ttft_ms if ttft_ms is not None else total_ms), total_ms


def run_tts_benchmark(session: requests.Session) -> Dict[str, Any]:
    """Benchmark Piper Neural TTS latency across 10 EN + 10 AR warm calls."""
    for wlang, wtxt in [("en", "Hello from Jarvis."), ("ar", "مرحباً بك في جامعة MSA.")]:
        session.post(f"{BASE_URL}/api/tts", json={"text": wtxt, "lang": wlang, "rate": 1.0}, timeout=25)

    rows: List[Dict[str, Any]] = []
    by_lang: Dict[str, List[Tuple[float, float]]] = {"en": [], "ar": []}
    for lang, label, text in TTS_BENCH_SAMPLES:
        delays: List[float] = []
        audio_dur = 0.0
        for _ in range(2):
            t0 = time.perf_counter()
            resp = session.post(f"{BASE_URL}/api/tts", json={"text": text, "lang": lang, "rate": 1.0}, timeout=30)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code == 200 and resp.content[:4] == b"RIFF":
                with wave.open(io.BytesIO(resp.content), "rb") as wf:
                    audio_dur = wf.getnframes() / float(wf.getframerate())
                delays.append(dt_ms)
                by_lang[lang].append((dt_ms, audio_dur))
        avg_ms = statistics.mean(delays) if delays else 0.0
        rtf = (avg_ms / 1000.0) / max(audio_dur, 0.001)
        rows.append(
            {
                "label": label,
                "lang": lang,
                "chars": len(text),
                "avg_delay_ms": round(avg_ms, 1),
                "audio_duration_s": round(audio_dur, 2),
                "rtf": round(rtf, 3),
            }
        )

    def _agg(pairs: List[Tuple[float, float]]) -> Dict[str, float]:
        ds = [p[0] for p in pairs]
        durs = [p[1] for p in pairs]
        rtfs = [(p[0] / 1000.0) / max(p[1], 0.001) for p in pairs]
        return {
            "runs": len(ds),
            "avg_ms": round(statistics.mean(ds), 1) if ds else 0.0,
            "median_ms": round(statistics.median(ds), 1) if ds else 0.0,
            "min_ms": round(min(ds), 1) if ds else 0.0,
            "max_ms": round(max(ds), 1) if ds else 0.0,
            "avg_audio_s": round(statistics.mean(durs), 2) if durs else 0.0,
            "avg_rtf": round(statistics.mean(rtfs), 3) if rtfs else 0.0,
        }

    return {
        "rows": rows,
        "english": _agg(by_lang["en"]),
        "arabic": _agg(by_lang["ar"]),
        "combined": _agg(by_lang["en"] + by_lang["ar"]),
    }


def _md_cell(text: str, max_len: int = 110) -> str:
    clean = re.sub(r"\s+", " ", (text or "")).strip().replace("|", "\\|")
    return (clean[: max_len - 1] + "…") if len(clean) > max_len else clean


def save_reports(
    health: Dict[str, Any],
    qa_rows: List[Dict[str, Any]],
    summary: Dict[str, Any],
    tts_bench: Dict[str, Any],
) -> Tuple[Path, Path]:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    json_path = TESTS_DIR / "qa_benchmark_results.json"
    md_path = TESTS_DIR / "QA_BENCHMARK_RESULTS.md"

    payload = {
        "generated_at": now_iso,
        "model": OLLAMA_MODEL,
        "health": health,
        "summary": summary,
        "tts_benchmark": tts_bench,
        "qa_results": qa_rows,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    en_tts = tts_bench["english"]
    ar_tts = tts_bench["arabic"]
    cb_tts = tts_bench["combined"]

    lines: List[str] = [
        "# Jarvis Offline Edge AI Campus Assistant — Full Q&A & TTS Benchmark Results",
        "",
        f"- **Generated:** `{now_iso}`",
        f"- **Local LLM:** `{OLLAMA_MODEL}` (Ollama Q4_K_M on GPU)",
        f"- **Vector Store:** Persistent ChromaDB (`{health.get('rag', {}).get('indexed_vectors', 0)}` vectors via `{health.get('rag', {}).get('embedding_model', 'nomic-embed-text')}`)",
        f"- **Offline Neural TTS:** Piper ONNX (`{health.get('tts', {}).get('english_voice')}` + `{health.get('tts', {}).get('arabic_voice')}`)",
        "",
        "## 1. Overall Summary",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| **Total Q&A Tests Passed** | **{summary['passed']} / {summary['total']} ({summary['pass_rate_pct']}%)** |",
        f"| **Structured & Safety Gate TTFT** ({summary['structured_count']} tests) | **avg {summary['structured_avg_ms']} ms** (median {summary['structured_median_ms']} ms, max {summary['structured_max_ms']} ms) |",
        f"| **Qwen 2.5 1.5B RAG TTFT** ({summary['llm_count']} tests) | **avg {summary['llm_avg_ms']} ms ({summary['llm_avg_ms']/1000:.2f} s)** (median {summary['llm_median_ms']} ms, max {summary['llm_max_ms']} ms) |",
        f"| **English Piper TTS Delay** ({en_tts['runs']} warm calls) | **avg {en_tts['avg_ms']} ms ({en_tts['avg_ms']/1000:.2f} s)**, RTF {en_tts['avg_rtf']} |",
        f"| **Arabic Piper TTS Delay** ({ar_tts['runs']} warm calls) | **avg {ar_tts['avg_ms']} ms ({ar_tts['avg_ms']/1000:.2f} s)**, RTF {ar_tts['avg_rtf']} |",
        f"| **Combined TTS Delay** ({cb_tts['runs']} warm calls) | **avg {cb_tts['avg_ms']} ms ({cb_tts['avg_ms']/1000:.2f} s)**, min {cb_tts['min_ms']} ms, max {cb_tts['max_ms']} ms |",
        "",
        "## 2. Full 50-Case Bilingual Q&A Results Table",
        "",
        "| # | Status | Category | Lang | TTFT (ms) | Total (ms) | Mode | Question | Answer Preview |",
        "|---:|---|---|---|---:|---:|---|---|---|",
    ]
    for r in qa_rows:
        lines.append(
            f"| {r['id']} | **{r['status']}** | {r['category']} | {r['lang'].upper()} | {r['ttft_ms']:.0f} | {r['total_ms']:.0f} | `{r['mode']}` | {_md_cell(r['question'], 65)} | {_md_cell(r['answer'], 110)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Text-to-Speech (Piper Neural TTS) Latency Benchmark (20 Warm Calls)",
            "",
            "| Voice (100% Offline) | Avg Delay | Median | Min | Max | Avg Audio Length | Real-Time Factor (RTF) |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| **English** (`en_US-lessac-medium`) | **{en_tts['avg_ms']/1000:.2f} s** ({en_tts['avg_ms']:.0f} ms) | {en_tts['median_ms']:.0f} ms | {en_tts['min_ms']:.0f} ms | {en_tts['max_ms']:.0f} ms | {en_tts['avg_audio_s']:.2f} s | {en_tts['avg_rtf']:.3f} |",
            f"| **Arabic** (`ar_JO-kareem-medium`) | **{ar_tts['avg_ms']/1000:.2f} s** ({ar_tts['avg_ms']:.0f} ms) | {ar_tts['median_ms']:.0f} ms | {ar_tts['min_ms']:.0f} ms | {ar_tts['max_ms']:.0f} ms | {ar_tts['avg_audio_s']:.2f} s | {ar_tts['avg_rtf']:.3f} |",
            f"| **Overall Combined** | **{cb_tts['avg_ms']/1000:.2f} s** ({cb_tts['avg_ms']:.0f} ms) | {cb_tts['median_ms']:.0f} ms | {cb_tts['min_ms']:.0f} ms | {cb_tts['max_ms']:.0f} ms | {cb_tts['avg_audio_s']:.2f} s | {cb_tts['avg_rtf']:.3f} |",
            "",
            "### Per-Prompt TTS Breakdown",
            "",
            "| Test Prompt | Lang | Chars | Avg TTS Delay (ms) | Audio Duration (s) | RTF |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for tr in tts_bench["rows"]:
        lines.append(
            f"| {tr['label']} | {tr['lang'].upper()} | {tr['chars']} | {tr['avg_delay_ms']:.0f} | {tr['audio_duration_s']:.2f} | {tr['rtf']:.3f} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path


def main() -> int:
    s = requests.Session()
    s.trust_env = False

    health = s.get(f"{BASE_URL}/api/health", timeout=10).json()
    print("=== SYSTEM HEALTH ===")
    print("RAG:", health.get("rag", {}).get("indexed_vectors"), "vectors |", health.get("rag", {}).get("embedding_model"))
    print("TTS:", health.get("tts"))
    print()

    passed = 0
    failed = 0
    failures: List[Tuple[QATestCase, dict, str]] = []
    qa_rows: List[Dict[str, Any]] = []
    ttfts_instant: List[float] = []
    ttfts_llm: List[float] = []
    tts_delays_en: List[float] = []
    tts_delays_ar: List[float] = []

    print(f"{'#':>2} | {'Status':<4} | {'Category':<17} | {'L':<2} | {'TTFT':>7} | {'Total':>7} | {'Mode':<32} | Question")
    print("-" * 125)

    for idx, tc in enumerate(TEST_CASES, start=1):
        try:
            res, ttft_ms, total_ms = ask_stream(s, tc)
            ok, reason = tc.check(res)
            mode = res.get("mode", "")

            if "ollama" in mode:
                ttfts_llm.append(ttft_ms)
            else:
                ttfts_instant.append(ttft_ms)

            tts_note = ""
            tts_ms_val: Optional[float] = None
            if tc.test_tts and res.get("answer"):
                t_tts0 = time.perf_counter()
                tts_resp = s.post(
                    f"{BASE_URL}/api/tts",
                    json={"text": res["answer"], "lang": tc.lang, "rate": 1.0},
                    timeout=30,
                )
                tts_ms = (time.perf_counter() - t_tts0) * 1000.0
                if tts_resp.status_code != 200 or tts_resp.content[:4] != b"RIFF":
                    ok = False
                    reason = f"{reason}; TTS HTTP {tts_resp.status_code}"
                else:
                    tts_ms_val = round(tts_ms, 1)
                    if tc.lang == "ar":
                        tts_delays_ar.append(tts_ms)
                    else:
                        tts_delays_en.append(tts_ms)
                    tts_note = f" [TTS {tts_ms:.0f}ms]"

            status = "PASS" if ok else "FAIL"
            if ok:
                passed += 1
            else:
                failed += 1
                failures.append((tc, res, reason))

            qa_rows.append(
                {
                    "id": idx,
                    "status": status,
                    "category": tc.category,
                    "lang": tc.lang,
                    "question": tc.question,
                    "mode": mode,
                    "ttft_ms": round(ttft_ms, 1),
                    "total_ms": round(total_ms, 1),
                    "tts_ms": tts_ms_val,
                    "reason": reason,
                    "answer": res.get("answer") or "",
                }
            )

            short_mode = (mode[:30] + "..") if len(mode) > 32 else mode
            print(
                f"{idx:>2} | {status:<4} | {tc.category:<17} | {tc.lang:<2} | {ttft_ms:>5.0f}ms | {total_ms:>5.0f}ms | {short_mode:<32} | {tc.question[:36]}{tts_note}"
            )
        except Exception as exc:
            failed += 1
            failures.append((tc, {}, f"exception: {exc}"))
            qa_rows.append(
                {
                    "id": idx,
                    "status": "FAIL",
                    "category": tc.category,
                    "lang": tc.lang,
                    "question": tc.question,
                    "mode": "exception",
                    "ttft_ms": 0.0,
                    "total_ms": 0.0,
                    "tts_ms": None,
                    "reason": str(exc),
                    "answer": "",
                }
            )
            print(f"{idx:>2} | FAIL | {tc.category:<17} | {tc.lang:<2} |     ERR |     ERR | {'exception':<32} | {tc.question[:36]}")

    print("\nRunning 20-call Piper Neural TTS latency benchmark...")
    tts_bench = run_tts_benchmark(s)

    total = passed + failed
    summary = {
        "passed": passed,
        "failed": failed,
        "total": total,
        "pass_rate_pct": round((passed / max(1, total)) * 100.0, 1),
        "structured_count": len(ttfts_instant),
        "structured_avg_ms": round(statistics.mean(ttfts_instant), 1) if ttfts_instant else 0.0,
        "structured_median_ms": round(statistics.median(ttfts_instant), 1) if ttfts_instant else 0.0,
        "structured_max_ms": round(max(ttfts_instant), 1) if ttfts_instant else 0.0,
        "llm_count": len(ttfts_llm),
        "llm_avg_ms": round(statistics.mean(ttfts_llm), 1) if ttfts_llm else 0.0,
        "llm_median_ms": round(statistics.median(ttfts_llm), 1) if ttfts_llm else 0.0,
        "llm_max_ms": round(max(ttfts_llm), 1) if ttfts_llm else 0.0,
    }
    md_path, json_path = save_reports(health, qa_rows, summary, tts_bench)

    print("\n=== TEST SUMMARY ===")
    print(f"Passed: {passed}/{total} ({summary['pass_rate_pct']}%) | Failed: {failed}")
    print(f"Structured / Safety TTFT ({summary['structured_count']} tests): avg={summary['structured_avg_ms']:.0f} ms | median={summary['structured_median_ms']:.0f} ms | max={summary['structured_max_ms']:.0f} ms")
    print(f"Qwen 2.5 1.5B RAG TTFT   ({summary['llm_count']} tests): avg={summary['llm_avg_ms']:.0f} ms ({summary['llm_avg_ms']/1000:.2f}s) | median={summary['llm_median_ms']:.0f} ms | max={summary['llm_max_ms']:.0f} ms")
    print(f"TTS Benchmark (20 calls): EN avg={tts_bench['english']['avg_ms']:.0f} ms | AR avg={tts_bench['arabic']['avg_ms']:.0f} ms | Combined avg={tts_bench['combined']['avg_ms']:.0f} ms")
    print(f"Saved Markdown report: {md_path}")
    print(f"Saved JSON results:    {json_path}")

    if failures:
        print("\n=== FAILURE DETAILS ===")
        for tc, res, reason in failures:
            print(f"\n[FAIL] {tc.category} ({tc.lang}): {tc.question}")
            print(f"  Reason: {reason}")
            print(f"  Mode:   {res.get('mode')}")
            print(f"  Answer: {(res.get('answer') or '')[:300]}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
