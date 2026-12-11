"""Export MSA University 2026/2027 official tables into an ESP32-S3 PROGMEM C++ header.

Reads directly from backend/msa_curricula.py and backend/dataset_builder.py so the
Standalone ESP32-S3 (No Pi / No Server) firmware uses the exact same verified MSA data
inside <25 KB of on-chip Flash memory.

Usage:
    python scripts/export_msa_flash_header.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.dataset_builder import MSA_BUILDINGS, MSA_GATE_DIRECTIONS  # noqa: E402
from backend.msa_curricula import MSA_FACULTIES_DATA, MSA_TUITION_FEES  # noqa: E402

OUT_HEADER = ROOT / "firmware" / "esp32_s3_standalone" / "msa_knowledge_progmem.h"


def c_esc(text: str) -> str:
    return (
        (text or "")
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def main() -> None:
    OUT_HEADER.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "#pragma once",
        "// Auto-generated from MSA University 2026/2027 Official Guides (scripts/export_msa_flash_header.py)",
        "// Stored in ESP32-S3 on-chip Flash (PROGMEM) — ZERO Raspberry Pi, ZERO Server, ZERO Internet!",
        "#include <Arduino.h>",
        "",
        "struct MsaBuildingInfo {",
        "  const char* code;",
        "  const char* en_name;",
        "  const char* ar_name;",
        "  const char* en_desc;",
        "  const char* ar_desc;",
        "};",
        "",
        "struct MsaFacultyTuition {",
        "  const char* key;",
        "  const char* label_en;",
        "  const char* label_ar;",
        "  const char* duration_en;",
        "  const char* cat_a;",
        "  const char* cat_b;",
        "  const char* cat_c;",
        "  const char* cat_d;",
        "  const char* uk_fee;",
        "};",
        "",
        "struct MsaGateDir {",
        "  const char* group;",
        "  char gate;",
        "  const char* en_dir;",
        "  const char* ar_dir;",
        "};",
        "",
        "static const MsaBuildingInfo MSA_BUILDINGS_FLASH[] PROGMEM = {",
    ]

    seen_codes = set()
    for code in ["A", "B", "C", "D", "E", "F", "G", "H", "K", "L", "M", "N", "7", "11", "12", "SSB"]:
        b = MSA_BUILDINGS.get(code)
        if not b or code in seen_codes:
            continue
        seen_codes.add(code)
        lines.append(
            f'  {{"{c_esc(code)}", "{c_esc(b["en_name"])}", "{c_esc(b["ar_name"])}", '
            f'"{c_esc(b["en_desc"])}", "{c_esc(b["ar_desc"])}"}},'
        )
    lines.append("};")
    lines.append("static const size_t MSA_BUILDINGS_COUNT = sizeof(MSA_BUILDINGS_FLASH) / sizeof(MSA_BUILDINGS_FLASH[0]);")
    lines.append("")

    lines.append("static const MsaFacultyTuition MSA_TUITION_FLASH[] PROGMEM = {")
    for fk, fee in MSA_TUITION_FEES.items():
        fac = MSA_FACULTIES_DATA.get(fk, {})
        egp = fee["egyptian_egp"]
        lines.append(
            f'  {{"{c_esc(fk)}", "{c_esc(fee["label_en"])}", "{c_esc(fee["label_ar"])}", '
            f'"{c_esc(fac.get("duration_en", "4 years"))}", '
            f'"{c_esc(egp["A"]["total"])}", "{c_esc(egp["B"]["total"])}", '
            f'"{c_esc(egp["C"]["total"])}", "{c_esc(egp["D"]["total"])}", '
            f'"{c_esc(fee.get("uk_fee", ""))}"}},'
        )
    lines.append("};")
    lines.append("static const size_t MSA_TUITION_COUNT = sizeof(MSA_TUITION_FLASH) / sizeof(MSA_TUITION_FLASH[0]);")
    lines.append("")

    lines.append("static const MsaGateDir MSA_GATE_DIRS_FLASH[] PROGMEM = {")
    for grp, gates in MSA_GATE_DIRECTIONS.items():
        for g_num in ("1", "2", "3", "4"):
            gd = gates[g_num]
            lines.append(f'  {{"{c_esc(grp)}", \'{g_num}\', "{c_esc(gd["en"])}", "{c_esc(gd["ar"])}"}},')
    lines.append("};")
    lines.append("static const size_t MSA_GATE_DIRS_COUNT = sizeof(MSA_GATE_DIRS_FLASH) / sizeof(MSA_GATE_DIRS_FLASH[0]);")
    lines.append("")

    static_cards = {
        "FOOD_COURT_EN": (
            "MSA University Food Court restaurants and cafes:\n"
            "- Qadra\n- Krispy Kreme\n- Cinnabon\n- Cilantro\n- TBS (The Bakery Shop)\n"
            "- Batates & Zalabya\n- Abu Auf\n- Costa Coffee\n- Papa John's"
        ),
        "FOOD_COURT_AR": (
            "المطاعم والكافيهات في فود كورت جامعة MSA:\n"
            "- قدرة\n- كريسبي كريم\n- سينابون\n- سيلانترو\n- تي بي إس (TBS)\n"
            "- بطاطس وزلابيا\n- أبو عوف\n- كوستا كوفي\n- بابا جونز"
        ),
        "BUS_FEES_EN": (
            "Official MSA Bus Fees (per semester):\n"
            "- October / Zayed / Hadayek El Ahram: 12,000 EGP\n"
            "- Haram / Faisal / Mohandessin: 14,000 EGP\n"
            "- El Sayyeda Zeinab / El Manial: 15,000 EGP\n"
            "- Maadi / Nasr City / Heliopolis / Shubra: 17,000 EGP\n"
            "- New Cairo / Helwan / Suez Bridge: 18,000 EGP\n"
            "- Al Rehab: 23,000 EGP | Madinaty: 25,000 EGP\n"
            "Reserve at Bus Room K108 (Building K) or Bus-payment@msa.edu.eg."
        ),
        "BUS_FEES_AR": (
            "رسوم أتوبيسات جامعة MSA (لكل فصل دراسي):\n"
            "- أكتوبر / الشيخ زايد / حدائق الأهرام: 12,000 جنيه\n"
            "- الهرم / فيصل / المهندسين: 14,000 جنيه\n"
            "- السيدة زينب / المنيل: 15,000 جنيه\n"
            "- المعادي / مدينة نصر / مصر الجديدة / شبرا: 17,000 جنيه\n"
            "- القاهرة الجديدة / حلوان / جسر السويس: 18,000 جنيه\n"
            "- الرحاب: 23,000 جنيه | مدينتي: 25,000 جنيه\n"
            "الحجز في غرفة الأتوبيس K108 (مبنى K) أو Bus-payment@msa.edu.eg."
        ),
        "ATTENDANCE_EN": (
            "MSA Attendance Policy: Students must maintain at least 75% attendance across lectures, "
            "tutorials, and labs for each module. Exceeding 25% absence results in exam deprivation."
        ),
        "ATTENDANCE_AR": (
            "قواعد الحضور بجامعة MSA: يشترط حضور 75% على الأقل في المحاضرات والسكاشن والمعامل لكل مادة، "
            "وتجاوز 25% غياب يؤدي للحرمان من الامتحان النهائي."
        ),
        "ELPT_EN": (
            "ELPT Exemption: Valid IELTS, TOEFL, IGCSE English (grade B or 6+), IB, Canadian diploma, "
            "or qualifying SAT/ACT/EST scores exempt you from the English Language Placement Test."
        ),
        "ELPT_AR": (
            "الإعفاء من اختبار الإنجليزي ELPT: يُعفى حاملو شهادات IELTS أو TOEFL أو IGCSE إنجليزي (B أو 6+) "
            "أو IB أو الدبلومة الكندية أو درجات SAT/ACT/EST المؤهلة."
        ),
        "STUDENT_AFFAIRS_EN": (
            "I don't have that information in my standalone ESP32-S3 records. "
            "Please check with Student Affairs in Building B (SSB)."
        ),
        "STUDENT_AFFAIRS_AR": (
            "لا تتوفر هذه المعلومة في سجلات شريحة ESP32-S3 لدي. "
            "يرجى مراجعة شؤون الطلاب في مبنى B (مبنى خدمات الطلاب SSB)."
        ),
    }

    for k, v in static_cards.items():
        lines.append(f'static const char {k}[] PROGMEM = "{c_esc(v)}";')

    content = "\n".join(lines) + "\n"
    OUT_HEADER.write_text(content, encoding="utf-8")
    print(f"GENERATED: {OUT_HEADER} ({len(content.encode('utf-8')):,} bytes)")


if __name__ == "__main__":
    main()
