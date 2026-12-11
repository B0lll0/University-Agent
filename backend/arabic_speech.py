"""How Arabic answers are read aloud, shared by the live voice (backend/tts_engine.py) and the
recorded Egyptian voice (scripts/render_arabic_voice.py): numbers as spoken Egyptian Arabic,
"MSA" -> إم إس إيه, emails spelled out, "EGP" -> جنيه, map coordinates skipped."""

from __future__ import annotations

import re

_ONES = ["صفر", "واحد", "اتنين", "تلاتة", "أربعة", "خمسة", "ستة", "سبعة", "تمانية", "تسعة", "عشرة",
         "حداشر", "اتناشر", "تلتاشر", "أربعتاشر", "خمستاشر", "ستاشر", "سبعتاشر", "تمنتاشر", "تسعتاشر"]
_TENS = ["", "", "عشرين", "تلاتين", "أربعين", "خمسين", "ستين", "سبعين", "تمانين", "تسعين"]
_HUNDREDS = ["", "مية", "ميتين", "تلتمية", "ربعمية", "خمسمية", "ستمية", "سبعمية", "تمنمية", "تسعمية"]
_THOUSANDS_FEW = {3: "تلات تلاف", 4: "أربع تلاف", 5: "خمس تلاف", 6: "ست تلاف", 7: "سبع تلاف",
                  8: "تمن تلاف", 9: "تسع تلاف", 10: "عشر تلاف"}


def _below_1000(n: int) -> str:
    parts = []
    if n >= 100:
        parts.append(_HUNDREDS[n // 100])
        n %= 100
    if n:
        if n < 20:
            parts.append(_ONES[n])
        else:
            parts.append(_TENS[n // 10] if n % 10 == 0 else f"{_ONES[n % 10]} و{_TENS[n // 10]}")
    return " و".join(parts)


def number_ar(n: int) -> str:
    """Egyptian spoken number: 17000 -> سبعتاشر ألف, 2026 -> ألفين ستة وعشرين."""
    if n == 0:
        return "صفر"
    if n >= 1_000_000:
        return " ".join(_ONES[int(d)] for d in str(n))
    thousands, rest = divmod(n, 1000)
    parts = []
    if thousands == 1:
        parts.append("ألف")
    elif thousands == 2:
        parts.append("ألفين")
    elif thousands in _THOUSANDS_FEW:
        parts.append(_THOUSANDS_FEW[thousands])
    elif thousands:
        parts.append(f"{_below_1000(thousands)} ألف")
    if rest:
        parts.append(_below_1000(rest))
    return " و".join(parts)


_LATIN = {
    "MSA": "إم إس إيه", "msa": "إم إس إيه", "SSB": "إس إس بي", "ELPT": "إي إل بي تي", "GPA": "جي بي إيه", "CPA": "سي بي إيه",
    "IELTS": "آيلتس", "TOEFL": "توفل", "IGCSE": "آي جي سي إس إي", "SAT": "سات", "QR": "كيو آر", "UK": "يو كيه",
    "American Diploma": "الدبلومة الأمريكية", "OL": "أو إل", "AL": "إيه إل", "EST": "إي إس تي", "IB": "آي بي", "Google Maps": "جوجل مابس", "WhatsApp": "واتساب",
    "ASE": "إيه إس إي", "CAD": "كاد", "BIM": "بي آي إم",
}
_LETTERS = {"A": "إيه", "B": "بي", "C": "سي", "D": "دي", "E": "إي", "F": "إف", "G": "جي", "K": "كيه", "H": "إتش", "M": "إم"}


_ROMAN = {"IV": "أربعة", "III": "تلاتة", "II": "اتنين", "I": "واحد"}
_D = r"(?<![\d,.])"  # number start (Arabic letters such as و may be glued in front: "و30")
_DE = r"(?![\d,]\d|\d)"


def spoken_ar(text: str) -> str:
    t = re.sub(r"\(\s*[A-Za-z][^)؀-ۿ]*\)", "", text)  # "(Qadra)" after the Arabic name
    t = t.replace("Bus-payment", "باص بيمنت").replace("PharmD", "فارم دي").replace("+", " و")
    t = re.sub(r"\d+\.\d{4,}،?\s*|\(Plus Code[^)]*\)", "", t)  # map coordinates: shown, not read out
    t = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
               lambda m: " دوت ".join(re.sub(r"@", " آت ", m.group(0)).split(".")), t)
    t = re.sub(r"(مدخل|Entrance)\s+(IV|III|II|I)\b", lambda m: f"مدخل {_ROMAN[m[2]]}", t)
    t = re.sub(r"£\s*(\d[\d,]*)", lambda m: f"{m[1]} جنيه استرليني", t)
    t = re.sub(r"\bEGP\b", "جنيه", t)
    t = t.replace("|", "،")
    t = re.sub(rf"{_D}(\d{{4}})/(\d{{4}}){_DE}", lambda m: f"{number_ar(int(m[1]))} و{number_ar(int(m[2]))}", t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", lambda m: m[1] + " في المية", t)
    t = re.sub(rf"{_D}(\d+)\.0{_DE}", r"\1", t)
    t = re.sub(rf"{_D}\d{{5,}}{_DE}", lambda m: " ".join(_ONES[int(d)] for d in m[0]), t)  # phone numbers: 16672
    t = re.sub(rf"{_D}(\d{{1,3}}(?:,\d{{3}})+|\d+){_DE}", lambda m: " " + number_ar(int(m[1].replace(",", ""))) + " ", t)
    for k, v in sorted(_LATIN.items(), key=lambda kv: -len(kv[0])):
        t = re.sub(rf"(?<![A-Za-z]){re.escape(k)}(?![A-Za-z])", v, t)
    t = re.sub(r"(?<![A-Za-z])([A-GKHM])(?![A-Za-z])", lambda m: _LETTERS[m[1]], t)
    t = re.sub(r"\b(eg|edu|info|admission)\b", lambda m: {"eg": "إي جي", "edu": "إيدو", "info": "إنفو",
                                                          "admission": "أدميشن"}[m[1]], t)
    t = t.replace(":", "،")
    t = re.sub(r"[•·()\[\]{}\"]", " ", t)
    t = re.sub(r"\s*،\s*$", "", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- bilingual Arabic + English splitting
# English emails, web domains, exam acronyms, and English words/phrases inside an Arabic sentence are
# split out so a native English voice pronounces them clearly instead of Arabic letter-by-letter guessing.
# Campus single-letter wings (A-M), room codes (K108, C111), EGP, MSA, and SSB stay inside Arabic flow.
_KEEP_IN_ARABIC = {"MSA", "SSB", "EGP", "IV", "III", "II", "I"}

_EN_ACRONYM_SPOKEN = {
    "ELPT": "E L P T",
    "IGCSE": "I G C S E",
    "SAT": "S A T",
    "EST": "E S T",
    "ACT": "A C T",
    "GPA": "G P A",
    "CGPA": "C G P A",
    "OL": "O level",
    "AL": "A level",
    "IB": "I B",
    "ASE": "A S E",
    "CSE": "C S E",
    "ECE": "E C E",
    "MSE": "M S E",
    "ISE": "I S E",
    "QR": "Q R",
    "UK": "U K",
    "AI": "A I",
    "PharmD": "Pharm D",
    "IELTS": "Ielts",
    "TOEFL": "Toefl",
}

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_DOMAIN_RE = re.compile(r"\b[A-Za-z0-9-]+\.(?:edu|com|org|net|gov)(?:\.[A-Za-z]{2,})?\b", re.IGNORECASE)
_EN_SPAN_RE = re.compile(
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|\b[A-Za-z0-9-]+\.(?:edu|com|org|net|gov)(?:\.[A-Za-z]{2,})?\b"
    r"|[A-Za-z]{2,}(?:[ \t'’\-/&]+[A-Za-z0-9]{2,})*"
)


def _format_domain_en(domain: str) -> str:
    parts = []
    for part in domain.split("."):
        low = part.lower()
        if low == "msa":
            parts.append("M S A")
        elif low == "eg":
            parts.append("E G")
        elif low == "edu":
            parts.append("edu")
        else:
            parts.append(part)
    return " dot ".join(parts)


def format_english_span(raw: str) -> str:
    """Turn an email, domain, acronym, or English phrase into clean English speech text."""
    s = raw.strip()
    if "@" in s and _EMAIL_RE.fullmatch(s):
        user, domain = s.split("@", 1)
        user_spoken = re.sub(r"[-_]+", " ", user).strip()
        return f"{user_spoken} at {_format_domain_en(domain)}"
    if _DOMAIN_RE.fullmatch(s):
        return _format_domain_en(s)
    # Replace known acronyms token-by-token so English TTS spells them cleanly
    def _rep_tok(m: "re.Match[str]") -> str:
        tok = m.group(0)
        return _EN_ACRONYM_SPOKEN.get(tok, _EN_ACRONYM_SPOKEN.get(tok.upper(), tok))

    s = re.sub(r"\b[A-Za-z]{2,6}\b", _rep_tok, s)
    s = re.sub(r"[-_]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def split_bilingual_ar(text: str) -> "list[tuple[str, str]]":
    """Split a mixed Arabic/English sentence into ordered (lang, spoken_text) segments.

    Pure-Arabic sentences return [("ar", spoken_ar(text))]. Mixed sentences keep Arabic runs
    on the Arabic voice (with Egyptian numbers/wings) and send English emails, domains,
    acronyms, and phrases to the English voice.
    """
    t = text or ""
    # Drop redundant Latin parentheticals right after Arabic ("قدرة (Qadra)"), coordinates, Plus Codes
    t = re.sub(r"\(\s*[A-Za-z][^)؀-ۿ]*\)", "", t)
    t = re.sub(r"\d+\.\d{4,}،?\s*|\(Plus Code[^)]*\)", "", t)
    # Keep room codes like K108 / C111 inside Arabic so they stay natural ("كيه مية وتمانية")
    t = re.sub(r"\b([A-GKHM])([0-5]\d{2})\b", lambda m: f"{_LETTERS[m[1]]} {m[2]}", t)

    segments: "list[tuple[str, str]]" = []
    pos = 0
    for m in _EN_SPAN_RE.finditer(t):
        raw = m.group(0).strip()
        if not raw:
            continue
        # Leave standalone MSA / SSB / EGP / Roman numerals inside Arabic flow
        if raw.upper() in _KEEP_IN_ARABIC:
            continue
        # Leave standalone room/course-like short 1-letter + digits or currency
        if re.fullmatch(r"[A-Za-z]\d+", raw):
            continue
        before = t[pos : m.start()]
        if re.search(r"[\u0621-\u064A0-9A-Za-z]", before):
            ar_piece = spoken_ar(before)
            if re.search(r"[\u0621-\u064A0-9A-Za-z]", ar_piece):
                segments.append(("ar", ar_piece))
        en_piece = format_english_span(raw)
        if en_piece:
            segments.append(("en", en_piece))
        pos = m.end()

    tail = t[pos:]
    if re.search(r"[\u0621-\u064A0-9A-Za-z]", tail):
        ar_piece = spoken_ar(tail)
        if re.search(r"[\u0621-\u064A0-9A-Za-z]", ar_piece):
            segments.append(("ar", ar_piece))

    # Merge adjacent segments of the same language
    merged: "list[tuple[str, str]]" = []
    for lang, seg in segments:
        if merged and merged[-1][0] == lang:
            merged[-1] = (lang, f"{merged[-1][1]} {seg}".strip())
        else:
            merged.append((lang, seg))
    return merged


def has_english_for_stitch(text: str) -> bool:
    """True when an Arabic sentence contains an English email, domain, acronym, or phrase."""
    return any(lang == "en" for lang, _ in split_bilingual_ar(text))
