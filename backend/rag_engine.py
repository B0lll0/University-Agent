"""Offline Vector RAG Engine using Persistent ChromaDB + Local/Ollama Embeddings & LLM.

Architecture aligned with the Edge AI Avatar Campus Assistant specification:
1. Embedding Layer:
   - Uses Ollama `nomic-embed-text` (768-dim) when local Ollama is running.
   - Falls back to a 100% offline 384-dim L2-normalized bilingual (Arabic + English)
     word + character n-gram dense vector embedder so ChromaDB vector search runs
     with zero internet downloads and handles student typos naturally.
2. Vector Database Layer:
   - Uses Persistent ChromaDB (`data/chroma_db`, cosine HNSW index) whenever chromadb
     is installed, with an automatic pure-Python cosine vector index fallback.
3. Augmented Generation Layer:
   - Injects top-K retrieved vector chunks into a strict grounded prompt for local
     Ollama (`phi3:mini` / `llama3.2:1b` Q4_K_M) when available, or synthesizes
     directly from the retrieved chunks without hallucination.
"""

from __future__ import annotations

from backend.config import OLLAMA_URL

import hashlib
import math
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

TOKEN_RE = re.compile(r"[\u0621-\u065F\u0660-\u0669\u0670]+|[A-Za-z0-9]+")
VECTOR_DIM = 384
COLLECTION_PREFIX = "campus_rag"


def normalize_arabic_token(token: str) -> str:
    token = re.sub(r"[\u064B-\u065F\u0670]", "", token)
    token = token.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    token = token.replace("ى", "ي").replace("ة", "ه")
    token = token.lower()
    if re.match(r"^[\u0621-\u064A]{4,}$", token):
        for prefix in ("وال", "بال", "كال", "فال", "لل", "ال"):
            if token.startswith(prefix) and len(token) - len(prefix) >= 3:
                token = token[len(prefix) :]
                break
    return token


def tokenize_bilingual(text: str) -> List[str]:
    keep_short = {"g", "1", "2", "3", "4", "5", "6", "7", "8", "9"}
    return [
        normalize_arabic_token(tok)
        for tok in TOKEN_RE.findall(text or "")
        if len(tok) > 1 or tok.lower() in keep_short
    ]


def compute_local_dense_embedding(text: str, dim: int = VECTOR_DIM) -> List[float]:
    """Deterministic 384-dim L2-normalized bilingual word + char n-gram vector.

    Runs 100% offline in <1ms on Raspberry Pi 3/4/5 and handles both Arabic/English
    vocabulary and common student spelling typos via character trigrams.
    """
    vec = [0.0] * dim
    tokens = tokenize_bilingual(text)
    if not tokens:
        vec[0] = 1.0
        return vec

    features: List[Tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.2))
        if len(tok) >= 3:
            padded = f"^{tok}$"
            for i in range(len(padded) - 2):
                features.append((f"c3:{padded[i:i+3]}", 0.65))
        if len(tok) >= 4:
            for i in range(len(tok) - 3):
                features.append((f"c4:{tok[i:i+4]}", 0.8))

    for idx in range(len(tokens) - 1):
        features.append((f"bg:{tokens[idx]}_{tokens[idx+1]}", 1.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def list_ollama_models(ollama_url: str = OLLAMA_URL) -> List[str]:
    """Return all locally installed Ollama model tags."""
    try:
        resp = requests.get(f"{ollama_url}/api/tags", timeout=1.5)
        if resp.status_code == 200:
            return [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
    except Exception:
        pass
    return []


def resolve_ollama_model(preferred: str = "", ollama_url: str = OLLAMA_URL, is_embed: bool = False) -> Optional[str]:
    """Resolve a requested or default Ollama model name to an exact installed tag."""
    models = list_ollama_models(ollama_url)
    if not models:
        return None

    if is_embed:
        for m in models:
            if "nomic-embed-text" in m.lower() or "embed" in m.lower():
                return m
        return None

    chat_models = [m for m in models if "embed" not in m.lower()]
    if not chat_models:
        return None

    if preferred:
        pref_low = preferred.lower().strip()
        for m in chat_models:
            if m.lower() == pref_low:
                return m
        pref_base = pref_low.split(":")[0]
        for m in chat_models:
            if pref_base and pref_base in m.lower():
                return m

    # Default preference: the configured edge model (EDGE_LLM, Llama 3.2 1B Q4_K_M by default), then other
    # small 4-bit models. Phi-3 Mini is last: in our benchmark it was 5-10x slower and weaker in Arabic.
    from backend.config import EDGE_LLM

    for m in chat_models:
        if m.lower() == EDGE_LLM.lower():
            return m
    for hint in ("llama3.2", "qwen", "phi3", "gemma", "mistral"):
        for m in chat_models:
            if hint in m.lower():
                return m
    return chat_models[0]


def _try_ollama_batch_embeddings(
    texts: List[str],
    ollama_url: str = OLLAMA_URL,
    model: str = "nomic-embed-text:latest",
    batch_size: int = 32,
) -> Optional[List[List[float]]]:
    """Batch-embed texts rapidly via Ollama /api/embed with /api/embeddings fallback."""
    all_vecs: List[List[float]] = []
    safe_texts = [re.sub(r"\s+", " ", (t or " ")).strip()[:1200] or " " for t in texts]
    try:
        for i in range(0, len(safe_texts), batch_size):
            batch = safe_texts[i : i + batch_size]
            resp = requests.post(
                f"{ollama_url}/api/embed",
                json={"model": model, "input": batch, "truncate": True, "keep_alive": "30m"},
                timeout=90,
            )
            if resp.status_code == 200 and isinstance(resp.json().get("embeddings"), list):
                embs = resp.json()["embeddings"]
                if len(embs) == len(batch):
                    all_vecs.extend(embs)
                    continue
            # Fallback to single /api/embeddings if /api/embed unavailable
            for single in batch:
                v = _try_ollama_embedding(single, ollama_url=ollama_url, model=model)
                if v is None:
                    return None
                all_vecs.append(v)
        return all_vecs if len(all_vecs) == len(texts) else None
    except Exception:
        return None


def _try_ollama_embedding(text: str, ollama_url: str = OLLAMA_URL, model: str = "nomic-embed-text:latest") -> Optional[List[float]]:
    try:
        resp = requests.post(
            f"{ollama_url}/api/embeddings",
            json={"model": model, "prompt": (text or " ")[:1500], "keep_alive": "30m"},
            timeout=15,
        )
        if resp.status_code == 200 and isinstance(resp.json().get("embedding"), list):
            return resp.json()["embedding"]
    except Exception:
        pass
    return None


# Function words ignored by the grounding check (they carry no facts).
_STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "with", "from", "that", "this", "which", "has", "have",
    "had", "its", "their", "they", "you", "your", "can", "will", "not", "but", "all", "any", "also",
    "who", "what", "when", "where", "how", "into", "per", "than", "then", "there", "these", "those",
    "about", "each", "must", "should", "may", "only", "such", "been", "being", "our", "out", "one",
    "التي", "الذي", "الذين", "هذا", "هذه", "ذلك", "على", "إلى", "الى", "عن", "مع", "كل", "او", "أو",
    "ان", "أن", "إن", "كان", "يتم", "هي", "هو", "لا", "ما", "من", "في", "بعد", "قبل", "عند", "حتى",
}

_GENERIC_TOKENS = {
    "msa", "university", "what", "which", "where", "when", "how", "the", "and", "are", "for", "does",
    "جامعة", "الجامعة", "ايه", "إيه", "ماذا", "هي", "هو", "فين", "ازاي", "كيف", "متى", "التي", "الذي",
}

# Campus boilerplate words appear across almost every MSA document and carry no topic identity on their own.
_CAMPUS_BOILERPLATE = {
    "msa", "university", "campus", "college", "faculty", "faculties", "student", "students",
    "program", "programs", "programme", "programmes", "degree", "degrees", "egypt", "october",
    "tell", "info", "information", "does", "have", "has", "there", "please", "want", "know",
    "need", "get", "take", "give", "offer", "offers", "provide", "provides", "available",
    "exist", "exists", "any", "much", "many", "used", "kind", "type", "types",
    "جامعه", "جامع", "جامعي", "جامعيه", "حرم", "طالب", "طلاب", "طلبه", "كليه", "كليات",
    "قسم", "اقسام", "يوجد", "توجد", "موجود", "موجوده", "فيها", "فيه", "عايز", "اعرف",
    "معلومات", "كلمني", "قولي", "ممكن", "اريد", "اكتوبر", "مصر", "دراسه", "دراسي", "دراسيه",
    "تخصص", "تخصصات", "نظام", "شروط", "متاح", "متاحه", "موجودين",
}

# Bare polarity/hedging words must never count as grounded factual evidence on their own.
_POLARITY_AND_FILLER = {
    "yes", "yeah", "yep", "no", "nope", "not", "true", "false", "none", "never",
    "typically", "usually", "generally", "often", "probably", "likely", "answer",
    "نعم", "لا", "ايوه", "اجل", "كلا", "ليس", "ليست", "بالتاكيد", "طبعا",
    "عاده", "غالبا", "جواب", "اجابه",
}

# Non-October months (October appears in "6th of October City") must appear in context if claimed.
_MONTH_TOKENS = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "november", "december",
    "يناير", "فبراير", "مارس", "ابريل", "مايو", "يونيو", "يوليو",
    "اغسطس", "سبتمبر", "نوفمبر", "ديسمبر",
}

_POLARITY_START_RE = re.compile(r"^\s*(?:yes|no|نعم|لا|أيوة|ايوه|كلا)\b", re.IGNORECASE)


def _stem_token(tok: str) -> str:
    """Light suffix stemmer for Arabic and English topic matching (avoids conflating verb 'houses' with noun 'housing')."""
    if not tok or len(tok) < 4:
        return tok
    if re.search(r"[\u0621-\u064A]", tok):
        for suf in ("ات", "ين", "ون", "يه", "ي", "ه"):
            if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                return tok[: -len(suf)]
        return tok
    if tok.endswith("ies") and len(tok) >= 5:
        return tok[:-3] + "y"
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is", "es")) and len(tok) >= 4:
        return tok[:-1]
    return tok


def _topic_in_ctx(tok: str, ctx_toks: set, ctx_stems: set) -> bool:
    if tok in ctx_toks:
        return True
    stem = _stem_token(tok)
    return stem in ctx_toks or stem in ctx_stems


def _extract_topic_tokens(question: str) -> set:
    """Distinctive topic words in the student's question (excluding generic campus boilerplate)."""
    return (
        {t for t in tokenize_bilingual(question) if len(t) > 2}
        - _GENERIC_TOKENS
        - _STOPWORDS
        - _CAMPUS_BOILERPLATE
        - _POLARITY_AND_FILLER
    )


def _llm_confirms_relevance(model: str, question: str, answer: str, context_blocks: str = "") -> bool:
    """Ask the local LLM a strict YES/NO: is `answer` explicitly supported by `context_blocks` and does it answer `question`?"""
    try:
        user_content = (
            f"Context:\n{context_blocks[:2200]}\n\nQuestion: {question}\nAnswer: {answer[:400]}\n\n"
            "Does the Context explicitly support every claim in the Answer and directly answer the Question? "
            "Reply NO if the Answer guesses Yes/No or adds any fact not explicitly written in the Context."
            if context_blocks
            else f"Question: {question}\nAnswer: {answer[:600]}\n\nDoes the answer directly answer the question?"
        )
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "You are a strict fact-checker. Reply with exactly one word: YES or NO."},
                    {"role": "user", "content": user_content},
                ],
                "stream": False,
                "keep_alive": "60m",
                # Same num_ctx as the answer call: a different value makes Ollama reload the model (~10 s).
                "options": {"temperature": 0, "seed": 7, "num_predict": 3, "num_ctx": 2048},
            },
            timeout=30,
        )
        verdict = ((resp.json().get("message") or {}).get("content") or "").strip().upper()
        return verdict.startswith("YES") or verdict.startswith("نعم")
    except Exception:
        return True  # never block an answer just because the check itself failed


def _ollama_has_model(model_prefix: str, ollama_url: str = OLLAMA_URL) -> bool:
    return resolve_ollama_model(model_prefix, ollama_url=ollama_url, is_embed=("embed" in model_prefix.lower())) is not None


def _focus_passage(text: str, question: str, limit: int = 360) -> str:
    """Keep the sentences of a passage that share words with the question (original order)."""
    text = text or ""
    if len(text) <= limit:
        return text
    sentences = re.split(r"(?<=[.!?؟])\s+|\n+", text)
    q_toks = {t for t in tokenize_bilingual(question) if len(t) > 2} - _GENERIC_TOKENS
    scored = []
    for idx, sent in enumerate(sentences):
        if not sent.strip():
            continue
        overlap = len(q_toks & set(tokenize_bilingual(sent)))
        scored.append((overlap, -idx, idx, sent.strip()))
    keep, used = [], 0
    for overlap, _neg, idx, sent in sorted(scored, reverse=True):
        if used and used + len(sent) > limit:
            continue
        keep.append((idx, sent))
        used += len(sent) + 1
        if used >= limit:
            break
    return " ".join(sent for _idx, sent in sorted(keep))[: limit + 200]


def _is_grounded(text: str, question: str, context_blocks: str) -> bool:
    """Anti-hallucination grounding check.

    Rejects:
    1. Bare Yes/No or question-echoing answers that cite zero supporting facts from the context
       (e.g. "نعم." or "No." or "نعم، يوجد سكن جامعي في جامعة MSA." when housing is never mentioned).
    2. Invented factual tokens (e.g. "Qatar", "February", ungrounded numbers) not present in context.
    Words are only checked against context in the same script (Arabic/Latin), so an Arabic answer
    built from English context is not wrongly rejected.
    """
    raw_ans_toks = tokenize_bilingual(text)
    ans_toks = {t for t in raw_ans_toks if len(t) > 2}
    ctx_toks = set(tokenize_bilingual(context_blocks))
    ctx_stems = {_stem_token(t) for t in ctx_toks}
    q_all = set(tokenize_bilingual(question))
    ctx_has_ar = bool(re.search(r"[\u0621-\u064A]", context_blocks))
    ctx_has_latin = bool(re.search(r"[A-Za-z]", context_blocks))
    ans_has_ar = bool(re.search(r"[\u0621-\u064A]", text))
    same_script_ctx = ctx_has_ar if ans_has_ar else ctx_has_latin

    # Reject bare Yes/No or filler-only outputs ("نعم.", "لا.", "Yes.", "No.")
    meaningful_ans = ans_toks - _STOPWORDS - _POLARITY_AND_FILLER
    if not meaningful_ans:
        return False

    # Any newly introduced digit token (year, fee, building number) must exist in context
    new_numbers = {t for t in raw_ans_toks if t.isdigit() and t not in q_all}
    if new_numbers and any(n not in ctx_toks for n in new_numbers):
        return False

    def _checkable(tok: str) -> bool:
        is_ar_tok = bool(re.search(r"[\u0621-\u064A]", tok))
        return (ctx_has_ar if is_ar_tok else ctx_has_latin) and tok not in _STOPWORDS and tok not in _POLARITY_AND_FILLER

    new_facts = {t for t in meaningful_ans - q_all if _checkable(t)}
    substantive_new = new_facts - _CAMPUS_BOILERPLATE

    # Any month claim or sensitive amenity claim (e.g. "housing", "swimming", "سكن", "سباحة") in the
    # answer—even if echoed from the question ("نعم، في سكن طلابي...")—must appear in the context.
    _SENSITIVE_CLAIMS = _MONTH_TOKENS | {
        "housing", "dorm", "dorms", "dormitory", "dormitories", "hostel", "accommodation",
        "swimming", "pool", "wifi", "password", "parking", "dean",
        "سكن", "مبيت", "سباحه", "مسبح", "حمام", "واي", "باسورد", "عميد",
    }
    if any(not _topic_in_ctx(m, ctx_toks, ctx_stems) for m in (ans_toks & _SENSITIVE_CLAIMS)):
        return False

    # If the answer added ZERO substantive facts beyond repeating the question + Yes/No + boilerplate,
    # it has no supporting evidence from the retrieved guides -> reject.
    if not substantive_new:
        return not same_script_ctx

    matched = {t for t in substantive_new if _topic_in_ctx(t, ctx_toks, ctx_stems)}
    return len(matched) / len(substantive_new) >= 0.40


_SENTENCE_END = re.compile(r"[.!?؟\n](?=\s)")
_CLAUSE_END = re.compile(r"[,،;:](?=\s)")


def _next_release(text: str, start: int) -> Optional[int]:
    """Where the next speakable piece ends: a sentence end (3+ words) or, so speech can start
    before a long sentence is finished, a comma / Arabic comma after 6+ words."""
    for m in _SENTENCE_END.finditer(text, start):
        if len(text[start : m.end()].split()) >= 3:
            return m.end()
    for m in _CLAUSE_END.finditer(text, start):
        if len(text[start : m.end()].split()) >= 6:
            return m.end()
    return None


def _stream_checked_sentences(
    model: str,
    payload: Dict[str, Any],
    question: str,
    context_blocks: str,
    is_ar_q: bool,
    on_piece: Callable[[str], None],
) -> Tuple[str, bool]:
    """Stream the LLM answer and pass on each sentence as soon as it passes the checks.

    Speech can start after the first sentence (~0.3 s of generation) instead of after the
    whole answer. Returns (full_text, stopped); stopped=True means the answer was rejected
    (NOT_IN_RECORDS, not grounded, off-topic or wrong language) and nothing more is released.
    """
    body = dict(payload, stream=True)
    full, released = "", 0
    relevance_checked = False
    sentence_only = False  # set while waiting for a full first sentence (see below)
    q_toks = {t for t in tokenize_bilingual(question) if len(t) > 2} - _GENERIC_TOKENS
    topic_toks = _extract_topic_tokens(question)
    ctx_set = set(tokenize_bilingual(context_blocks))
    ctx_stems = {_stem_token(t) for t in ctx_set}
    topic_cov = (
        len({t for t in topic_toks if _topic_in_ctx(t, ctx_set, ctx_stems)}) / len(topic_toks)
        if topic_toks
        else 0.0
    )
    # Fast path only when ALL distinctive topic words are grounded in the retrieved MSA text.
    if len(topic_toks) >= 2 and topic_cov >= 0.99:
        relevance_checked = True

    def _release(piece: str, is_last: bool) -> str:
        """Return "ok" (spoken), "wait" (need more text first) or "reject"."""
        nonlocal relevance_checked, sentence_only
        piece = piece.strip()
        if not piece:
            return "ok"
        if is_ar_q and not re.search(r"[\u0621-\u064A]", piece):
            return "reject"
        if not _is_grounded(piece, question, context_blocks):
            return "reject"
        needs_entailment = (
            not relevance_checked
            or (topic_cov < 1.0 and bool(_POLARITY_START_RE.match(piece)))
        )
        if needs_entailment:
            a_toks = {t for t in tokenize_bilingual(piece) if len(t) > 2}
            low_overlap = bool(q_toks and a_toks and len(q_toks & a_toks) / len(q_toks) < 0.34)
            uncertain_topic = bool(topic_toks and topic_cov < 1.0)
            if low_overlap or uncertain_topic or bool(_POLARITY_START_RE.match(piece)):
                # Judge relevance on a whole sentence, never on half a clause.
                if not is_last and not _SENTENCE_END.search(piece + " ") and len(piece.split()) < 14:
                    sentence_only = True
                    return "wait"
                if not _llm_confirms_relevance(model, question, piece, context_blocks=context_blocks):
                    return "reject"
            relevance_checked = True
            sentence_only = False
        on_piece(piece)
        return "ok"

    def _boundary(start: int) -> Optional[int]:
        if sentence_only:
            # Waiting to judge relevance: a full sentence, or a long clause (14+ words) so a
            # very long first sentence (common in Arabic) does not hold speech back for seconds.
            for m in _SENTENCE_END.finditer(full, start):
                return m.end()
            for m in _CLAUSE_END.finditer(full, start):
                if len(full[start : m.end()].split()) >= 14:
                    return m.end()
            return None
        return _next_release(full, start)

    with requests.post(f"{OLLAMA_URL}/api/chat", json=body, stream=True, timeout=60) as resp:
        if resp.status_code != 200:
            return "", True
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            full += (chunk.get("message") or {}).get("content") or ""
            head = full.lstrip().upper()
            if "NOT_IN_RECORDS".startswith(head[:14]) and len(head) < 14:
                continue  # might still become NOT_IN_RECORDS: hold
            if "NOT_IN_RECORDS" in full.upper():
                return full, True
            while True:
                end = _boundary(released)
                if end is None:
                    break
                verdict = _release(full[released:end], is_last=False)
                if verdict == "reject":
                    return full, True
                if verdict == "wait":
                    break
                released = end
            if chunk.get("done"):
                break
    if "NOT_IN_RECORDS" in full.upper():
        return full, True
    if full[released:].strip() and _release(full[released:], is_last=True) != "ok":
        return full, True
    return full.strip(), False


class EdgeRAGEngine:
    """Persistent ChromaDB-backed Vector RAG engine with graceful local cosine fallback."""

    def __init__(self, persist_dir: Path) -> None:
        self.persist_dir = persist_dir
        self._client: Any = None
        self._chroma_available = False
        self._in_memory_records: List[Dict[str, Any]] = []
        self._last_embed_mode = "local_bilingual_384d"
        self._indexed_count = 0
        self._init_chroma()

    def _init_chroma(self) -> None:
        try:
            import chromadb  # type: ignore

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._chroma_available = True
            # Detect existing persisted collection count so startup is instant
            for mode in ("ollama_nomic", "local_bilingual_384d"):
                try:
                    col = self._client.get_collection(name=self._collection_name(mode))
                    cnt = col.count()
                    if cnt > 0:
                        self._last_embed_mode = mode
                        self._indexed_count = cnt
                        break
                except Exception:
                    continue
        except Exception:
            self._client = None
            self._chroma_available = False

    @property
    def status(self) -> Dict[str, Any]:
        return {
            "vector_db": "ChromaDB (Persistent)" if self._chroma_available else "Local Cosine Vector Store",
            "chromadb_active": self._chroma_available,
            "embedding_model": (
                "nomic-embed-text (Ollama)" if self._last_embed_mode == "ollama_nomic" else "Bilingual Hybrid Vector (384d)"
            ),
            "indexed_vectors": self._indexed_count,
            "persist_dir": str(self.persist_dir),
        }

    def query_vector_for(self, question: str) -> Optional[List[float]]:
        """nomic vector of the question last passed to retrieve(), if any."""
        last = getattr(self, "last_query", None)
        return last[1] if last and last[0] == question else None

    def embed_texts(self, texts: List[str]) -> Optional[List[List[float]]]:
        """nomic vectors for short texts (used once to embed the prepared-answer examples)."""
        tag = resolve_ollama_model("nomic-embed-text", is_embed=True)
        return _try_ollama_batch_embeddings(texts, model=tag) if tag else None

    def _collection_name(self, embed_mode: str) -> str:
        return f"{COLLECTION_PREFIX}_{embed_mode}"

    def rebuild_index(self, chunks: List[Dict[str, Any]], qa_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Embed and upsert all RAG chunks and Q&A pairs into Persistent ChromaDB."""
        records: List[Dict[str, Any]] = []
        for chk in chunks:
            records.append(
                {
                    "id": f"chunk::{chk['id']}",
                    "kind": "chunk",
                    "title": chk.get("heading", ""),
                    "embed_text": f"{chk.get('heading', '')}\n{chk.get('text', '')}",
                    "display_text": chk.get("text", ""),
                    "source_file": chk.get("source_file", "Unknown"),
                    "course": chk.get("course", ""),
                    "language": chk.get("language", "en"),
                }
            )
        for qa in qa_pairs:
            records.append(
                {
                    "id": f"qa::{qa['id']}",
                    "kind": "qa",
                    "title": qa.get("question", ""),
                    "embed_text": f"Q: {qa.get('question', '')}\nA: {qa.get('answer', '')}",
                    "display_text": qa.get("answer", ""),
                    "source_file": qa.get("source_file", "Unknown"),
                    "course": qa.get("course", ""),
                    "language": qa.get("language", "en"),
                }
            )

        embed_model_tag = resolve_ollama_model("nomic-embed-text", is_embed=True) if records else None
        embeddings: List[List[float]] = []
        embed_mode = "local_bilingual_384d"

        if embed_model_tag:
            nomic_vecs = _try_ollama_batch_embeddings(
                [r["embed_text"] for r in records],
                model=embed_model_tag,
                batch_size=32,
            )
            if nomic_vecs:
                embeddings = nomic_vecs
                embed_mode = "ollama_nomic"

        if not embeddings:
            embeddings = [compute_local_dense_embedding(rec["embed_text"]) for rec in records]
            embed_mode = "local_bilingual_384d"

        self._last_embed_mode = embed_mode
        self._indexed_count = len(records)
        self._in_memory_records = [
            {**rec, "embedding": vec} for rec, vec in zip(records, embeddings)
        ]

        if self._chroma_available and self._client is not None:
            col_name = self._collection_name(embed_mode)
            try:
                self._client.delete_collection(name=col_name)
            except Exception:
                pass
            collection = self._client.get_or_create_collection(
                name=col_name,
                metadata={"hnsw:space": "cosine"},
            )
            if records:
                # Upsert in safe batches of 200 to stay under ChromaDB SQLite limits
                for i in range(0, len(records), 200):
                    batch_rec = records[i : i + 200]
                    batch_emb = embeddings[i : i + 200]
                    collection.upsert(
                        ids=[r["id"] for r in batch_rec],
                        documents=[r["display_text"] for r in batch_rec],
                        embeddings=batch_emb,
                        metadatas=[
                            {
                                "kind": r["kind"],
                                "title": r["title"][:240],
                                "source_file": r["source_file"],
                                "course": r["course"],
                                "language": r["language"],
                            }
                            for r in batch_rec
                        ],
                    )

        return self.status

    def retrieve(
        self,
        question: str,
        chunks: List[Dict[str, Any]],
        qa_pairs: List[Dict[str, Any]],
        top_k: int = 4,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Retrieve top-K semantically similar records from Persistent ChromaDB (or cosine fallback)."""
        expected_total = len(chunks) + len(qa_pairs)
        if expected_total == 0:
            return [], self.status

        if self._indexed_count != expected_total:
            self.rebuild_index(chunks, qa_pairs)
        elif not self._chroma_available and not self._in_memory_records:
            self.rebuild_index(chunks, qa_pairs)

        query_vec: Optional[List[float]] = None
        if self._last_embed_mode == "ollama_nomic":
            embed_tag = resolve_ollama_model("nomic-embed-text", is_embed=True)
            if embed_tag:
                query_vec = _try_ollama_embedding(question, model=embed_tag)
        if query_vec is None:
            if self._last_embed_mode == "ollama_nomic":
                # Ollama went offline since last index; rebuild local vectors seamlessly
                self.rebuild_index(chunks, qa_pairs)
            query_vec = compute_local_dense_embedding(question)
        # Shared with the prepared-answer matcher so it needs no second embedding call.
        self.last_query = (question, query_vec if self._last_embed_mode == "ollama_nomic" else None)

        results: List[Dict[str, Any]] = []
        n_fetch = min(max(top_k * 4, 16), self._indexed_count)

        if self._chroma_available and self._client is not None:
            try:
                col_name = self._collection_name(self._last_embed_mode)
                collection = self._client.get_collection(name=col_name)
                raw = collection.query(
                    query_embeddings=[query_vec],
                    n_results=n_fetch,
                    include=["documents", "metadatas", "distances"],
                )
                ids = (raw.get("ids") or [[]])[0]
                docs = (raw.get("documents") or [[]])[0]
                metas = (raw.get("metadatas") or [[]])[0]
                dists = (raw.get("distances") or [[]])[0]
                for rec_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
                    sim = max(0.0, min(0.99, 1.0 - float(dist)))
                    results.append(
                        {
                            "id": rec_id.split("::", 1)[-1],
                            "kind": meta.get("kind", "chunk"),
                            "title": meta.get("title", ""),
                            "display_text": doc_text,
                            "source_file": meta.get("source_file", "Unknown"),
                            "course": meta.get("course", ""),
                            "language": meta.get("language", "en"),
                            "vector_similarity": round(sim, 3),
                        }
                    )
            except Exception:
                results = []

        if not results:
            scored: List[Tuple[float, Dict[str, Any]]] = []
            for rec in self._in_memory_records:
                emb = rec["embedding"]
                if len(emb) != len(query_vec):
                    continue
                dot = sum(a * b for a, b in zip(query_vec, emb))
                scored.append((max(0.0, min(0.99, dot)), rec))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            for sim, rec in scored[:n_fetch]:
                results.append(
                    {
                        "id": rec["id"].split("::", 1)[-1],
                        "kind": rec["kind"],
                        "title": rec["title"],
                        "display_text": rec["display_text"],
                        "source_file": rec["source_file"],
                        "course": rec["course"],
                        "language": rec["language"],
                        "vector_similarity": round(sim, 3),
                    }
                )

        # Hybrid rerank: combine ChromaDB cosine similarity + distinctive bilingual token overlap + Q&A preference
        # Filter out stopwords & generic campus words so Arabic filler ("إيه", "في", "جامعة") never outranks real topics.
        raw_q_tokens = set(tokenize_bilingual(question))
        q_tokens = _extract_topic_tokens(question) or (raw_q_tokens - _STOPWORDS - _GENERIC_TOKENS) or raw_q_tokens
        seen_keys = {(r["kind"], r["id"]) for r in results}
        if q_tokens:
            lex_candidates: List[Tuple[float, Dict[str, Any]]] = []
            for qa in qa_pairs:
                if ("qa", qa["id"]) in seen_keys:
                    continue
                toks = set(tokenize_bilingual(f"{qa.get('question', '')} {qa.get('answer', '')}"))
                stems = {_stem_token(t) for t in toks}
                ov = len({t for t in q_tokens if _topic_in_ctx(t, toks, stems)}) / len(q_tokens)
                if ov >= 0.35:
                    lex_candidates.append(
                        (
                            ov + 0.05,
                            {
                                "id": qa["id"],
                                "kind": "qa",
                                "title": qa.get("question", ""),
                                "display_text": qa.get("answer", ""),
                                "source_file": qa.get("source_file", "Unknown"),
                                "course": qa.get("course", ""),
                                "language": qa.get("language", "en"),
                                "vector_similarity": round(min(0.88, 0.55 + ov * 0.35), 3),
                            },
                        )
                    )
            for chk in chunks:
                if ("chunk", chk["id"]) in seen_keys:
                    continue
                toks = set(tokenize_bilingual(f"{chk.get('heading', '')} {chk.get('text', '')}"))
                stems = {_stem_token(t) for t in toks}
                ov = len({t for t in q_tokens if _topic_in_ctx(t, toks, stems)}) / len(q_tokens)
                if ov >= 0.35:
                    lex_candidates.append(
                        (
                            ov,
                            {
                                "id": chk["id"],
                                "kind": "chunk",
                                "title": chk.get("heading", ""),
                                "display_text": chk.get("text", ""),
                                "source_file": chk.get("source_file", "Unknown"),
                                "course": chk.get("course", ""),
                                "language": chk.get("language", "en"),
                                "vector_similarity": round(min(0.85, 0.52 + ov * 0.33), 3),
                            },
                        )
                    )
            lex_candidates.sort(key=lambda pair: pair[0], reverse=True)
            for _, cand in lex_candidates[:6]:
                results.append(cand)

        for item in results:
            item_tokens = set(tokenize_bilingual(f"{item['title']} {item['display_text']}"))
            item_stems = {_stem_token(t) for t in item_tokens}
            overlap = (
                len({t for t in q_tokens if _topic_in_ctx(t, item_tokens, item_stems)}) / max(1, len(q_tokens))
                if q_tokens
                else 0.0
            )
            qa_boost = 0.06 if item["kind"] == "qa" else 0.0
            combined = min(0.99, item["vector_similarity"] * 0.72 + overlap * 0.28 + qa_boost)
            item["token_overlap"] = round(overlap, 3)
            item["confidence"] = round(combined, 2)

        results.sort(key=lambda r: r["confidence"], reverse=True)
        return results[:top_k], self.status

    def generate_augmented_answer(
        self,
        question: str,
        retrieved: List[Dict[str, Any]],
        use_ollama: bool = False,
        ollama_model: str = "",
        on_piece: Optional[Callable[[str], None]] = None,
    ) -> Tuple[str, str]:
        """Generate context-aware answer from retrieved vector chunks via Ollama LLM or grounded synthesis."""
        if not retrieved:
            return "NOT_IN_RECORDS", "not_found"

        # Anti-hallucination retrieval relevance gate: reject out-of-scope questions before LLM generation
        top_item = retrieved[0]
        top_sim = float(top_item.get("vector_similarity", 0.0))
        top_overlap = float(top_item.get("token_overlap", 0.0))
        top_conf = float(top_item.get("confidence", 0.0))
        if top_conf < 0.42 or (top_overlap < 0.15 and top_sim < 0.66):
            return "NOT_IN_RECORDS", "not_found"

        # Speed: the GTX 1050 / Pi reads ~400 context tokens per second, so only the sentences
        # of each retrieved passage that share words with the question are sent (in order).
        context_blocks = "\n\n".join(
            f"[Source {i}: {item['source_file']} · {item['title']}]\n{_focus_passage(item['display_text'], question)}"
            for i, item in enumerate(retrieved, start=1)
        )

        # Topic-word coverage gate: reject questions whose distinctive topic words never appear in
        # the retrieved MSA guides (e.g. "student housing", "dorms", "swimming pool", "WiFi password",
        # "spring semester start"), even when generic campus words ("MSA", "students") overlap.
        ctx_key = set(tokenize_bilingual(context_blocks))
        ctx_stems = {_stem_token(t) for t in ctx_key}
        q_is_ar = bool(re.search(r"[\u0621-\u064A]", question))
        ctx_has_same_script = bool(re.search(r"[\u0621-\u064A]", context_blocks)) if q_is_ar else bool(re.search(r"[A-Za-z]", context_blocks))
        topic_toks = _extract_topic_tokens(question)
        topic_cov = 1.0
        if topic_toks and ctx_has_same_script:
            matched_topics = {t for t in topic_toks if _topic_in_ctx(t, ctx_key, ctx_stems)}
            topic_cov = len(matched_topics) / len(topic_toks)
            if len(matched_topics) == 0 or (len(topic_toks) >= 2 and topic_cov < 0.34):
                return "NOT_IN_RECORDS", "not_found"

        # Try local Ollama LLM generation via /api/chat (proper instruct chat template)
        if use_ollama:
            is_ar_q = q_is_ar
            # Prefer multilingual qwen2.5 for Arabic queries when no specific model was forced
            preferred_llm = "qwen2.5" if (is_ar_q and not ollama_model) else ollama_model
            resolved_model = resolve_ollama_model(preferred_llm, is_embed=False)
            if resolved_model:
                system_msg = (
                    "أنت المساعد الجامعي الذكي لجامعة MSA في مدينة 6 أكتوبر. أجب باللغة العربية فقط في جملة إلى ثلاث جمل كاملة ومفيدة بدقة اعتماداً حصراً على السياق المسترجع أدناه، "
                    "ولا تستخدم أي معلومات عامة من خارج السياق، ولا تخمّن إجابة بنعم أو لا إلا إذا كانت مذكورة صراحةً في السياق. "
                    "إذا كان السؤال عن موضوع غير مذكور صراحةً في السياق (مثل السكن الجامعي أو حمام السباحة أو باسورد الواي فاي أو أسماء العمداء أو مواعيد بداية الترم أو الرياضة أو الأخبار)، "
                    "أو لم يحتوِ السياق على الإجابة، أجب بالكلمة التالية فقط: NOT_IN_RECORDS"
                    if is_ar_q
                    else "You are the offline MSA University Campus Assistant in 6th of October City, Egypt. "
                    "Answer in English in one to three complete, helpful sentences (or a short list), using ONLY facts explicitly stated in the Retrieved Context below. "
                    "Never guess Yes or No, and never invent dates, names, or facilities that are not explicitly written in the Retrieved Context. "
                    "If the question asks about anything not explicitly answered in the context (such as student housing/dorms, swimming pool, Wi-Fi password, dean names, semester start dates, sports, or general trivia), "
                    "reply ONLY with the exact token: NOT_IN_RECORDS"
                )
                user_msg = (
                    f"السياق المسترجع:\n{context_blocks}\n\nسؤال الطالب: {question}\nالإجابة:"
                    if is_ar_q
                    else f"Retrieved Context:\n{context_blocks}\n\nStudent Question: {question}\nAnswer:"
                )
                chat_payload = {
                    "model": resolved_model,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    "stream": False,
                    "keep_alive": "60m",
                    "options": {"temperature": 0.1, "seed": 7, "num_predict": 200, "num_ctx": 2048},
                }
                try:
                    if on_piece is not None:
                        text, stopped = _stream_checked_sentences(
                            resolved_model, chat_payload, question, context_blocks, is_ar_q, on_piece
                        )
                        if stopped:
                            return "NOT_IN_RECORDS", "not_found"
                        resp_ok = True
                    else:
                        resp = requests.post(f"{OLLAMA_URL}/api/chat", json=chat_payload, timeout=60)
                        resp_ok = resp.status_code == 200
                        text = ((resp.json().get("message") or {}).get("content") or "").strip() if resp_ok else ""
                    if resp_ok:
                        if "NOT_IN_RECORDS" in text.upper() or re.search(
                            r"(not mentioned in the (?:provided )?context|cannot find (?:this|that) information|no information (?:available|provided) in the context|لا توجد معلومات|غير مذكور في السياق)",
                            text,
                            re.IGNORECASE,
                        ):
                            return "NOT_IN_RECORDS", "not_found"
                        ans_toks = {t for t in tokenize_bilingual(text) if len(t) > 2}
                        if not _is_grounded(text, question, context_blocks):
                            # If the small LLM mangled a number/detail on a direct same-language Q&A match
                            # (e.g. converting "50 acres" into an invented square-meter figure), return the
                            # verified official Q&A text directly instead of losing a real guide answer.
                            if (
                                top_item.get("kind") == "qa"
                                and top_conf >= 0.85
                                and topic_cov >= 0.67
                                and (top_item.get("language") == ("ar" if is_ar_q else "en"))
                            ):
                                return top_item["display_text"], "chromadb_vector_rag"
                            return "NOT_IN_RECORDS", "not_found"
                        # Context-grounded entailment check when topic coverage is partial, answer starts
                        # with Yes/No, or question/answer lexical overlap is low.
                        q_toks = {t for t in tokenize_bilingual(question) if len(t) > 2} - _GENERIC_TOKENS
                        if on_piece is None:
                            low_overlap = bool(q_toks and ans_toks and len(q_toks & ans_toks) / len(q_toks) < 0.34)
                            if low_overlap or (topic_toks and topic_cov < 1.0) or bool(_POLARITY_START_RE.match(text)):
                                if not _llm_confirms_relevance(resolved_model, question, text, context_blocks=context_blocks):
                                    return "NOT_IN_RECORDS", "not_found"
                        has_ar_out = bool(re.search(r"[\u0621-\u064A]", text))
                        if text and (is_ar_q == has_ar_out or (not is_ar_q and not has_ar_out)):
                            return text, f"chromadb_rag+ollama:{resolved_model}"
                        return "NOT_IN_RECORDS", "not_found"
                except Exception:
                    pass

        # Grounded extractive RAG synthesis directly from top ChromaDB chunks
        # When Ollama is unavailable, require strong topic coverage so unrelated chunks are never dumped.
        if topic_toks and ctx_has_same_script and topic_cov < 0.5:
            return "NOT_IN_RECORDS", "not_found"
        primary = retrieved[0]["display_text"]
        answer = primary
        if len(retrieved) > 1:
            second = retrieved[1]
            if (
                second["confidence"] >= retrieved[0]["confidence"] * 0.80
                and second["display_text"] not in primary
                and primary not in second["display_text"]
                and len(primary) + len(second["display_text"]) < 1200
            ):
                answer = f"{primary}\n\n{second['display_text']}"

        gen_mode = "chromadb_vector_rag" if self._chroma_available else "local_vector_rag"
        return answer, gen_mode
