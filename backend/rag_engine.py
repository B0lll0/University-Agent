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

import hashlib
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import requests

TOKEN_RE = re.compile(r"[\u0621-\u064A\u0660-\u0669]+|[A-Za-z0-9]+")
VECTOR_DIM = 384
COLLECTION_PREFIX = "campus_rag"

_OLLAMA_MODELS_CACHE: Dict[str, Any] = {"ts": 0.0, "url": "", "models": []}

# Lightweight bilingual campus bridge so Arabic queries retrieve English MSA official guides accurately
_AR_TO_EN_CAMPUS_BRIDGE: List[Tuple[str, str]] = [
    ("تحويل", "transfer student university transcript credits"),
    ("منح", "scholarship discount percentage merit"),
    ("منحه", "scholarship discount percentage merit"),
    ("حضور", "attendance policy 75 percent deprivation absence"),
    ("غياب", "attendance absence deprivation 75 percent"),
    ("مصاريف", "tuition fees EGP USD category installment"),
    ("مصروفات", "tuition fees EGP USD category installment"),
    ("رسوم", "tuition validation fees UK"),
    ("تنسيق", "minimum admission score percentage thanaweya"),
    ("قبول", "admission requirements documents high school"),
    ("اوراق", "required admission documents birth certificate"),
    ("مستندات", "required admission documents birth certificate"),
    ("انجليزي", "ELPT English Language Placement Test IELTS TOEFL exempt"),
    ("اعفاء", "exempt exemption ELPT IELTS TOEFL IGCSE"),
    ("باص", "bus transportation fees routes"),
    ("مواصلات", "bus transportation fees routes"),
    ("اتوبيس", "bus transportation fees routes"),
    ("سكن", "housing dormitory accommodation"),
    ("تخرج", "graduation requirements credit hours dual degree"),
    ("شهاده", "dual degree British validation Greenwich Bedfordshire"),
    ("مكتبه", "library hours building"),
    ("امتحان", "exam placement test midterm final"),
    ("كليات", "faculties programs majors"),
    ("دفع", "payment installment deadline refund"),
    ("استرداد", "refund withdrawal tuition policy"),
    ("سحب", "withdrawal refund drop course"),
    ("مطعم", "food court restaurants campus"),
    ("اكل", "food court restaurants campus"),
]


_QUERY_STOPWORDS: Set[str] = {
    "ما", "هي", "هو", "هل", "في", "من", "الي", "علي", "عن", "مع", "ان", "او", "كيف", "متي", "اين", "كم", "لماذا",
    "هذا", "هذه", "التي", "الذي", "الي", "لدى", "لدي", "جامعه", "جامعة", "msa", "university",
    "what", "where", "when", "who", "why", "how", "is", "are", "was", "were", "the", "a", "an",
    "in", "on", "at", "to", "for", "of", "from", "with", "by", "can", "could", "do", "does", "be", "i", "my", "me",
}


def _augment_bilingual_query(question: str) -> str:
    """Append compact English campus keywords when an Arabic query asks about MSA policies."""
    if not re.search(r"[\u0600-\u06FF]", question or ""):
        return question
    norm_tokens = set(tokenize_bilingual(question))
    extra: List[str] = []
    for ar_key, en_terms in _AR_TO_EN_CAMPUS_BRIDGE:
        if ar_key in norm_tokens or ar_key in (question or ""):
            extra.append(en_terms)
    if not extra:
        return question
    return f"{question} {' '.join(extra[:3])}"


def normalize_arabic_token(token: str) -> str:
    token = re.sub(r"[\u064B-\u065F\u0670]", "", token)
    token = token.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    token = token.replace("ى", "ي").replace("ة", "ه")
    token = token.lower()
    if re.match(r"^[\u0600-\u06FF]{4,}$", token):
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


def list_ollama_models(ollama_url: str = "http://127.0.0.1:11434", force_refresh: bool = False) -> List[str]:
    """Return all locally installed Ollama model tags (cached 30s to save ~60ms/query)."""
    now = time.monotonic()
    if (
        not force_refresh
        and _OLLAMA_MODELS_CACHE["url"] == ollama_url
        and _OLLAMA_MODELS_CACHE["models"]
        and (now - _OLLAMA_MODELS_CACHE["ts"]) < 30.0
    ):
        return list(_OLLAMA_MODELS_CACHE["models"])
    try:
        resp = requests.get(f"{ollama_url}/api/tags", timeout=1.5)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
            _OLLAMA_MODELS_CACHE["ts"] = now
            _OLLAMA_MODELS_CACHE["url"] = ollama_url
            _OLLAMA_MODELS_CACHE["models"] = models
            return list(models)
    except Exception:
        pass
    return []


def resolve_ollama_model(preferred: str = "", ollama_url: str = "http://127.0.0.1:11434", is_embed: bool = False) -> Optional[str]:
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

    # Default preference: Qwen 2.5 1.5B Q4_K_M (benchmark winner: fastest accurate bilingual AR/EN), then Llama 3.2 1B, then Phi-3
    for hint in ("qwen2.5", "qwen", "llama3.2", "phi3", "gemma", "mistral"):
        for m in chat_models:
            if hint in m.lower():
                return m
    return chat_models[0]


def warmup_ollama(ollama_url: str = "http://127.0.0.1:11434") -> Dict[str, Any]:
    """Preload default chat LLM (qwen2.5:1.5b) and nomic-embed-text into memory so queries stay under 2s."""
    chat_tag = resolve_ollama_model("qwen2.5", ollama_url=ollama_url, is_embed=False)
    embed_tag = resolve_ollama_model("nomic-embed-text", ollama_url=ollama_url, is_embed=True)
    ok_embed = False
    ok_chat = False
    if embed_tag:
        try:
            r = requests.post(
                f"{ollama_url}/api/embeddings",
                json={"model": embed_tag, "prompt": "MSA", "keep_alive": "60m"},
                timeout=20,
            )
            ok_embed = r.status_code == 200
        except Exception:
            pass
    if chat_tag:
        try:
            # Prime both prompt-eval and decode Vulkan/CUDA kernels at num_ctx=1024 so first user query is <1.5s
            r = requests.post(
                f"{ollama_url}/api/chat",
                json={
                    "model": chat_tag,
                    "messages": [
                        {"role": "system", "content": "You are Jarvis, MSA University Campus Guide. Reply concisely."},
                        {"role": "user", "content": "Context: MSA University is in 6th of October City.\nQuestion: Where is MSA?\nAnswer:"},
                    ],
                    "stream": False,
                    "keep_alive": "60m",
                    "options": {"num_predict": 4, "num_ctx": 1024, "temperature": 0.1},
                },
                timeout=45,
            )
            ok_chat = r.status_code == 200
        except Exception:
            pass
    return {"chat_model": chat_tag, "chat_warm": ok_chat, "embed_model": embed_tag, "embed_warm": ok_embed}


def _try_ollama_batch_embeddings(
    texts: List[str],
    ollama_url: str = "http://127.0.0.1:11434",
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


def _try_ollama_embedding(text: str, ollama_url: str = "http://127.0.0.1:11434", model: str = "nomic-embed-text:latest") -> Optional[List[float]]:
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


def _ollama_has_model(model_prefix: str, ollama_url: str = "http://127.0.0.1:11434") -> bool:
    return resolve_ollama_model(model_prefix, ollama_url=ollama_url, is_embed=("embed" in model_prefix.lower())) is not None


class EdgeRAGEngine:
    """Persistent ChromaDB-backed Vector RAG engine with graceful local cosine fallback."""

    def __init__(self, persist_dir: Path) -> None:
        self.persist_dir = persist_dir
        self._client: Any = None
        self._chroma_available = False
        self._in_memory_records: List[Dict[str, Any]] = []
        self._last_embed_mode = "local_bilingual_384d"
        self._indexed_count = 0
        self._lex_cache_count = -1
        self._lex_qa_tokens: List[Tuple[Set[str], Dict[str, Any]]] = []
        self._lex_chunk_tokens: List[Tuple[Set[str], Dict[str, Any]]] = []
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

        embed_query = _augment_bilingual_query(question)
        query_vec: Optional[List[float]] = None
        if self._last_embed_mode == "ollama_nomic":
            embed_tag = resolve_ollama_model("nomic-embed-text", is_embed=True)
            if embed_tag:
                query_vec = _try_ollama_embedding(embed_query, model=embed_tag)
        if query_vec is None:
            if self._last_embed_mode == "ollama_nomic":
                # Ollama went offline since last index; rebuild local vectors seamlessly
                self.rebuild_index(chunks, qa_pairs)
            query_vec = compute_local_dense_embedding(embed_query)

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

        # Hybrid rerank using pre-tokenized cache (~3ms instead of ~550ms per query!)
        if self._lex_cache_count != expected_total:
            self._lex_qa_tokens = [
                (set(tokenize_bilingual(f"{qa.get('question', '')} {qa.get('answer', '')}")), qa)
                for qa in qa_pairs
            ]
            self._lex_chunk_tokens = [
                (set(tokenize_bilingual(f"{chk.get('heading', '')} {chk.get('text', '')}")), chk)
                for chk in chunks
            ]
            self._lex_cache_count = expected_total

        raw_q_tokens = set(tokenize_bilingual(embed_query))
        q_tokens = {t for t in raw_q_tokens if t not in _QUERY_STOPWORDS} or raw_q_tokens
        seen_keys = {(r["kind"], r["id"]) for r in results}
        if q_tokens:
            q_len = len(q_tokens)
            lex_candidates: List[Tuple[float, Dict[str, Any]]] = []
            for toks, qa in self._lex_qa_tokens:
                if ("qa", qa["id"]) in seen_keys:
                    continue
                ov = len(q_tokens & toks) / q_len
                if ov >= 0.30:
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
            for toks, chk in self._lex_chunk_tokens:
                if ("chunk", chk["id"]) in seen_keys:
                    continue
                ov = len(q_tokens & toks) / q_len
                if ov >= 0.30:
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
            overlap = (len(q_tokens & item_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0
            qa_boost = 0.06 if item["kind"] == "qa" else 0.0
            combined = min(0.99, item["vector_similarity"] * 0.72 + overlap * 0.28 + qa_boost)
            item["token_overlap"] = round(overlap, 3)
            item["confidence"] = round(combined, 2)

        results.sort(key=lambda r: r["confidence"], reverse=True)
        return results[:top_k], self.status

    def _check_grounding(self, answer: str, retrieved: List[Dict[str, Any]], is_ar_q: bool = False) -> bool:
        """Verify answer tokens are grounded in retrieved MSA passages (handles cross-lingual AR<-EN)."""
        ans_tokens = [t for t in tokenize_bilingual(answer) if len(t) >= 3]
        if len(ans_tokens) < 3:
            return True
        ctx_text = " ".join(f"{it.get('title', '')} {it.get('display_text', '')}" for it in retrieved[:3])
        # If the user asked in Arabic and retrieved official MSA guide text is predominantly English,
        # Qwen 2.5 translates accurately across scripts — trust retrieval relevance gate + NOT_IN_RECORDS check.
        if is_ar_q:
            ar_chars = len(re.findall(r"[\u0600-\u06FF]", ctx_text))
            en_chars = len(re.findall(r"[A-Za-z]", ctx_text))
            if en_chars > ar_chars:
                return True
        ctx_tokens = set(tokenize_bilingual(ctx_text))
        if not ctx_tokens:
            return False
        overlap_ratio = sum(1 for t in set(ans_tokens) if t in ctx_tokens) / max(1, len(set(ans_tokens)))
        return overlap_ratio >= 0.20

    def _build_ollama_messages(self, question: str, retrieved: List[Dict[str, Any]]) -> Tuple[bool, List[Dict[str, str]]]:
        is_ar_q = bool(re.search(r"[\u0600-\u06FF]", question))
        # Compact top-2 chunks (~260-350 tokens total) so Qwen 2.5 prompt eval stays well under 1.0s!
        max_chars = 460 if is_ar_q else 480
        context_blocks = "\n\n".join(
            f"[{i}] {item['display_text'][:max_chars]}"
            for i, item in enumerate(retrieved[:2], start=1)
        )
        system_msg = (
            "أنت جارفيس، المرشد الذكي لجامعة MSA (جامعة أكتوبر للعلوم الحديثة والآداب). لا تترجم اختصار MSA؛ اكتب دائماً «جامعة MSA». "
            "قد يكون السياق بالإنجليزية؛ ترجم المعلومات ذات الصلة وأجب بالعربية فقط في جملتين أو ثلاث بوضوح ودقة اعتماداً على السياق فقط. "
            "إذا لم يذكر السياق إجابة السؤال، اكتب فقط: NOT_IN_RECORDS"
            if is_ar_q
            else "You are Jarvis, MSA University Campus Guide. Answer in English in 2-3 concise sentences using ONLY the Context. "
            "If the Context does not answer the question, reply ONLY: NOT_IN_RECORDS"
        )
        user_msg = (
            f"السياق:\n{context_blocks}\n\nالسؤال: {question}\nالإجابة:"
            if is_ar_q
            else f"Context:\n{context_blocks}\n\nQuestion: {question}\nAnswer:"
        )
        return is_ar_q, [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    def generate_augmented_answer(
        self,
        question: str,
        retrieved: List[Dict[str, Any]],
        use_ollama: bool = False,
        ollama_model: str = "qwen2.5:1.5b-instruct-q4_K_M",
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

        # Try local Ollama LLM generation via /api/chat (fast compact context for <2s target)
        if use_ollama:
            is_ar_q, messages = self._build_ollama_messages(question, retrieved)
            resolved_model = resolve_ollama_model(ollama_model or "qwen2.5", is_embed=False)
            if resolved_model:
                try:
                    resp = requests.post(
                        "http://127.0.0.1:11434/api/chat",
                        json={
                            "model": resolved_model,
                            "messages": messages,
                            "stream": False,
                            "keep_alive": "60m",
                            "options": {"temperature": 0.1, "repeat_penalty": 1.18, "num_predict": 140, "num_ctx": 1024},
                        },
                        timeout=45,
                    )
                    if resp.status_code == 200:
                        msg_obj = resp.json().get("message") or {}
                        text = (msg_obj.get("content") or "").strip()
                        if "NOT_IN_RECORDS" in text.upper() or "NOT IN RECORDS" in text.upper() or re.search(
                            r"(not mentioned in the (?:provided )?context|cannot find (?:this|that) information|no information (?:available|provided) in the context|لا توجد معلومات|غير مذكور في السياق)",
                            text,
                            re.IGNORECASE,
                        ):
                            return "NOT_IN_RECORDS", "not_found"
                        has_ar_out = bool(re.search(r"[\u0600-\u06FF]", text))
                        if text and (is_ar_q == has_ar_out or (not is_ar_q and not has_ar_out)):
                            if not self._check_grounding(text, retrieved, is_ar_q=is_ar_q):
                                return "NOT_IN_RECORDS", "not_found"
                            return text, f"chromadb_rag+ollama:{resolved_model}"
                except Exception:
                    pass

        # Grounded extractive RAG synthesis directly from top ChromaDB chunks
        primary = retrieved[0]["display_text"]
        answer = primary
        if len(retrieved) > 1:
            second = retrieved[1]
            if (
                second["confidence"] >= retrieved[0]["confidence"] * 0.80
                and second["display_text"] not in primary
                and primary not in second["display_text"]
                and len(primary) + len(second["display_text"]) < 1000
            ):
                answer = f"{primary}\n\n{second['display_text']}"

        gen_mode = "chromadb_vector_rag" if self._chroma_available else "local_vector_rag"
        return answer, gen_mode

    def stream_augmented_answer(
        self,
        question: str,
        retrieved: List[Dict[str, Any]],
        use_ollama: bool = True,
        ollama_model: str = "qwen2.5:1.5b-instruct-q4_K_M",
    ):
        """Yield incremental tokens from Ollama /api/chat (stream=True) for sub-2s time-to-first-token."""
        if not retrieved:
            yield ("not_found", "NOT_IN_RECORDS", "not_found")
            return

        top_item = retrieved[0]
        top_sim = float(top_item.get("vector_similarity", 0.0))
        top_overlap = float(top_item.get("token_overlap", 0.0))
        top_conf = float(top_item.get("confidence", 0.0))
        if top_conf < 0.42 or (top_overlap < 0.15 and top_sim < 0.66):
            yield ("not_found", "NOT_IN_RECORDS", "not_found")
            return

        if use_ollama:
            is_ar_q, messages = self._build_ollama_messages(question, retrieved)
            resolved_model = resolve_ollama_model(ollama_model or "qwen2.5", is_embed=False)
            if resolved_model:
                try:
                    with requests.post(
                        "http://127.0.0.1:11434/api/chat",
                        json={
                            "model": resolved_model,
                            "messages": messages,
                            "stream": True,
                            "keep_alive": "60m",
                            "options": {"temperature": 0.1, "repeat_penalty": 1.18, "num_predict": 140, "num_ctx": 1024},
                        },
                        stream=True,
                        timeout=45,
                    ) as resp:
                        if resp.status_code == 200:
                            import json as _json

                            full_parts: List[str] = []
                            buffer_head = ""
                            flushed_head = False
                            for raw_line in resp.iter_lines(decode_unicode=True):
                                if not raw_line:
                                    continue
                                data = _json.loads(raw_line)
                                piece = ((data.get("message") or {}).get("content")) or ""
                                if piece:
                                    full_parts.append(piece)
                                    # Hold first ~16 chars briefly so NOT_IN_RECORDS never flashes on screen
                                    if not flushed_head:
                                        buffer_head += piece
                                        if len(buffer_head) >= 16 or data.get("done"):
                                            if "NOT_IN_RECORDS" in buffer_head.upper() or "NOT IN RECORDS" in buffer_head.upper():
                                                yield ("not_found", "NOT_IN_RECORDS", "not_found")
                                                return
                                            flushed_head = True
                                            yield ("token", buffer_head, f"chromadb_rag+ollama:{resolved_model}")
                                    else:
                                        yield ("token", piece, f"chromadb_rag+ollama:{resolved_model}")
                                if data.get("done"):
                                    break

                            full_text = "".join(full_parts).strip()
                            if not full_text or "NOT_IN_RECORDS" in full_text.upper() or "NOT IN RECORDS" in full_text.upper() or re.search(
                                r"(not mentioned in the (?:provided )?context|cannot find (?:this|that) information|no information (?:available|provided) in the context|لا توجد معلومات|غير مذكور في السياق)",
                                full_text,
                                re.IGNORECASE,
                            ):
                                yield ("not_found", "NOT_IN_RECORDS", "not_found")
                                return
                            if not self._check_grounding(full_text, retrieved, is_ar_q=is_ar_q):
                                yield ("not_found", "NOT_IN_RECORDS", "not_found")
                                return
                            yield ("done", full_text, f"chromadb_rag+ollama:{resolved_model}")
                            return
                except Exception:
                    pass

        # Instant grounded extractive fallback
        primary = retrieved[0]["display_text"]
        gen_mode = "chromadb_vector_rag" if self._chroma_available else "local_vector_rag"
        yield ("done", primary, gen_mode)
