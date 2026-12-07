"""Flask server for the Offline Edge AI Campus Assistant Dataset Portal."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

# Ensure local Ollama/ChromaDB loopback calls never route through system HTTP proxies
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)

from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from werkzeug.utils import secure_filename

from backend.dataset_builder import (
    build_chromadb_payload,
    build_from_sample_documents,
    check_chroma_status,
    check_ollama_status,
    chunk_sections,
    estimate_tokens,
    export_bundle_zip_bytes,
    export_csv_bytes,
    export_jsonl_bytes,
    extract_qa_pairs,
    ingest_into_local_chroma,
    query_local_rag,
    stream_local_rag,
)
from backend.parsers import ALLOWED_EXTENSIONS, clean_text, detect_language, parse_uploaded_file
from backend.rag_engine import EdgeRAGEngine, warmup_ollama
from backend.stt_engine import (
    get_local_mic_status,
    get_stt_capabilities,
    preload_whisper_model,
    start_local_mic_recording,
    stop_local_mic_recording,
    transcribe_audio_bytes,
)
from backend.tts_engine import get_tts_capabilities, preload_piper_voices, synthesize_wav

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STORE_PATH = DATA_DIR / "dataset_store.json"
CHROMA_DIR = DATA_DIR / "chroma_db"
INGEST_SCRIPT_PATH = BASE_DIR / "scripts" / "ingest_chromadb.py"

MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MB per file

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
app.config["JSON_AS_ASCII"] = False
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

ASSET_VERSION = str(int(datetime.now(timezone.utc).timestamp()))
RAG_ENGINE = EdgeRAGEngine(CHROMA_DIR)
ESP32_NODES: Dict[str, Dict[str, Any]] = {}


def _record_esp32_node(node_id: str, remote_ip: str, last_question: str, mode: str, latency_ms: float) -> None:
    nid = (node_id or f"esp32-{remote_ip}").strip()[:48]
    entry = ESP32_NODES.get(nid, {"node_id": nid, "queries": 0})
    entry.update(
        {
            "ip": remote_ip,
            "last_seen_utc": datetime.now(timezone.utc).isoformat(),
            "last_question": last_question[:120],
            "last_mode": mode,
            "last_latency_ms": round(latency_ms, 1),
            "queries": int(entry.get("queries", 0)) + 1,
        }
    )
    ESP32_NODES[nid] = entry


def _background_warmup() -> None:
    """Warm-load Qwen 2.5 1.5B, nomic-embed-text, Piper TTS, and Whisper STT in background."""
    try:
        preload_piper_voices()
    except Exception:
        pass
    try:
        preload_whisper_model()
    except Exception:
        pass
    try:
        warmup_ollama()
    except Exception:
        pass


threading.Thread(target=_background_warmup, daemon=True).start()


@app.after_request
def _no_cache_headers(response: Response) -> Response:
    if request.path.startswith("/static/") or request.path in {"/", "/kiosk", "/edge"}:
        response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


def _empty_store() -> Dict[str, Any]:
    return {
        "sources": [],
        "chunks": [],
        "qa_pairs": [],
        "updated_at": None,
    }


def load_store(auto_seed: bool = True) -> Dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not STORE_PATH.exists():
        if auto_seed:
            chunks, qa_pairs, sources = build_from_sample_documents(chunk_size=768, chunk_overlap=96)
            seeded = {"sources": sources, "chunks": chunks, "qa_pairs": qa_pairs}
            save_store(seeded)
            return seeded
        return _empty_store()
    try:
        return json.loads(STORE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return _empty_store()


def save_store(store: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    store["updated_at"] = datetime.now(timezone.utc).isoformat()
    STORE_PATH.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
    RAG_ENGINE.rebuild_index(store.get("chunks", []), store.get("qa_pairs", []))


def _safe_filename(original_name: str) -> str:
    """Preserve Arabic filenames while stripping path traversal characters."""
    name = Path(original_name).name.strip()
    name = name.replace("/", "_").replace("\\", "_").replace("..", "")
    if not name or name.startswith("."):
        return secure_filename(original_name) or "uploaded_document.txt"
    return name


def _compute_stats(store: Dict[str, Any]) -> Dict[str, Any]:
    chunks = store.get("chunks", [])
    qa_pairs = store.get("qa_pairs", [])
    sources = store.get("sources", [])
    ar_chunks = sum(1 for c in chunks if c.get("language") in {"ar", "bilingual"})
    en_chunks = sum(1 for c in chunks if c.get("language") in {"en", "bilingual"})
    total_tokens = sum(int(c.get("token_estimate", 0)) for c in chunks)
    return {
        "sources_count": len(sources),
        "chunks_count": len(chunks),
        "qa_count": len(qa_pairs),
        "total_tokens": total_tokens,
        "arabic_chunks": ar_chunks,
        "english_chunks": en_chunks,
        "updated_at": store.get("updated_at"),
    }


@app.route("/")
def index() -> str:
    return render_template("index.html", asset_v=ASSET_VERSION)


@app.route("/edge")
@app.route("/kiosk")
def edge_kiosk_page() -> str:
    return render_template("edge.html", asset_v=ASSET_VERSION)


@app.route("/privacy")
def privacy_page() -> str:
    return render_template("legal.html", page_kind="privacy")


@app.route("/terms")
def terms_page() -> str:
    return render_template("legal.html", page_kind="terms")


@app.errorhandler(404)
def not_found(_err: Any) -> tuple[str, int]:
    return render_template("404.html"), 404


@app.route("/api/health", methods=["GET"])
def api_health() -> Response:
    store = load_store()
    if RAG_ENGINE.status["indexed_vectors"] != len(store.get("chunks", [])) + len(store.get("qa_pairs", [])):
        RAG_ENGINE.rebuild_index(store.get("chunks", []), store.get("qa_pairs", []))
    return jsonify(
        {
            "status": "ok",
            "offline_ready": True,
            "ollama": check_ollama_status(),
            "chromadb": check_chroma_status(),
            "rag": RAG_ENGINE.status,
            "tts": get_tts_capabilities(),
            "stt": get_stt_capabilities(),
            "stats": _compute_stats(store),
        }
    )


@app.route("/api/tts", methods=["POST"])
def api_tts() -> Response | tuple[Response, int]:
    body = request.get_json(silent=True) or {}
    text = clean_text(str(body.get("text", "")))
    if not text:
        return jsonify({"error": "No text provided for speech synthesis."}), 400
    lang = str(body.get("lang", "")).strip() or detect_language(text)
    try:
        rate = float(body.get("rate", 1.0))
    except (TypeError, ValueError):
        rate = 1.0
    wav_bytes = synthesize_wav(text, lang=lang, rate=rate)
    if not wav_bytes:
        return jsonify({"error": "Offline server TTS is unavailable for this voice. Browser speech synthesis will be used instead."}), 503
    return Response(wav_bytes, mimetype="audio/wav")


@app.route("/api/stt", methods=["POST"])
def api_stt() -> tuple[Response, int]:
    """Transcribe microphone audio (WebM/WAV/OGG) into Arabic or English text 100% offline via faster-whisper."""
    lang = clean_text(str(request.form.get("lang", "auto"))) or "auto"
    audio_file = request.files.get("audio")
    if audio_file is not None:
        audio_bytes = audio_file.read()
        filename = audio_file.filename or "recording.webm"
    else:
        audio_bytes = request.get_data() or b""
        filename = "recording.webm"
    result = transcribe_audio_bytes(audio_bytes, filename=filename, lang_hint=lang)
    return jsonify(result), (200 if result.get("ok") else 400)


@app.route("/api/stt/mic/start", methods=["POST"])
def api_stt_mic_start() -> tuple[Response, int]:
    """Start local kiosk/PC microphone capture (direct Realtek / Raspberry Pi USB mic)."""
    res = start_local_mic_recording()
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/stt/mic/status", methods=["GET"])
def api_stt_mic_status() -> Response:
    """Poll live local microphone recording status and silence auto-stop trigger."""
    return jsonify(get_local_mic_status())


@app.route("/api/stt/mic/stop", methods=["POST"])
def api_stt_mic_stop() -> tuple[Response, int]:
    """Stop local kiosk/PC microphone capture and transcribe offline with faster-whisper."""
    body = request.get_json(silent=True) or {}
    lang = clean_text(str(body.get("lang", "auto"))) or "auto"
    res = stop_local_mic_recording(lang_hint=lang)
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/dataset", methods=["GET"])
def api_get_dataset() -> Response:
    store = load_store()
    return jsonify(
        {
            "sources": store.get("sources", []),
            "chunks": store.get("chunks", []),
            "qa_pairs": store.get("qa_pairs", []),
            "stats": _compute_stats(store),
        }
    )


@app.route("/api/upload", methods=["POST"])
def api_upload() -> tuple[Response, int]:
    files = request.files.getlist("files")
    if not files or all(not f.filename for f in files):
        return jsonify({"error": "No files selected. Choose at least one course or faculty document."}), 400

    course_name = clean_text(request.form.get("course_name", "")) or "General Faculty Course"
    department = clean_text(request.form.get("department", "")) or "Academic Affairs"
    try:
        chunk_size = int(request.form.get("chunk_size", 512))
        chunk_overlap = int(request.form.get("chunk_overlap", 96))
    except ValueError:
        chunk_size, chunk_overlap = 512, 96

    use_ollama = request.form.get("use_ollama", "false").lower() == "true"
    ollama_model = clean_text(request.form.get("ollama_model", "phi3:mini")) or "phi3:mini"

    store = load_store()
    existing_chunk_ids = {c["id"] for c in store["chunks"]}
    existing_qa_ids = {q["id"] for q in store["qa_pairs"]}

    added_chunks = 0
    added_qa = 0
    processed_files = []
    errors = []
    engine_used = "offline_heuristic"

    for file_storage in files:
        if not file_storage.filename:
            continue
        filename = _safe_filename(file_storage.filename)
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            errors.append(f"{filename} skipped. Supported formats are PDF, DOCX, PPTX, TXT, MD, CSV, and JSON.")
            continue

        raw = file_storage.read()
        if len(raw) > MAX_FILE_BYTES:
            errors.append(f"{filename} skipped. The file exceeds the 20 MB limit.")
            continue
        if not raw.strip():
            errors.append(f"{filename} skipped. The file is empty.")
            continue

        try:
            sections = parse_uploaded_file(filename, raw)
            if not sections:
                errors.append(f"{filename} produced no readable text. Check if the PDF contains scanned images only.")
                continue

            chunks = chunk_sections(
                sections,
                source_file=filename,
                course_name=course_name,
                department=department,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            qa_pairs, engine_used = extract_qa_pairs(chunks, use_ollama=use_ollama, ollama_model=ollama_model)

            new_chunks = [c for c in chunks if c["id"] not in existing_chunk_ids]
            new_qa = [q for q in qa_pairs if q["id"] not in existing_qa_ids]
            for c in new_chunks:
                existing_chunk_ids.add(c["id"])
            for q in new_qa:
                existing_qa_ids.add(q["id"])

            store["chunks"].extend(new_chunks)
            store["qa_pairs"].extend(new_qa)
            added_chunks += len(new_chunks)
            added_qa += len(new_qa)

            source_entry = {
                "filename": filename,
                "course": course_name,
                "department": department,
                "chunks_count": len(chunks),
                "qa_count": len(qa_pairs),
                "language": detect_language(" ".join(c["text"] for c in chunks)),
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            }
            store["sources"] = [s for s in store["sources"] if s["filename"] != filename]
            store["sources"].append(source_entry)
            processed_files.append(filename)
        except Exception as exc:
            errors.append(f"{filename} failed to parse. {exc}")

    if not processed_files and errors:
        return jsonify({"error": " ".join(errors)}), 400

    save_store(store)
    return (
        jsonify(
            {
                "message": f"Processed {len(processed_files)} file(s). Gathered {added_chunks} RAG chunks and {added_qa} Q&A pairs.",
                "engine": engine_used,
                "warnings": errors,
                "sources": store["sources"],
                "chunks": store["chunks"],
                "qa_pairs": store["qa_pairs"],
                "stats": _compute_stats(store),
            }
        ),
        200,
    )


@app.route("/api/load-sample", methods=["POST"])
def api_load_sample() -> Response:
    body = request.get_json(silent=True) or {}
    chunk_size = int(body.get("chunk_size", 512))
    chunk_overlap = int(body.get("chunk_overlap", 96))

    chunks, qa_pairs, sources = build_from_sample_documents(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    store = {
        "sources": sources,
        "chunks": chunks,
        "qa_pairs": qa_pairs,
    }
    save_store(store)
    return jsonify(
        {
            "message": f"Loaded {len(sources)} MSA University bilingual files with {len(chunks)} chunks and {len(qa_pairs)} Q&A pairs.",
            "sources": store["sources"],
            "chunks": store["chunks"],
            "qa_pairs": store["qa_pairs"],
            "stats": _compute_stats(store),
        }
    )


@app.route("/api/chunks/<chunk_id>", methods=["PATCH", "DELETE"])
def api_manage_chunk(chunk_id: str) -> tuple[Response, int]:
    store = load_store()
    if request.method == "DELETE":
        before = len(store["chunks"])
        store["chunks"] = [c for c in store["chunks"] if c["id"] != chunk_id]
        if len(store["chunks"]) == before:
            return jsonify({"error": "Chunk not found."}), 404
        save_store(store)
        return jsonify({"message": "Chunk removed from dataset.", "stats": _compute_stats(store)}), 200

    body = request.get_json(silent=True) or {}
    new_text = clean_text(str(body.get("text", "")))
    new_heading = clean_text(str(body.get("heading", "")))
    if not new_text:
        return jsonify({"error": "Chunk text cannot be empty."}), 400

    for chunk in store["chunks"]:
        if chunk["id"] == chunk_id:
            chunk["text"] = new_text
            if new_heading:
                chunk["heading"] = new_heading
            chunk["char_count"] = len(new_text)
            chunk["token_estimate"] = estimate_tokens(new_text)
            chunk["language"] = detect_language(new_text)
            save_store(store)
            return jsonify({"message": "Chunk updated.", "chunk": chunk, "stats": _compute_stats(store)}), 200
    return jsonify({"error": "Chunk not found."}), 404


@app.route("/api/qa", methods=["POST"])
def api_add_qa() -> tuple[Response, int]:
    body = request.get_json(silent=True) or {}
    question = clean_text(str(body.get("question", "")))
    answer = clean_text(str(body.get("answer", "")))
    course = clean_text(str(body.get("course", ""))) or "Manual Entry"
    department = clean_text(str(body.get("department", ""))) or "Student Affairs"
    topic = clean_text(str(body.get("topic", ""))) or "Faculty FAQ"

    if len(question) < 4 or len(answer) < 4:
        return jsonify({"error": "Enter both a question and a grounded answer."}), 400

    store = load_store()
    qa_id = f"qa_manual_{int(datetime.now(timezone.utc).timestamp() * 1000)}"
    record = {
        "id": qa_id,
        "question": question,
        "answer": answer,
        "topic": topic,
        "source_file": "Manual Entry",
        "chunk_id": "manual",
        "course": course,
        "department": department,
        "language": detect_language(f"{question} {answer}"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    store["qa_pairs"].insert(0, record)
    save_store(store)
    return jsonify({"message": "Q&A pair added to dataset.", "qa": record, "stats": _compute_stats(store)}), 201


@app.route("/api/qa/<qa_id>", methods=["PATCH", "DELETE"])
def api_manage_qa(qa_id: str) -> tuple[Response, int]:
    store = load_store()
    if request.method == "DELETE":
        before = len(store["qa_pairs"])
        store["qa_pairs"] = [q for q in store["qa_pairs"] if q["id"] != qa_id]
        if len(store["qa_pairs"]) == before:
            return jsonify({"error": "Q&A pair not found."}), 404
        save_store(store)
        return jsonify({"message": "Q&A pair removed.", "stats": _compute_stats(store)}), 200

    body = request.get_json(silent=True) or {}
    question = clean_text(str(body.get("question", "")))
    answer = clean_text(str(body.get("answer", "")))
    if not question or not answer:
        return jsonify({"error": "Both question and answer are required."}), 400

    for item in store["qa_pairs"]:
        if item["id"] == qa_id:
            item["question"] = question
            item["answer"] = answer
            item["language"] = detect_language(f"{question} {answer}")
            save_store(store)
            return jsonify({"message": "Q&A pair updated.", "qa": item, "stats": _compute_stats(store)}), 200
    return jsonify({"error": "Q&A pair not found."}), 404


@app.route("/api/dataset/clear", methods=["DELETE"])
def api_clear_dataset() -> Response:
    store = _empty_store()
    save_store(store)
    return jsonify({"message": "Dataset workspace cleared.", "stats": _compute_stats(store)})


@app.route("/api/export/<fmt>", methods=["GET"])
def api_export(fmt: str) -> Response:
    store = load_store()
    chunks = store.get("chunks", [])
    qa_pairs = store.get("qa_pairs", [])

    if fmt == "chromadb_json":
        data = json.dumps(build_chromadb_payload(chunks), ensure_ascii=False, indent=2).encode("utf-8")
        return Response(
            data,
            mimetype="application/json; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=rag_chunks_chromadb.json"},
        )
    if fmt == "jsonl":
        data = export_jsonl_bytes(qa_pairs)
        return Response(
            data,
            mimetype="application/x-ndjson; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=qa_dataset.jsonl"},
        )
    if fmt == "csv":
        data = export_csv_bytes(chunks, qa_pairs)
        return Response(
            data,
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=campus_dataset.csv"},
        )
    if fmt == "bundle_zip":
        data = export_bundle_zip_bytes(chunks, qa_pairs, INGEST_SCRIPT_PATH)
        return Response(
            data,
            mimetype="application/zip",
            headers={"Content-Disposition": "attachment; filename=campus_assistant_pi_bundle.zip"},
        )
    return jsonify({"error": "Unknown export format."}), 400


@app.route("/api/chroma/ingest", methods=["POST"])
def api_chroma_ingest() -> tuple[Response, int]:
    store = load_store()
    result = ingest_into_local_chroma(store.get("chunks", []), CHROMA_DIR)
    code = 200 if result.get("ok") else 400
    return jsonify(result), code


@app.route("/api/ask", methods=["POST"])
def api_ask() -> tuple[Response, int]:
    body = request.get_json(silent=True) or {}
    question = clean_text(str(body.get("question", "")))
    if not question:
        return jsonify({"error": "Type or speak a student question first."}), 400

    use_ollama = bool(body.get("use_ollama", True))
    ollama_model = clean_text(str(body.get("ollama_model", "")))
    entry_gate = clean_text(str(body.get("entry_gate", "")))
    pending_target = clean_text(str(body.get("pending_target", "")))
    store = load_store()
    result = query_local_rag(
        question=question,
        chunks=store.get("chunks", []),
        qa_pairs=store.get("qa_pairs", []),
        top_k=3,
        use_ollama=use_ollama,
        ollama_model=ollama_model,
        entry_gate=entry_gate,
        pending_target=pending_target,
        rag_engine=RAG_ENGINE,
    )
    return jsonify(result), 200


@app.route("/api/ask-stream", methods=["POST"])
def api_ask_stream() -> Response:
    body = request.get_json(silent=True) or {}
    question = clean_text(str(body.get("question", "")))
    if not question:
        return jsonify({"error": "Type or speak a student question first."}), 400

    use_ollama = bool(body.get("use_ollama", True))
    ollama_model = clean_text(str(body.get("ollama_model", "")))
    entry_gate = clean_text(str(body.get("entry_gate", "")))
    pending_target = clean_text(str(body.get("pending_target", "")))
    store = load_store()

    def _generate():
        for evt in stream_local_rag(
            question=question,
            chunks=store.get("chunks", []),
            qa_pairs=store.get("qa_pairs", []),
            top_k=3,
            use_ollama=use_ollama,
            ollama_model=ollama_model,
            entry_gate=entry_gate,
            pending_target=pending_target,
            rag_engine=RAG_ENGINE,
        ):
            yield json.dumps(evt, ensure_ascii=False) + "\n"

    return Response(
        stream_with_context(_generate()),
        mimetype="application/x-ndjson; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/esp32/nodes", methods=["GET"])
def api_esp32_nodes() -> Response:
    """List connected ESP32-S3 satellite campus kiosk nodes on the local LAN."""
    return jsonify({"count": len(ESP32_NODES), "nodes": list(ESP32_NODES.values())})


@app.route("/api/esp32/ask", methods=["POST"])
def api_esp32_ask() -> tuple[Response, int]:
    """Lightweight JSON endpoint tailored for ESP32-S3 touch/button/MQTT satellite kiosks."""
    t0 = time.perf_counter()
    body = request.get_json(silent=True) or {}
    question = clean_text(str(body.get("question", "")))
    if not question:
        return jsonify({"ok": False, "error": "Missing question"}), 400

    node_id = clean_text(str(body.get("node_id", request.headers.get("X-Node-Id", ""))))
    entry_gate = clean_text(str(body.get("entry_gate", "")))
    store = load_store()
    result = query_local_rag(
        question=question,
        chunks=store.get("chunks", []),
        qa_pairs=store.get("qa_pairs", []),
        top_k=3,
        use_ollama=True,
        ollama_model="qwen2.5:1.5b-instruct-q4_K_M",
        entry_gate=entry_gate,
        rag_engine=RAG_ENGINE,
    )
    answer = result.get("answer") or ""
    ans_lang = detect_language(answer or question)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    _record_esp32_node(node_id, request.remote_addr or "", question, result.get("mode", ""), total_ms)
    return (
        jsonify(
            {
                "ok": True,
                "node_id": node_id or f"esp32-{request.remote_addr}",
                "question": question,
                "answer": answer[:650],
                "lang": "ar" if ans_lang == "ar" else "en",
                "mode": result.get("mode", ""),
                "latency_ms": total_ms,
            }
        ),
        200,
    )


@app.route("/api/esp32/voice", methods=["POST"])
def api_esp32_voice() -> Response | tuple[Response, int]:
    """1-shot ESP32-S3 voice pipeline: Raw 16kHz WAV -> Whisper STT -> ChromaDB+Qwen 2.5 -> Piper WAV."""
    t0 = time.perf_counter()
    lang_hint = clean_text(str(request.args.get("lang", request.headers.get("X-Lang", "en")))) or "en"
    node_id = clean_text(str(request.args.get("node_id", request.headers.get("X-Node-Id", ""))))
    entry_gate = clean_text(str(request.args.get("gate", request.headers.get("X-Entry-Gate", ""))))

    audio_file = request.files.get("audio")
    audio_bytes = audio_file.read() if audio_file is not None else (request.get_data() or b"")
    if len(audio_bytes) < 200:
        return jsonify({"ok": False, "error": "Audio payload too short"}), 400

    stt_res = transcribe_audio_bytes(audio_bytes, filename="esp32.wav", lang_hint=lang_hint)
    if not stt_res.get("ok") or not stt_res.get("text"):
        return jsonify({"ok": False, "stage": "stt", "error": stt_res.get("error", "No speech detected")}), 400

    question = str(stt_res["text"]).strip()
    store = load_store()
    rag_res = query_local_rag(
        question=question,
        chunks=store.get("chunks", []),
        qa_pairs=store.get("qa_pairs", []),
        top_k=3,
        use_ollama=True,
        ollama_model="qwen2.5:1.5b-instruct-q4_K_M",
        entry_gate=entry_gate,
        rag_engine=RAG_ENGINE,
    )
    answer = rag_res.get("answer") or ""
    ans_lang = "ar" if detect_language(answer or question) == "ar" else "en"
    wav_bytes = synthesize_wav(answer, lang=ans_lang, rate=1.0)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    _record_esp32_node(node_id, request.remote_addr or "", question, rag_res.get("mode", ""), total_ms)

    if not wav_bytes:
        return jsonify({"ok": True, "transcript": question, "answer": answer, "lang": ans_lang, "latency_ms": total_ms}), 200

    headers = {
        "X-Jarvis-Lang": ans_lang,
        "X-Jarvis-Mode": str(rag_res.get("mode", "")),
        "X-Jarvis-Latency-Ms": str(total_ms),
        "X-Jarvis-Transcript-B64": base64.b64encode(question.encode("utf-8")).decode("ascii"),
        "X-Jarvis-Answer-B64": base64.b64encode(answer[:500].encode("utf-8")).decode("ascii"),
    }
    return Response(wav_bytes, mimetype="audio/wav", headers=headers)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    host = os.environ.get("JARVIS_HOST", "0.0.0.0")  # Bind LAN so ESP32-S3 satellite nodes connect offline
    app.run(host=host, port=port, debug=False)
