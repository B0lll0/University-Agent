"""Re-process one knowledge file into data/dataset_store.json and rebuild the vector index.

Usage:  python scripts/refresh_knowledge_file.py MSA_Rooms_and_Locations_Guide.md
Stop the Flask app first (ChromaDB is opened by one process at a time).
"""

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.dataset_builder import chunk_sections, extract_qa_pairs, get_sample_documents  # noqa: E402
from backend.parsers import detect_language, parse_uploaded_file  # noqa: E402
from backend.rag_engine import EdgeRAGEngine  # noqa: E402

name = sys.argv[1]
store_path = ROOT / "data" / "dataset_store.json"
shutil.copy2(store_path, store_path.with_suffix(".before-refresh.json"))
store = json.loads(store_path.read_text(encoding="utf-8"))

doc = next(d for d in get_sample_documents() if d["filename"] == name)
sections = parse_uploaded_file(doc["filename"], doc["content"])
chunks = chunk_sections(sections, source_file=name, course_name=doc["course"], department=doc["department"])
qa_pairs, _ = extract_qa_pairs(chunks, use_ollama=False)

old_c = sum(1 for c in store["chunks"] if c.get("source_file") == name)
old_q = sum(1 for q in store["qa_pairs"] if q.get("source_file") == name)
store["chunks"] = [c for c in store["chunks"] if c.get("source_file") != name] + chunks
store["qa_pairs"] = [q for q in store["qa_pairs"] if q.get("source_file") != name] + qa_pairs
for src in store.get("sources", []):
    if src.get("filename") == name:
        src.update(
            chunks_count=len(chunks),
            qa_count=len(qa_pairs),
            language=detect_language(" ".join(c["text"] for c in chunks)),
            uploaded_at=datetime.now(timezone.utc).isoformat(),
        )
store["updated_at"] = datetime.now(timezone.utc).isoformat()
store_path.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"{name}: chunks {old_c} -> {len(chunks)}, Q&A {old_q} -> {len(qa_pairs)}")

engine = EdgeRAGEngine(ROOT / "data" / "chroma_db")
print(engine.rebuild_index(store["chunks"], store["qa_pairs"]))
