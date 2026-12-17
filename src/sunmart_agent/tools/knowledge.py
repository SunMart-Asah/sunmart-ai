"""Knowledge retrieval tool backed by Supabase pgvector and local corpus fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from sunmart_agent.rag.retriever import RAGError, search_knowledge as rag_search_knowledge
from sunmart_api.services.supabase_client import SupabaseConfigError

KNOWLEDGE_DECLARATION: dict[str, Any] = {
    "name": "search_knowledge",
    "description": (
        "Cari panduan sistem, arti status restock/forecast, arti flags (seperti stock_unreliable), "
        "arti Tier A/B/C, jenis permintaan (smooth/erratic/intermittent/lumpy), dan rumus restock."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {"type": "STRING", "description": "Pertanyaan atau kata kunci panduan yang dicari."},
            "top_k": {"type": "INTEGER", "description": "Jumlah potongan dokumen (1-6)."},
        },
        "required": ["query"],
    },
}


def _local_corpus_fallback(query: str, top_k: int) -> dict[str, Any]:
    corpus_dir = Path(__file__).resolve().parent.parent / "rag" / "corpus"
    terms = [w.lower() for w in query.split() if len(w) > 2]
    scored: list[tuple[int, dict[str, Any]]] = []
    for path in sorted(corpus_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        score = sum(1 for t in terms if t in low)
        if score > 0:
            scored.append((score, {"source": path.name, "section": path.name, "content": text[:800]}))
    scored.sort(key=lambda pair: -pair[0])
    return {
        "query": query,
        "fallback_local_corpus": True,
        "matches": [item for _, item in scored[:top_k]],
    }


def search_knowledge(query: str, top_k: int = 4, client: httpx.Client | None = None) -> dict[str, Any]:
    """Search Sun Mart knowledge base via Supabase pgvector (with local fallback if unconfigured)."""
    safe_k = max(1, min(int(top_k or 4), 6))
    try:
        return rag_search_knowledge(query=query, top_k=safe_k, client=client)
    except (SupabaseConfigError, RAGError):
        local = _local_corpus_fallback(query, safe_k)
        local["note"] = "Menggunakan panduan lokal tersimpan sementara."
        return local
