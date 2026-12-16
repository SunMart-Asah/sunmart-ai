"""Gemini embedding client and Supabase pgvector similarity search for RAG."""
from __future__ import annotations

import os
from typing import Any

import httpx
from google.genai import errors, types

from sunmart_agent.llm.gemini import genai_session
from sunmart_api.services.supabase_client import (
    SupabaseConfigError,
    http_error_detail,
    supabase_headers,
    supabase_settings,
)

EMBEDDING_DIM = 768


class RAGError(RuntimeError):
    """Raised when embedding generation or pgvector retrieval fails."""


def vector_literal(values: list[float]) -> str:
    """Format float embedding into PostgREST-compatible pgvector text literal."""
    return "[" + ",".join(f"{float(v):.6f}" for v in values) + "]"


def embed_text(
    text: str,
    task_type: str = "RETRIEVAL_QUERY",
    client: httpx.Client | None = None,
) -> list[float]:
    """Generate a 768-dim embedding via `google-genai` (`gemini-embedding-001`)."""
    model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip().removeprefix("models/") or "gemini-embedding-001"
    try:
        with genai_session(
            RAGError,
            timeout=20.0,
            client=client,
            missing_key_msg="LLM_API_KEY belum dikonfigurasi untuk membuat embedding RAG",
        ) as sdk:
            resp = sdk.models.embed_content(
                model=model,
                contents=text,
                config=types.EmbedContentConfig(
                    output_dimensionality=EMBEDDING_DIM,
                    task_type=task_type,
                ),
            )
        if not resp.embeddings or not resp.embeddings[0].values:
            raise RAGError("Gemini API tidak mengembalikan vektor embedding")
        return [float(v) for v in resp.embeddings[0].values]
    except errors.APIError as exc:
        raise RAGError(f"Gagal membuat embedding Gemini: HTTP {exc.code} {exc.message or exc}") from exc
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        detail = http_error_detail(exc) if isinstance(exc, httpx.HTTPError) else str(exc)
        raise RAGError(f"Gagal membuat embedding Gemini: {detail}") from exc


def search_knowledge(
    query: str,
    top_k: int = 4,
    match_threshold: float = 0.35,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Embed query and retrieve top-k knowledge chunks via Supabase pgvector RPC."""
    url, key = supabase_settings()
    if not url or not key:
        raise SupabaseConfigError("SUPABASE_URL dan SUPABASE_SERVICE_ROLE_KEY belum dikonfigurasi")

    query_vec = embed_text(query, task_type="RETRIEVAL_QUERY", client=client)
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        resp = http.post(
            f"{url}/rest/v1/rpc/match_knowledge",
            headers=supabase_headers(key),
            json={
                "query_embedding": vector_literal(query_vec),
                "match_count": top_k,
                "match_threshold": match_threshold,
            },
        )
        resp.raise_for_status()
        chunks: list[dict[str, Any]] = resp.json()
        return {
            "query": query,
            "total": len(chunks),
            "matches": [
                {
                    "source": c["source_file"],
                    "section": c["section_title"],
                    "similarity": round(float(c["similarity"]), 3),
                    "content": c["content"],
                }
                for c in chunks
            ],
        }
    except httpx.HTTPError as exc:
        raise RAGError(f"Gagal mencari panduan di Supabase pgvector: {http_error_detail(exc)}") from exc
    finally:
        if owns_client:
            http.close()
