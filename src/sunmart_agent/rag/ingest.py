"""Ingest markdown knowledge corpus into Supabase `public.knowledge_chunks`."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from sunmart_agent.rag.retriever import RAGError, embed_text, vector_literal
from sunmart_api.services.forecast import REPO_ROOT
from sunmart_api.services.supabase_client import (
    SupabaseConfigError,
    http_error_detail,
    supabase_headers,
    supabase_settings,
)

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"


def chunk_markdown(source_file: str, text: str, max_chars: int = 750) -> list[dict[str, Any]]:
    """Split markdown text by level-2 headings (##) and paragraph boundaries."""
    lines = text.strip().splitlines()
    doc_title = source_file
    sections: list[tuple[str, list[str]]] = []
    cur_title = ""
    cur_lines: list[str] = []

    for line in lines:
        if line.startswith("# ") and not cur_title and doc_title == source_file:
            doc_title = line[2:].strip()
            continue
        if line.startswith("## "):
            if cur_lines:
                sections.append((cur_title or doc_title, cur_lines))
            cur_title = f"{doc_title} — {line[3:].strip()}"
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_lines:
        sections.append((cur_title or doc_title, cur_lines))

    chunks: list[dict[str, Any]] = []
    chunk_idx = 0
    for sec_title, sec_lines in sections:
        body = "\n".join(sec_lines).strip()
        if not body:
            continue
        if len(body) <= max_chars:
            chunks.append({
                "source_file": source_file,
                "section_title": sec_title,
                "chunk_index": chunk_idx,
                "content": body,
            })
            chunk_idx += 1
            continue

        buf = ""
        for para in body.split("\n\n"):
            para = para.strip()
            if not para:
                continue
            if buf and len(buf) + len(para) + 2 > max_chars:
                chunks.append({
                    "source_file": source_file,
                    "section_title": sec_title,
                    "chunk_index": chunk_idx,
                    "content": buf,
                })
                chunk_idx += 1
                buf = para
            else:
                buf = f"{buf}\n\n{para}" if buf else para
        if buf:
            chunks.append({
                "source_file": source_file,
                "section_title": sec_title,
                "chunk_index": chunk_idx,
                "content": buf,
            })
            chunk_idx += 1
    return chunks


def ingest_corpus(corpus_dir: Path = CORPUS_DIR, client: httpx.Client | None = None) -> int:
    """Embed all markdown files under corpus_dir and replace their rows in `knowledge_chunks`."""
    url, key = supabase_settings()
    if not url or not key:
        raise SupabaseConfigError("SUPABASE_URL dan SUPABASE_SERVICE_ROLE_KEY belum dikonfigurasi")

    md_files = sorted(corpus_dir.glob("*.md"))
    if not md_files:
        return 0

    all_rows: list[dict[str, Any]] = []
    owns_client = client is None
    http = client or httpx.Client(timeout=20.0)
    try:
        for path in md_files:
            chunks = chunk_markdown(path.name, path.read_text(encoding="utf-8"))
            for c in chunks:
                vec = embed_text(f"{c['section_title']}\n{c['content']}", task_type="RETRIEVAL_DOCUMENT", client=http)
                all_rows.append({**c, "embedding": vector_literal(vec)})

        endpoint = f"{url}/rest/v1/knowledge_chunks"
        sources = sorted({row["source_file"] for row in all_rows})
        for src in sources:
            del_resp = http.delete(
                endpoint,
                params={"source_file": f"eq.{src}"},
                headers=supabase_headers(key, {"Prefer": "return=minimal"}),
            )
            del_resp.raise_for_status()

        ins_resp = http.post(
            endpoint,
            headers=supabase_headers(key, {"Prefer": "return=minimal"}),
            json=all_rows,
        )
        ins_resp.raise_for_status()
        return len(all_rows)
    except httpx.HTTPError as exc:
        raise RAGError(f"Gagal ingest korpus ke Supabase pgvector: {http_error_detail(exc)}") from exc
    finally:
        if owns_client:
            http.close()


if __name__ == "__main__":
    load_dotenv(REPO_ROOT / ".env")
    count = ingest_corpus()
    print(f"OK: {count} chunk pengetahuan berhasil di-ingest ke Supabase public.knowledge_chunks.")
