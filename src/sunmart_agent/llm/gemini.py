"""Gemini client backed by the official `google-genai` SDK with function-calling support."""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
from google import genai
from google.genai import errors, types

DEFAULT_LLM_MODEL = "gemini-3.6-flash"


class LLMServiceError(RuntimeError):
    """Raised when Gemini API is unconfigured, timed out, rate-limited, or returns an error."""


@contextmanager
def genai_session(
    error_cls: type[RuntimeError],
    timeout: float,
    client: httpx.Client | None = None,
    missing_key_msg: str = "LLM_API_KEY belum dikonfigurasi di server",
) -> Iterator[genai.Client]:
    """Yield an authenticated `genai.Client` bound to a scoped or injected `httpx.Client`."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise error_cls(missing_key_msg)

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        # attempts=1 keeps FastAPI fallback responsive instead of blocking on SDK backoff loops
        yield genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                httpx_client=http,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    finally:
        if owns_client:
            http.close()


def chat_with_tools(
    system_prompt: str,
    contents: list[types.Content | dict[str, Any]],
    tool_declarations: list[dict[str, Any]],
    client: httpx.Client | None = None,
    allow_tool_calls: bool = True,
) -> dict[str, Any]:
    """Send conversation and function declarations to Gemini `generate_content`."""
    model = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip().removeprefix("models/") or DEFAULT_LLM_MODEL
    tool_cfg = (
        types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="NONE"))
        if tool_declarations and not allow_tool_calls
        else None
    )
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.2,
        tools=[types.Tool(function_declarations=tool_declarations)] if tool_declarations else None,
        tool_config=tool_cfg,
    )
    try:
        with genai_session(LLMServiceError, timeout=25.0, client=client) as sdk:
            resp = sdk.models.generate_content(model=model, contents=contents, config=config)
    except httpx.TimeoutException as exc:
        raise LLMServiceError("Gemini API lambat atau timeout saat memproses permintaan") from exc
    except errors.APIError as exc:
        if exc.code == 429:
            raise LLMServiceError("Batas kuota gratis / rate limit Gemini API tercapai") from exc
        if exc.code in (401, 403):
            raise LLMServiceError("Kredensial layanan Gemini API tidak valid atau ditolak") from exc
        raise LLMServiceError(f"Gemini API error HTTP {exc.code}: {exc.message or exc}") from exc
    except httpx.HTTPError as exc:
        raise LLMServiceError("Gagal terhubung ke layanan Gemini API") from exc

    candidates = resp.candidates or []
    parts = list(candidates[0].content.parts) if candidates and candidates[0].content and candidates[0].content.parts else []
    if not parts:
        raise LLMServiceError("Gemini API tidak mengembalikan kandidat jawaban")

    tool_calls = [
        {"name": p.function_call.name, "args": dict(p.function_call.args or {})}
        for p in parts
        if p.function_call is not None and p.function_call.name
    ]
    text = "".join(p.text for p in parts if p.text).strip()
    return {"text": text, "tool_calls": tool_calls, "raw_parts": parts}
