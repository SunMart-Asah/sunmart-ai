"""Shared multi-channel agent orchestrator for Web (/chat) and Telegram."""
from __future__ import annotations

from typing import Any

import httpx
from google.genai import types

from sunmart_agent.llm.gemini import LLMServiceError, chat_with_tools
from sunmart_agent.prompts.system import build_system_prompt, build_fallback_reply, guard_model_reply
from sunmart_agent.tools.sunmart_tools import ADMIN_TOOL_DECLARATIONS, TOOL_DECLARATIONS, execute_tool

MAX_TOOL_ITERATIONS = 5
MAX_HISTORY_TURNS = 10


def _build_contents(message: str, history: list[dict[str, str]] | None) -> list[types.Content]:
    contents: list[types.Content] = []
    for turn in (history or [])[-MAX_HISTORY_TURNS:]:
        role = "model" if turn.get("role") == "assistant" else "user"
        text = str(turn.get("content", "")).strip()
        if text:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message.strip())]))
    return contents


def ask_agent(
    message: str,
    history: list[dict[str, str]] | None = None,
    cfg: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
    is_admin: bool = False,
    model_bundle: dict[str, Any] | None = None,
    actor_id: str | None = None,
    channel: str = "web",
) -> dict[str, Any]:
    """Run Gemini function-calling loop (max 5 iterations) with safe fallback on failure."""
    cleaned = message.strip()
    if not cleaned:
        return {
            "reply": "Silakan tuliskan pertanyaan seputar produk, stok, perkiraan permintaan, atau restock Sun Mart.",
            "tools_used": [],
            "fallback_used": False,
        }

    contents = _build_contents(cleaned, history)
    tools_used: list[str] = []
    declarations = ADMIN_TOOL_DECLARATIONS if is_admin else TOOL_DECLARATIONS
    system_prompt = build_system_prompt(is_admin=is_admin)

    try:
        for _ in range(MAX_TOOL_ITERATIONS):
            res = chat_with_tools(
                system_prompt=system_prompt,
                contents=contents,
                tool_declarations=declarations,
                client=client,
            )
            tool_calls = res["tool_calls"]
            if not tool_calls:
                reply = guard_model_reply(res["text"]) if res["text"] else build_fallback_reply("respons kosong dari model")
                return {
                    "reply": reply,
                    "tools_used": tools_used,
                    "fallback_used": not bool(res["text"]),
                }

            contents.append(types.Content(role="model", parts=res["raw_parts"]))
            fn_parts: list[types.Part] = []
            for call in tool_calls:
                name = call["name"]
                if name not in tools_used:
                    tools_used.append(name)
                output = execute_tool(
                    name,
                    call.get("args"),
                    cfg=cfg,
                    client=client,
                    is_admin=is_admin,
                    model_bundle=model_bundle,
                    actor_id=actor_id,
                    channel=channel,
                )
                fn_parts.append(types.Part.from_function_response(name=name, response={"result": output}))
            contents.append(types.Content(role="user", parts=fn_parts))

        # Max iterations reached without final text: force final synthesis while keeping tool schemas valid
        final = chat_with_tools(
            system_prompt=system_prompt,
            contents=contents,
            tool_declarations=declarations,
            client=client,
            allow_tool_calls=False,
        )
        reply = guard_model_reply(final["text"]) if final["text"] else build_fallback_reply("batas iterasi tool tercapai")
        return {
            "reply": reply,
            "tools_used": tools_used,
            "fallback_used": not bool(final["text"]),
        }
    except LLMServiceError as exc:
        return {
            "reply": build_fallback_reply(str(exc)),
            "tools_used": tools_used,
            "fallback_used": True,
        }
