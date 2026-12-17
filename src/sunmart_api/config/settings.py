"""Centralized runtime settings (.env) and YAML configuration loader for Sun Mart AI."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LLM_MODEL = "gemini-3.6-flash"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"

SENSITIVE_ENV_VARS = (
    "LLM_API_KEY",
    "SUNMART_API_KEY",
    "SUPABASE_SERVICE_ROLE_KEY",
    "SUPABASE_URL",
    "BACKEND_API_BASE_URL",
    "BACKEND_SERVICE_TOKEN",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_WEBHOOK_SECRET",
)


def load_yaml_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from explicit path, SUNMART_CONFIG_PATH, or configs/config.yaml."""
    cfg_path = Path(path or os.getenv("SUNMART_CONFIG_PATH") or (REPO_ROOT / "configs/config.yaml"))
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def model_dir_setting(cfg: dict[str, Any], model_dir: str | Path | None = None) -> Path:
    """Resolve serialized XGBoost runtime model directory."""
    return Path(
        model_dir
        or os.getenv("SUNMART_MODEL_DIR")
        or (REPO_ROOT / cfg["path"]["models"] / "xgboost_final")
    )


def api_key_setting() -> str:
    """Return configured server-to-server X-API-Key secret."""
    return os.getenv("SUNMART_API_KEY", "").strip()


def supabase_settings() -> tuple[str, str]:
    """Return normalized (SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)."""
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/").removesuffix("/rest/v1").rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    return url, key


def backend_settings() -> tuple[str, str]:
    """Return (BACKEND_API_BASE_URL, token) using BACKEND_SERVICE_TOKEN or SUNMART_API_KEY."""
    base = os.getenv("BACKEND_API_BASE_URL", "").strip().rstrip("/")
    token = os.getenv("BACKEND_SERVICE_TOKEN", "").strip() or api_key_setting()
    return base, token


def llm_settings() -> tuple[str, str, str]:
    """Return (LLM_API_KEY, LLM_MODEL, GEMINI_EMBEDDING_MODEL) normalized without 'models/' prefix."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    llm_model = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip().removeprefix("models/") or DEFAULT_LLM_MODEL
    embed_model = (
        os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip().removeprefix("models/")
        or DEFAULT_EMBEDDING_MODEL
    )
    return api_key, llm_model, embed_model


def telegram_bot_token() -> str:
    """Return configured Telegram Bot API token."""
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


def telegram_webhook_secret() -> str:
    """Return configured X-Telegram-Bot-Api-Secret-Token secret."""
    return os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()


def telegram_allowed_chat_ids() -> set[str]:
    """Return authorized Telegram chat IDs from TELEGRAM_ALLOWED_CHAT_IDS."""
    raw = os.getenv("TELEGRAM_ALLOWED_CHAT_IDS", "")
    return {part.strip() for part in raw.split(",") if part.strip()}


def telegram_admin_chat_ids() -> set[str]:
    """Return Telegram admin IDs (falls back to TELEGRAM_ALLOWED_CHAT_IDS when unset)."""
    raw = os.getenv("TELEGRAM_ADMIN_CHAT_IDS", "").strip()
    if not raw:
        return telegram_allowed_chat_ids()
    admins = {part.strip() for part in raw.split(",") if part.strip()}
    allowed = telegram_allowed_chat_ids()
    return admins & allowed if allowed else admins


def forecast_sync_enabled() -> bool:
    """Return whether background scheduled forecast sync loop should run."""
    raw = os.getenv("FORECAST_SYNC_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def forecast_schedule_path() -> Path:
    """Return JSON file path storing dynamic scheduler state."""
    raw = os.getenv("FORECAST_SCHEDULE_PATH", "").strip()
    return Path(raw) if raw else (REPO_ROOT / "artifacts/runtime/forecast_schedule.json")
