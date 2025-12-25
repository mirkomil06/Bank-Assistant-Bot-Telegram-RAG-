import os
from dotenv import load_dotenv

load_dotenv()


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


BOT_TOKEN = os.getenv("BOT_TOKEN", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

MODEL_TEXT = os.getenv("MODEL_TEXT", "gpt-4o-mini")
MODEL_STT = os.getenv("MODEL_STT", "gpt-4o-mini-transcribe")
MODEL_TTS = os.getenv("MODEL_TTS", "gpt-4o-mini-tts")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

RAG_TOP_K = _get_env_int("RAG_TOP_K", 5)
RAG_THRESHOLD = _get_env_float("RAG_THRESHOLD", 0.35)
RAG_FALLBACK_LANG = os.getenv("RAG_FALLBACK_LANG", "en")
RAG_MAX_CONTEXT_CHARS = _get_env_int("RAG_MAX_CONTEXT_CHARS", 4000)
RAG_DEBUG = os.getenv("RAG_DEBUG", "false").lower() in {"1", "true", "yes"}

LLM_TEMPERATURE = _get_env_float("LLM_TEMPERATURE", 0.2)
LLM_MAX_TOKENS = _get_env_int("LLM_MAX_TOKENS", 400)

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN is missing in .env")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is missing in .env")
