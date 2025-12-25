import httpx

from app.config import EMBEDDING_MODEL, OPENAI_API_KEY
from app.utils.logger import get_logger

logger = get_logger(__name__)


async def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is missing")

    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
    payload = {"model": EMBEDDING_MODEL, "input": texts}

    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(
            "https://api.openai.com/v1/embeddings", json=payload, headers=headers
        )
        r.raise_for_status()
        data = r.json()
        try:
            return [item["embedding"] for item in data["data"]]
        except Exception as exc:
            logger.exception("Unexpected embeddings response: %s", exc)
            raise
