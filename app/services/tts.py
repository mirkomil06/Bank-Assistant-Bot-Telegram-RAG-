import httpx
from pathlib import Path
import uuid
from app.config import OPENAI_API_KEY, MODEL_TTS

OUT_DIR = Path(__file__).resolve().parents[2] / "tmp"
OUT_DIR.mkdir(exist_ok=True)

async def text_to_mp3(text: str) -> Path:
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
    out_path = OUT_DIR / f"{uuid.uuid4().hex}.mp3"

    payload = {
        "model": MODEL_TTS,
        "input": text,
        "voice": "alloy"
    }

    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post("https://api.openai.com/v1/audio/speech", json=payload, headers=headers)
        r.raise_for_status()
        out_path.write_bytes(r.content)
        return out_path
