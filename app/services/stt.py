import httpx
from pathlib import Path
from app.config import OPENAI_API_KEY, MODEL_STT

async def transcribe_wav(wav_path: Path) -> str:
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}

    # OpenAI transcription endpoint (multipart)
    async with httpx.AsyncClient(timeout=120) as client:
        with open(wav_path, "rb") as f:
            files = {
                "file": (wav_path.name, f, "audio/wav"),
                "model": (None, MODEL_STT),
            }
            r = await client.post("https://api.openai.com/v1/audio/transcriptions", headers=headers, files=files)
            r.raise_for_status()
            data = r.json()
            return (data.get("text") or "").strip()
