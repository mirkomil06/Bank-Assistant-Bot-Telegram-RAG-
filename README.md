# Bank Assistant Bot (Telegram + RAG)

Production-minded Telegram bot for banking FAQs with retrieval-augmented generation.
Supports English and Russian only.

## Features
- Telegram chat (text + voice)
- FAISS vector search over KB
- RAG responses grounded in KB
- Escalation flow for low-confidence answers
- Structured logging

## Requirements
- Python 3.11+
- ffmpeg (required by pydub for audio conversion)

## Setup
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Environment
Create a `.env` file:
```
BOT_TOKEN=...
OPENAI_API_KEY=...
MODEL_TEXT=gpt-4o-mini
MODEL_STT=gpt-4o-mini-transcribe
MODEL_TTS=gpt-4o-mini-tts
RAG_TOP_K=5
RAG_THRESHOLD=0.35
RAG_MAX_CONTEXT_CHARS=4000
```

## Build Indexes
```bash
python -m app.scripts.build_indexes
```

## Run
```bash
python -m app.main
```

## Notes
- FAISS indexes are generated from `app/data/kb` and stored in `app/data/indexes`.
- If indexes are missing, retrieval will return no results.
- Voice features require ffmpeg available on PATH.
