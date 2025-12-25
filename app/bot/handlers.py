from __future__ import annotations

from pathlib import Path
import uuid

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, Message

from app.bot.keyboards import escalation_kb
from app.config import RAG_DEBUG, RAG_THRESHOLD, RAG_TOP_K
from app.services.audio import TMP_DIR, ogg_to_wav
from app.services.lang import detect_lang
from app.services.llm import answer_from_sources
from app.services.rag import retrieve
from app.services.stt import transcribe_wav
from app.services.tts import text_to_mp3
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = Router()

I_NOT_SURE = {
    "en": "I'm not fully sure. I can connect you to an operator.",
    "ru": "\u042f \u043d\u0435 \u0443\u0432\u0435\u0440\u0435\u043d \u043d\u0430 100%. "
    "\u041c\u043e\u0433\u0443 \u0441\u043e\u0435\u0434\u0438\u043d\u0438\u0442\u044c "
    "\u0432\u0430\u0441 \u0441 \u043e\u043f\u0435\u0440\u0430\u0442\u043e\u0440\u043e\u043c.",
}
I_CANT_HEAR = {
    "en": "Sorry, I couldn't understand the audio. Please try again or type your message.",
    "ru": "\u0418\u0437\u0432\u0438\u043d\u0438\u0442\u0435, \u044f \u043d\u0435 \u0441\u043c\u043e\u0433 "
    "\u0440\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0442\u044c \u0430\u0443\u0434\u0438\u043e. "
    "\u041f\u043e\u043f\u0440\u043e\u0431\u0443\u0439\u0442\u0435 \u0435\u0449\u0435 \u0440\u0430\u0437 "
    "\u0438\u043b\u0438 \u043d\u0430\u043f\u0438\u0448\u0438\u0442\u0435 \u0442\u0435\u043a\u0441\u0442\u043e\u043c.",
}
I_HEARD = {
    "en": "I heard",
    "ru": "\u042f \u0443\u0441\u043b\u044b\u0448\u0430\u043b",
}

START_TEXT = (
    "Hello! / \u041f\u0440\u0438\u0432\u0435\u0442!\n\n"
    "I'm your AI Banking Assistant (Text + Voice).\n"
    "Send a message in EN/RU and I will reply in the same language.\n\n"
    "Try:\n"
    "How can I block my card?\n"
    "\u041a\u0430\u043a \u0437\u0430\u0431\u043b\u043e\u043a\u0438\u0440\u043e\u0432\u0430\u0442\u044c "
    "\u043a\u0430\u0440\u0442\u0443?\n"
)

SMALL_TALK = {
    "hi",
    "hello",
    "hey",
    "\u043f\u0440\u0438\u0432\u0435\u0442",
    "\u0437\u0434\u0440\u0430\u0432\u0441\u0442\u0432\u0443\u0439\u0442\u0435",
}


def _safe_lang(lang: str) -> str:
    return lang if lang in {"en", "ru"} else "en"


def _build_escalation_payload(
    lang: str,
    user_question: str,
    reason: str,
    chunks: list[dict],
) -> dict:
    return {
        "needs_human": True,
        "reason": reason,
        "user_question": user_question,
        "lang": lang,
        "top_hits": [
            {"id": c.get("id"), "score": c.get("score")} for c in (chunks or [])
        ],
    }


async def _handle_escalation(message: Message, payload: dict, lang: str) -> None:
    logger.info("Escalation payload: %s", payload)
    await message.answer(I_NOT_SURE.get(lang, I_NOT_SURE["en"]), reply_markup=escalation_kb())


@router.message(CommandStart())
async def start_cmd(message: Message):
    await message.answer(START_TEXT)


@router.message(Command("help"))
async def help_cmd(message: Message):
    await message.answer(START_TEXT)


@router.message(F.text)
async def on_text(message: Message):
    user_q = (message.text or "").strip()
    if not user_q:
        return

    lang = _safe_lang(detect_lang(user_q))

    if user_q.lower() in SMALL_TALK:
        await message.answer(START_TEXT)
        return

    chunks, best_score = await retrieve(lang=lang, query=user_q, k=RAG_TOP_K)

    if not chunks or best_score < RAG_THRESHOLD:
        payload = _build_escalation_payload(lang, user_q, "low_confidence", chunks)
        await _handle_escalation(message, payload, lang)
        return

    try:
        answer = await answer_from_sources(question=user_q, sources=chunks, lang=lang)
    except Exception as exc:
        logger.exception("LLM answer failed: %s", exc)
        payload = _build_escalation_payload(lang, user_q, "llm_error", chunks)
        await _handle_escalation(message, payload, lang)
        return

    response = answer
    if RAG_DEBUG:
        response = f"{answer}\n\n(Retrieval score: {best_score:.2f})"

    await message.answer(response, reply_markup=escalation_kb())


@router.message(F.voice)
async def on_voice(message: Message, bot):
    file = await bot.get_file(message.voice.file_id)
    ogg_path = TMP_DIR / f"{uuid.uuid4().hex}.ogg"
    await bot.download_file(file.file_path, destination=ogg_path)

    wav_path = None
    try:
        try:
            wav_path = ogg_to_wav(Path(ogg_path))
        except Exception as exc:
            logger.exception("Audio conversion failed: %s", exc)
            await message.answer(I_CANT_HEAR["en"])
            return

        try:
            transcript = await transcribe_wav(wav_path)
        except Exception as exc:
            logger.exception("STT failed: %s", exc)
            await message.answer(I_CANT_HEAR["en"])
            return
        if not transcript:
            await message.answer(I_CANT_HEAR["en"])
            return

        lang = _safe_lang(detect_lang(transcript))

        chunks, best_score = await retrieve(lang=lang, query=transcript, k=RAG_TOP_K)

        if not chunks or best_score < RAG_THRESHOLD:
            payload = _build_escalation_payload(lang, transcript, "low_confidence", chunks)
            await _handle_escalation(message, payload, lang)
            return

        try:
            answer = await answer_from_sources(
                question=transcript, sources=chunks, lang=lang
            )
        except Exception as exc:
            logger.exception("LLM answer failed: %s", exc)
            payload = _build_escalation_payload(lang, transcript, "llm_error", chunks)
            await _handle_escalation(message, payload, lang)
            return

        response = f"{I_HEARD.get(lang, I_HEARD['en'])}: {transcript}\n\n{answer}"
        if RAG_DEBUG:
            response = f"{response}\n\n(Retrieval score: {best_score:.2f})"
        await message.answer(response, reply_markup=escalation_kb())

        try:
            mp3_path = await text_to_mp3(answer)
            with mp3_path.open("rb") as f:
                await message.answer_voice(voice=f)
        except Exception as exc:
            logger.warning("TTS failed: %s", exc)
    finally:
        try:
            if ogg_path.exists():
                ogg_path.unlink()
        except Exception:
            pass
        try:
            if wav_path and wav_path.exists():
                wav_path.unlink()
        except Exception:
            pass


@router.callback_query(F.data == "escalate")
async def on_escalate(call: CallbackQuery):
    await call.message.answer(
        "Request sent to an operator. (Demo mode)\n"
        "\u0417\u0430\u043f\u0440\u043e\u0441 \u043e\u0442\u043f\u0440\u0430\u0432\u043b\u0435\u043d "
        "\u043e\u043f\u0435\u0440\u0430\u0442\u043e\u0440\u0443. "
        "(\u0414\u0435\u043c\u043e \u0440\u0435\u0436\u0438\u043c)"
    )
    await call.answer()
