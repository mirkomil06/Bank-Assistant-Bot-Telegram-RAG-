import asyncio

from aiogram import Bot, Dispatcher

from app.bot.handlers import router
from app.config import BOT_TOKEN
from app.services.rag import get_rag_store
from app.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)

async def main():
    setup_logging()
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)

    async def on_startup():
        try:
            await get_rag_store().load_all()
        except Exception as exc:
            logger.exception("RAG store failed to load on startup: %s", exc)

    dp.startup.register(on_startup)
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
