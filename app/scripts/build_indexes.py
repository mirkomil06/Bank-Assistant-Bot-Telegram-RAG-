import asyncio

from app.services.rag import LANGS, build_index
from app.utils.logger import setup_logging


async def main():
    setup_logging()
    for lang in LANGS:
        print(f"Building index for: {lang} ...")
        try:
            await build_index(lang)
            print(f"Done: {lang}")
        except Exception as exc:
            print(f"Failed: {lang} -> {exc}")

    print("All done.")


if __name__ == "__main__":
    asyncio.run(main())
