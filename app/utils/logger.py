import logging
import os
from typing import Optional


def setup_logging() -> None:
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    if logging.getLogger().handlers:
        logging.getLogger().setLevel(level)
        return

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def get_logger(name: Optional[str] = None) -> logging.Logger:
    return logging.getLogger(name)
