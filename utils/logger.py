"""Project-wide logging configuration."""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from typing import Optional


logger = logging.getLogger("ARC-MVCIL")
logger.setLevel(logging.DEBUG)
logger.propagate = False
_log_path: Optional[str] = None


def setup_logger(
    log_dir: str = "./logs",
    dataset_name: str = "default",
    level: str = "INFO",
    console_level: str = "INFO",
) -> None:
    """Configure one console handler and one timestamped file handler."""
    global _log_path

    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_path = os.path.join(
        log_dir,
        f"{dataset_name}_training_{timestamp}.log",
    )

    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, console_level.upper()))
    console_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(_log_path, encoding="utf-8")
    file_handler.setLevel(getattr(logging, level.upper()))
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s.%(msecs)03d | %(levelname)-8s | "
            "%(name)s:%(funcName)s:%(lineno)d - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(file_handler)

    logger.info("Logging initialized: %s", _log_path)


def get_log_path() -> Optional[str]:
    return _log_path


__all__ = ["logger", "setup_logger", "get_log_path"]
