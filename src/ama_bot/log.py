"""Process logging: stderr and one file per start under logs/."""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_LOG_DIR = _ROOT / "logs"
_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
_configured = False
logger = logging.getLogger(__name__)


def configure_logging() -> None:
    global _configured
    if _configured:
        return
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = _LOG_DIR / f"ama-bot-{stamp}-{os.getpid()}.log"
    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)
    stream = logging.StreamHandler(sys.stderr)
    stream.setLevel(logging.INFO)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    package_logger = logging.getLogger("ama_bot")
    package_logger.setLevel(logging.INFO)
    package_logger.addHandler(stream)
    package_logger.addHandler(file_handler)
    package_logger.propagate = False
    _configured = True
    logger.info("logging configured path=%s", path)
