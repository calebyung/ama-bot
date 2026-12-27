import logging
import re
from pathlib import Path

import ama_bot.log as log_mod

_EXAMPLE_LOG = Path(__file__).resolve().parents[1] / "logs/example.log"
_UNSAFE_LOG_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{8,}"),
    re.compile(r"/Users/"),
    re.compile(r"(?i)(api[_-]?key|secret|password)\s*="),
]


def test_tracked_example_log_is_safe_sample():
    text = _EXAMPLE_LOG.read_text(encoding="utf-8")
    assert "logging configured path=logs/example.log" in text
    assert "user turn received chars=" in text
    assert "turn finished terminal=" in text
    for pattern in _UNSAFE_LOG_PATTERNS:
        assert pattern.search(text) is None


def test_configure_logging_writes_a_new_file_and_stderr(tmp_path, monkeypatch, capsys):
    log_dir = tmp_path / "logs"
    monkeypatch.setattr(log_mod, "_LOG_DIR", log_dir)
    log_mod._configured = False
    logger = logging.getLogger("ama_bot")
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    saved_propagate = logger.propagate
    for handler in saved_handlers:
        logger.removeHandler(handler)
    try:
        log_mod.configure_logging()
        logging.getLogger("ama_bot.session").info("alpha")
        log_mod.configure_logging()
        logging.getLogger("ama_bot.session").info("beta")
        files = sorted(log_dir.glob("ama-bot-*.log"))
        assert len(files) == 1
        assert re.fullmatch(r"ama-bot-\d{8}-\d{6}-\d+\.log", files[0].name)
        text = files[0].read_text(encoding="utf-8")
        assert text.count("alpha") == 1
        assert text.count("beta") == 1
        assert f"logging configured path={files[0]}" in text
        err = capsys.readouterr().err
        assert err.count("alpha") == 1
        assert err.count("beta") == 1
        assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} INFO ama_bot\.log: logging configured path=", err)
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
        for handler in saved_handlers:
            logger.addHandler(handler)
        logger.setLevel(saved_level)
        logger.propagate = saved_propagate
        log_mod._configured = False
