"""Structured logging: human-readable console output plus a JSON-lines file for machines."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}
_HANDLER_TAG = "_oceansentinel_handler"


class JsonFormatter(logging.Formatter):
    """Formats records as one JSON object per line, including any ``extra=`` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def setup_logging(
    level: str = "INFO",
    log_dir: Path | None = None,
    console: bool = True,
    json_file: bool = True,
    run_name: str = "oceansentinel",
) -> Path | None:
    """Configure the ``oceansentinel`` logger. Idempotent: re-calling replaces our handlers.

    Returns:
        Path of the JSON log file, or ``None`` if file logging is disabled.
    """
    logger = logging.getLogger("oceansentinel")
    logger.setLevel(level.upper())
    logger.propagate = False
    for h in list(logger.handlers):
        if getattr(h, _HANDLER_TAG, False):
            logger.removeHandler(h)
            h.close()

    if console:
        ch = logging.StreamHandler(sys.stderr)
        ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"))
        setattr(ch, _HANDLER_TAG, True)
        logger.addHandler(ch)

    log_path: Path | None = None
    if json_file and log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{run_name}.jsonl"
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(JsonFormatter())
        setattr(fh, _HANDLER_TAG, True)
        logger.addHandler(fh)
    return log_path


def get_logger(name: str) -> logging.Logger:
    """Return a child of the ``oceansentinel`` logger."""
    return logging.getLogger(name if name.startswith("oceansentinel") else f"oceansentinel.{name}")
