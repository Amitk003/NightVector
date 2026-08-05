"""Logging helpers.

Writes operational logs (what commands ran, what got installed) into
memory/logs so the repo keeps its own record of work done. This is in
addition to normal Python logging.
"""

from __future__ import annotations

import os
from datetime import datetime


LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "memory", "logs")


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def append_log(message: str, logfile: str = "work.log") -> None:
    """Append a timestamped line to a log file under memory/logs."""
    _ensure_dir(LOGS_DIR)
    path = os.path.join(LOGS_DIR, logfile)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"[{stamp}] {message}\n")