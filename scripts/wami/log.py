"""Logging configuration for the wami package."""

from __future__ import annotations

import logging
import sys

_DEBUG_FMT = logging.Formatter("%(levelname)s [%(name)s]: %(message)s")
_INFO_FMT = logging.Formatter("%(message)s")
_DEFAULT_FMT = logging.Formatter("%(levelname)s: %(message)s")


class _Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        if record.levelno <= logging.DEBUG:
            return _DEBUG_FMT.format(record)
        if record.levelno == logging.INFO:
            return _INFO_FMT.format(record)
        return _DEFAULT_FMT.format(record)


def setup_logging(level_name: str) -> None:
    root = logging.getLogger("wami")
    root.setLevel(getattr(logging, level_name.upper()))
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_Formatter())
        root.addHandler(handler)
