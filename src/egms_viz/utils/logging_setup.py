"""Central logging setup.

Configures the package logger ("egms_viz") with a console handler and an
optional rotating log file. Safe to call multiple times (no duplicate handlers).
"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

PACKAGE_LOGGER = "egms_viz"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: int | str = "INFO",
    log_file: str | Path | None = None,
    file_level: int | str = "DEBUG",
) -> logging.Logger:
    """Configure and return the package logger.

    Parameters
    ----------
    level : Console log level (e.g. "INFO", "DEBUG").
    log_file : Optional path of a rotating log file (1 MB, 3 backups).
    file_level : Log level for the file handler.
    """
    logger = logging.getLogger(PACKAGE_LOGGER)
    logger.setLevel(logging.DEBUG)   # handlers decide what is emitted
    logger.propagate = False

    # remove handlers from earlier calls to avoid duplicate output
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()

    formatter = logging.Formatter(FORMAT, DATE_FORMAT)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(level)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        fh.setLevel(file_level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger