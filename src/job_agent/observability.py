"""本地日志与运行事件记录。"""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from typing import Any

from .config import Settings

LOGGER_NAME = "jobflow_agent"


def configure_logging(settings: Settings) -> logging.Logger:
    """配置滚动日志文件和控制台日志。"""

    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        settings.logs_dir / "agent.log",
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def get_logger() -> logging.Logger:
    """获取项目 logger。"""

    return logging.getLogger(LOGGER_NAME)


def log_event(event: str, **payload: Any) -> None:
    """用结构化 JSON 写一条事件日志。"""

    logger = get_logger()
    if not logger.handlers:
        return
    logger.info(
        "%s | %s",
        event,
        json.dumps(payload, ensure_ascii=False, default=str),
    )
