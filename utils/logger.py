"""
Enterprise RAG System - Structured Logging Module

使用 loguru 提供结构化日志，支持 trace_id 关联整个检索链路。
"""

import sys
from pathlib import Path
from loguru import logger

from config.settings import get_settings

# 移除默认 handler
logger.remove()

# 使用 lambda 安全处理 trace_id
_LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>[{extra[trace_id]: <12}]</cyan> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
    "<level>{message}</level>"
)
_LOG_FORMAT_SAFE = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "{extra[name]: <32} | "
    "<level>{message}</level>"
)


def log_format(record):
    """安全的格式函数，处理 trace_id 缺失问题"""
    extra = record["extra"]
    if "trace_id" not in extra:
        extra["trace_id"] = "sys"
    if "name" not in extra:
        extra["name"] = record["name"]
    return _LOG_FORMAT


def setup_logging():
    """初始化日志系统"""
    settings = get_settings()

    # 确保日志目录存在
    log_dir = settings.PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # 设置默认 extra
    logger.configure(extra={"trace_id": "sys", "name": "root"})

    # 控制台输出
    logger.add(
        sys.stderr,
        format=log_format,
        level=settings.LOG_LEVEL,
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    # 文件输出（按日期轮转）
    logger.add(
        log_dir / "rag_system_{time:YYYY-MM-DD}.log",
        format=log_format,
        level="DEBUG",
        rotation="100 MB",
        retention="30 days",
        compression="gz",
        backtrace=True,
        diagnose=False,
        enqueue=True,
    )

    # 错误单独记录
    logger.add(
        log_dir / "error_{time:YYYY-MM-DD}.log",
        format=log_format,
        level="ERROR",
        rotation="50 MB",
        retention="60 days",
        backtrace=True,
        diagnose=True,
    )

    logger.bind(trace_id="sys", name="logger").info(f"Logging initialized | level={settings.LOG_LEVEL}")
    return logger


def get_logger(name: str = __name__):
    """获取带 trace_id 绑定的 logger"""
    return logger.bind(trace_id="sys", name=name)


# 启动时自动初始化
setup_logging()
