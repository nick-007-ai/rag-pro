"""
Enterprise RAG System - Pipeline Orchestrator

协调 Producer-Consumer 多进程架构：

┌──────────┐     ┌───────────┐     ┌──────────┐
│   File   │ ──→ │ Producer  │ ──→ │  Queue   │ ──→ │ Consumer │ ──→ │ Milvus  │
└──────────┘     └───────────┘     └──────────┘     └──────────┘     └─────────┘

支持：
- 单文件摄入
- 批量文件夹摄入
- Producer-Consumer 并发
- 中断恢复
"""

import multiprocessing as mp
import time
from typing import List, Optional, Dict, Any
from pathlib import Path

from loguru import logger

from config.settings import get_settings
from pipeline.producer import Producer
from pipeline.consumer import Consumer
from vectorstore.milvus_client import MilvusClientManager
from utils.logger import get_logger

_log = get_logger(__name__)


class PipelineOrchestrator:
    """
    Ingestion Pipeline 编排器

    使用方式：

    # 方式 1: 同步摄入（单文件）
    orchestrator = PipelineOrchestrator()
    orchestrator.ingest_file("docs/readme.md")

    # 方式 2: 异步多进程摄入（批量）
    orchestrator.ingest_directory_async("docs/")

    # 方式 3: 先创建 collection，再摄入
    orchestrator.ensure_collection()
    orchestrator.ingest_file("docs/manual.pdf")
    """

    def __init__(self, ensure_collection: bool = True):
        self._settings = get_settings()
        self._milvus = MilvusClientManager()

        if ensure_collection:
            self.ensure_collection()

    def ensure_collection(self):
        """确保 Collection 存在（含索引）"""
        if not self._milvus.collection_exists():
            _log.info("Collection not found, creating...")
            self._milvus.create_collection(drop_if_exists=False)
        else:
            _log.info("Collection exists, loading...")
            self._milvus.load_collection()

    def ingest_file(self, file_path: str) -> int:
        """
        同步摄入单个文件

        Returns:
            int: 插入的 record 数量
        """
        return self.ingest_files([file_path])

    def ingest_files(self, file_paths: List[str]) -> int:
        """
        同步摄入多个文件（使用 Producer-Consumer）

        Returns:
            int: 总插入 record 数量
        """
        if not file_paths:
            return 0

        _log.info(f"Ingesting {len(file_paths)} file(s)...")

        # 创建 Queue
        queue = mp.Queue(maxsize=200)

        # 启动 Consumer 进程（不传 milvus，子进程自己创建连接）
        consumer = Consumer(queue=queue)
        consumer_proc = mp.Process(target=consumer.run, name="Consumer")
        consumer_proc.start()
        _log.info("Consumer process started")

        # Producer 在主进程中运行
        producer = Producer(queue=queue)
        total = 0
        for fp in file_paths:
            try:
                count = producer.process_file(fp)
                total += count
            except Exception as e:
                _log.error(f"Failed to process {fp}: {e}")

        # 发送终止信号
        producer.push_sentinel()

        # 等待 Consumer 完成
        consumer_proc.join(timeout=120)
        if consumer_proc.is_alive():
            _log.warning("Consumer did not finish in time, terminating...")
            consumer_proc.terminate()

        # Flush
        self._milvus.flush()

        _log.info(f"Ingestion complete: {total} records inserted")
        return total

    def ingest_file_async(self, file_path: str) -> int:
        """
        异步摄入（快速返回，后台处理）

        适合大文件摄入——返回后继续后台处理。
        """
        # 简化：在当前实现中使用同步方式，异步可通过 Celery 实现
        return self.ingest_file(file_path)

    def ingest_directory(self, dir_path: str, pattern: str = "**/*") -> int:
        """
        摄入整个目录

        Args:
            dir_path: 目录路径
            pattern: 文件匹配模式

        Returns:
            int: 总插入记录数
        """
        base = Path(dir_path)
        if not base.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        # 收集支持的文件
        supported = {".pdf", ".md", ".markdown", ".txt"}
        files = [
            p for p in base.rglob(pattern)
            if p.is_file() and p.suffix.lower() in supported
        ]

        _log.info(f"Found {len(files)} supported files in {dir_path}")
        return self.ingest_files([str(f) for f in files])

    def get_ingestion_progress(self) -> Dict[str, Any]:
        """获取摄入进度（异步模式用）"""
        return self._milvus.get_stats()
