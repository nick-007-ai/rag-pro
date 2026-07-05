"""
Enterprise RAG System - Consumer (Ingestion Pipeline)

Consumer 职责：
1. 从 queue 中消费 Producer 产出的 records
2. 累积到 batch_size 后批量 insert 到 Milvus
3. 处理 sentinel (None) 终止信号
4. Flush 保证数据持久化

为什么需要批量插入？
- Milvus insert 的 overhead 主要在 RPC 通信
- 批量插入可以显著提升吞吐量（100-1000x）
- batch_size=100 是一个经验值，平衡了延迟和吞吐
"""

import time
import multiprocessing as mp
from typing import List, Dict, Any, Optional

from pymilvus import MilvusException
from loguru import logger

from config.settings import get_settings
from vectorstore.milvus_client import MilvusClientManager
from utils.logger import get_logger

_log = get_logger(__name__)


class Consumer:
    """
    数据消费 Consumer

    从 queue 读取记录，批量写入 Milvus。
    """

    def __init__(
        self,
        queue: mp.Queue,
        batch_size: int = 100,
        flush_interval: float = 5.0,
    ):
        self._queue = queue
        self._milvus = None  # 在 run() 中延迟创建，避免 pickle 问题
        self._batch_size = batch_size
        self._flush_interval = flush_interval

        self._buffer: List[Dict[str, Any]] = []
        self._total_inserted = 0
        self._total_failed = 0
        self._running = True

    def run(self):
        """
        Consumer 主循环

        在自己的进程中初始化 Milvus 连接（避免跨进程 pickle），
        然后循环消费 queue 中的 records。
        """
        # 在子进程中创建自己的 Milvus 连接
        self._milvus = MilvusClientManager()
        _log.info(f"Consumer started: batch_size={self._batch_size}")
        last_flush = time.time()

        while self._running:
            try:
                # 非阻塞获取（带超时）
                try:
                    record = self._queue.get(timeout=1.0)
                except:
                    # 超时：检查是否需要 flush
                    if self._buffer and (time.time() - last_flush) >= self._flush_interval:
                        self._flush_buffer()
                        last_flush = time.time()
                    continue

                # Sentinel: 终止信号
                if record is None:
                    _log.info("Consumer received sentinel, flushing remaining...")
                    self._flush_buffer()
                    self._running = False
                    break

                # 正常 record
                self._buffer.append(record)

                # 达到 batch_size → flush
                if len(self._buffer) >= self._batch_size:
                    self._flush_buffer()
                    last_flush = time.time()

            except Exception as e:
                _log.error(f"Consumer error: {e}", exc_info=True)
                self._total_failed += 1

        _log.info(
            f"Consumer finished: inserted={self._total_inserted}, "
            f"failed={self._total_failed}"
        )

    def _flush_buffer(self):
        """将 buffer 中的记录批量写入 Milvus"""
        if not self._buffer:
            return

        batch = self._buffer[:]
        self._buffer = []

        try:
            start = time.time()
            count = self._milvus.insert_batch(batch)
            self._total_inserted += count
            elapsed = time.time() - start

            _log.info(
                f"Consumer flush: {count} records in {elapsed:.2f}s "
                f"({count/elapsed:.1f} rec/s) | total={self._total_inserted}"
            )
        except MilvusException as e:
            _log.error(f"Milvus insert failed: {e}")
            self._total_failed += len(batch)
            # 失败重试策略可以在这里添加
        except Exception as e:
            _log.error(f"Flush failed: {e}")
            self._total_failed += len(batch)

    def stop(self):
        """Graceful shutdown"""
        self._running = False

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_inserted": self._total_inserted,
            "total_failed": self._total_failed,
            "buffer_size": len(self._buffer),
        }
