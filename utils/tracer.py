"""
Enterprise RAG System - Retrieval Trace Module

实现每一次检索链路的完整追踪：
- trace_id 贯穿 ingest → chunk → embed → retrieve → generate 全流程
- 记录每一步的耗时、参数、结果
- 支持 /trace/{id} API 查询
"""

import uuid
import time
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime

from loguru import logger
from utils.logger import get_logger

_log = get_logger(__name__)


@dataclass
class TraceNode:
    """追踪链路中的单个节点"""
    step: str                    # 步骤名: embed, dense_search, bm25_search, hybrid, rerank, llm_gen
    start_time: float            # 开始时间戳
    end_time: float = 0.0        # 结束时间戳
    input_data: Any = None       # 输入数据摘要
    output_data: Any = None      # 输出数据摘要
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None  # 错误信息

    @property
    def duration_ms(self) -> float:
        """耗时（毫秒）"""
        return (self.end_time - self.start_time) * 1000


@dataclass
class RetrievalTrace:
    """一次检索的完整追踪记录"""
    trace_id: str
    query: str
    start_time: float
    nodes: List[TraceNode] = field(default_factory=list)
    end_time: float = 0.0
    final_answer: Optional[str] = None
    sources: List[Dict] = field(default_factory=list)
    confidence: float = 0.0
    retry_count: int = 0
    cache_hit: bool = False

    @property
    def total_duration_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "query": self.query,
            "start_time": datetime.fromtimestamp(self.start_time).isoformat(),
            "total_duration_ms": round(self.total_duration_ms, 2),
            "nodes": [
                {
                    "step": n.step,
                    "duration_ms": round(n.duration_ms, 2),
                    "metadata": n.metadata,
                    "error": n.error,
                }
                for n in self.nodes
            ],
            "final_answer": self.final_answer,
            "sources": self.sources,
            "confidence": self.confidence,
            "retry_count": self.retry_count,
            "cache_hit": self.cache_hit,
        }


class TraceContext:
    """线程本地的 trace 上下文管理"""
    _current_trace: Optional[RetrievalTrace] = None

    @classmethod
    def new_trace(cls, query: str) -> RetrievalTrace:
        trace = RetrievalTrace(
            trace_id=str(uuid.uuid4())[:12],
            query=query,
            start_time=time.time(),
        )
        cls._current_trace = trace
        _log.bind(trace_id=trace.trace_id).info(f"New trace created for query: {query[:100]}")
        return trace

    @classmethod
    def get_current_trace(cls) -> Optional[RetrievalTrace]:
        return cls._current_trace

    @classmethod
    def add_node(cls, step: str, **kwargs) -> TraceNode:
        trace = cls._current_trace
        if trace is None:
            _log.warning("No active trace, creating one")
            trace = cls.new_trace("unknown")
        node = TraceNode(step=step, start_time=time.time())
        if kwargs:
            node.metadata.update(kwargs)
        trace.nodes.append(node)
        return node

    @classmethod
    def finish_node(cls, node: TraceNode, output: Any = None, error: str = None):
        node.end_time = time.time()
        if output is not None:
            node.output_data = str(output)[:500]  # 截断
        if error:
            node.error = error
        _log.bind(trace_id=cls._current_trace.trace_id if cls._current_trace else "N/A").debug(
            f"Node [{node.step}] completed in {node.duration_ms:.2f}ms"
        )

    @classmethod
    def finish_trace(cls, answer: str = "", sources: List[Dict] = None, confidence: float = 0.0):
        if cls._current_trace is None:
            return
        cls._current_trace.end_time = time.time()
        cls._current_trace.final_answer = answer
        cls._current_trace.sources = sources or []
        cls._current_trace.confidence = confidence
        _log.bind(trace_id=cls._current_trace.trace_id).info(
            f"Trace finished: {cls._current_trace.total_duration_ms:.2f}ms, "
            f"confidence={confidence:.3f}, sources={len(cls._current_trace.sources)}"
        )


class TraceManager:
    """全局追踪管理器 - 记录所有 trace，支持查询"""

    _traces: Dict[str, RetrievalTrace] = {}

    @classmethod
    def store(cls, trace: RetrievalTrace):
        cls._traces[trace.trace_id] = trace
        # 限制内存占用
        if len(cls._traces) > 10000:
            oldest = min(cls._traces, key=lambda k: cls._traces[k].start_time)
            del cls._traces[oldest]
        _log.info(f"Trace stored: {trace.trace_id}")

    @classmethod
    def get(cls, trace_id: str) -> Optional[RetrievalTrace]:
        return cls._traces.get(trace_id)

    @classmethod
    def list_recent(cls, limit: int = 50) -> List[Dict]:
        sorted_traces = sorted(
            cls._traces.values(),
            key=lambda t: t.start_time,
            reverse=True,
        )
        return [t.to_dict() for t in sorted_traces[:limit]]

    @classmethod
    def get_stats(cls) -> Dict[str, Any]:
        """获取追踪统计信息"""
        if not cls._traces:
            return {"total": 0}
        durations = [t.total_duration_ms for t in cls._traces.values()]
        confidences = [t.confidence for t in cls._traces.values()]
        cache_hits = sum(1 for t in cls._traces.values() if t.cache_hit)
        retries = sum(1 for t in cls._traces.values() if t.retry_count > 0)
        return {
            "total_traces": len(cls._traces),
            "avg_duration_ms": round(sum(durations) / len(durations), 2),
            "p50_duration_ms": round(sorted(durations)[len(durations) // 2], 2),
            "p99_duration_ms": round(sorted(durations)[int(len(durations) * 0.99)], 2),
            "avg_confidence": round(sum(confidences) / len(confidences), 3),
            "cache_hit_rate": round(cache_hits / len(cls._traces), 3),
            "retry_rate": round(retries / len(cls._traces), 3),
        }
