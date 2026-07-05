"""
Enterprise RAG System - Dense Retriever

基于 BGE embedding 的向量相似度检索。

使用场景：
- 语义匹配：用户问"怎么部署" ↔ 文档"安装指南"
- 跨语言检索：中文查询 ↔ 英文文档（BGE 支持多语言）
- 模糊匹配：用户问"跑不起来" ↔ 文档"故障排除"

技术栈：
- Embedding: BAAI/bge-small-zh-v1.5 (512d)
- Index: Milvus HNSW (IP metric)
- Search: ef=128, nprobe=16
"""

from typing import List, Dict, Any, Optional
import time

from loguru import logger

from config.settings import get_settings
from embedding.embedder import EmbeddingManager
from vectorstore.milvus_client import MilvusClientManager
from utils.logger import get_logger
from utils.tracer import TraceContext

_log = get_logger(__name__)


class DenseRetriever:
    """
    Dense (向量) 检索器

    搜索流程:
    1. Embed query → dense vector
    2. Milvus HNSW ANN search
    3. 返回 top_k 结果（带 similarity score）
    """

    def __init__(
        self,
        milvus_manager: MilvusClientManager,
        embedder: EmbeddingManager,
    ):
        self._milvus = milvus_manager
        self._embedder = embedder
        self._settings = get_settings()

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Dense 检索

        Args:
            query: 查询文本
            top_k: 返回数量（默认使用配置值）
            filter_category: 分类过滤（如 "technical", "manual"）

        Returns:
            List[Dict]: 检索结果，每项包含 text, score, metadata 等
        """
        top_k = top_k or self._settings.RETRIEVAL_TOP_K

        # Trace
        trace = TraceContext.get_current_trace()
        node = TraceContext.add_node("dense_search", top_k=top_k, category=filter_category)

        # 构建过滤表达式
        filter_expr = None
        if filter_category:
            filter_expr = f'category == "{filter_category}"'

        # Embed query
        start = time.time()
        query_vector = self._embedder.embed_query(query)
        embed_time = (time.time() - start) * 1000
        _log.debug(f"Query embedded in {embed_time:.2f}ms | dim={len(query_vector)}")

        # Search
        try:
            results = self._milvus.dense_search(
                query_vector=query_vector,
                top_k=top_k,
                filter_expr=filter_expr,
            )
        except Exception as e:
            _log.error(f"Dense search failed: {e}")
            TraceContext.finish_node(node, error=str(e))
            return []

        # Log
        top_scores_str = ", ".join(f"{r['score']:.3f}" for r in results[:3])
        _log.info(
            f"Dense search: {len(results)} results | top_scores=[{top_scores_str}]"
        )
        TraceContext.finish_node(
            node,
            output={"result_count": len(results), "top_score": results[0]["score"] if results else 0},
        )

        return results
