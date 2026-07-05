"""
Enterprise RAG System - Sparse Retriever (BM25)

基于 Milvus 内置 BM25 的关键词检索。

为什么需要 Sparse Retrieval？

1. 精确匹配：
   - Dense 检索可能漏掉精确的关键词匹配
   - 例如：查询 "Kubernetes v1.30" 需要精确匹配版本号
   - BM25 可以精确定位包含 "Kubernetes v1.30" 的文档

2. 低频词：
   - 技术术语（如 "HNSW", "BM25BuiltInFunction"）在语料中低频
   - BM25 的 IDF 会给这些词很高的权重
   - Dense 模型可能没有充分训练这些领域术语

3. 互补性：
   - Dense: 语义相似（"怎么装" ↔ "安装指南"）
   - Sparse: 关键词匹配（"Docker" ↔ 包含 "Docker" 的文档）
   - Hybrid 结合两者优势

为什么使用 Milvus Built-in BM25 而不是客户端 BM25？

优点：
- 服务端统一计算：不需要客户端维护 BM25 模型
- 数据和索引一致性：BM25 参数与数据绑定，不会不同步
- 原生 hybrid_search：与 dense 在同一个 query 中融合
- 零维护：Milvus 自动处理 BM25 向量的生成和索引
"""

from typing import List, Dict, Any, Optional
import time

from loguru import logger

from config.settings import get_settings
from vectorstore.milvus_client import MilvusClientManager
from utils.logger import get_logger
from utils.tracer import TraceContext

_log = get_logger(__name__)


class SparseRetriever:
    """
    Sparse (BM25) 检索器

    BM25 分数计算：
    score(d, q) = Σ IDF(qi) × (f(qi,d) × (k1 + 1)) / (f(qi,d) + k1 × (1 - b + b × |d|/avgdl))

    其中：
    - k1=1.5: 词频饱和度参数（1.2~2.0，越大越强调词频）
    - b=0.75: 文档长度归一化（0~1，越大越惩罚长文档）
    - IDF: 逆文档频率（由 Milvus 自动计算）
    """

    def __init__(self, milvus_manager: MilvusClientManager):
        self._milvus = milvus_manager
        self._settings = get_settings()

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        BM25 关键词检索

        Args:
            query: 原始查询文本（Milvus BM25 Function 自动转为 sparse vector）
            top_k: 返回数量
            filter_category: 分类过滤

        Returns:
            List[Dict]: 检索结果
        """
        top_k = top_k or self._settings.RETRIEVAL_TOP_K

        # Trace
        node = TraceContext.add_node("sparse_search", top_k=top_k, category=filter_category)

        # 构建过滤表达式
        filter_expr = None
        if filter_category:
            filter_expr = f'category == "{filter_category}"'

        try:
            results = self._milvus.sparse_search(
                query_text=query,
                top_k=top_k,
                filter_expr=filter_expr,
            )
        except Exception as e:
            _log.error(f"Sparse search failed: {e}")
            TraceContext.finish_node(node, error=str(e))
            return []

        # Log
        top_scores_str = ", ".join(f"{r['score']:.3f}" for r in results[:3])
        _log.info(
            f"BM25 search: {len(results)} results | top_scores=[{top_scores_str}]"
        )
        TraceContext.finish_node(
            node,
            output={"result_count": len(results), "top_score": results[0]["score"] if results else 0},
        )

        return results
