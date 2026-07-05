"""
Enterprise RAG System - Hybrid Retriever

混合检索：Dense (向量) + Sparse (BM25) → RRF / Weighted Ranker 融合。

================================================================================
设计哲学：为什么 Hybrid Search 是必须的？
================================================================================

单独使用 Dense 或 Sparse 各有短板：

Dense (向量检索):
  ✔ 语义匹配： "如何部署" ↔ "安装指南"
  ✔ 跨语言： 中文查询 ↔ 英文文档
  ✘ 精确匹配弱： "K8s 1.30" 可能匹配到 "K8s 1.28"
  ✘ 对低频术语不敏感

Sparse (BM25):
  ✔ 精确关键词： "BM25BuiltInFunction" 精确匹配
  ✔ 低频术语权重高： 技术术语匹配精准
  ✘ 无语义理解： "跑不起来" ≠ "启动失败"
  ✘ 词汇不匹配（vocabulary mismatch）

Hybrid = Dense + Sparse:
  ✔ 优势互补： 语义 + 精确
  ✔ 提高召回率： 不会因为单一检索方式的短板漏掉结果
  ✔ 工业界标配： Google/Bing, Weaviate, Elasticsearch 都采用

================================================================================
RRF vs WeightedRanker
================================================================================

RRF (Reciprocal Rank Fusion):
  score(d) = Σ 1/(k + rank_i(d))

  优点：
  - 不需要调权重参数（对 ranking scale 不敏感）
  - 自动平衡 dense 和 sparse 的贡献
  - RRF k=60 经过大量实验验证为最优

  适用场景：
  - 不确定 dense 和 sparse 哪个更重要
  - 通用知识库搜索

WeightedRanker:
  score(d) = w_dense × score_dense(d) + w_sparse × score_sparse(d)

  优点：
  - 显式控制权重
  - 可根据业务场景调整

  适用场景：
  - 技术文档（sparse weight ↑）：关键词匹配更重要
  - FAQ 问答（dense weight ↑）：语义理解更重要
  - 可 A/B 测试调优
================================================================================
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


class HybridRetriever:
    """
    混合检索器

    检索流程:
    1. Embed query → dense vector
    2. 同时发起 Dense ANN search + Sparse BM25 search
    3. RRF / WeightedRanker 融合排序
    4. 返回 top_k 结果

    设计要点：
    - Dense 和 Sparse 都多取一些候选 (top_k × 2)，给 RRF 更大的融合空间
    - RRF k=60 是推荐值
    - Weighted Ranker dense_weight=0.6, sparse_weight=0.4（偏语义）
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
        use_rrf: bool = True,
        rrf_k: Optional[int] = None,
        dense_weight: Optional[float] = None,
        sparse_weight: Optional[float] = None,
        filter_category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        混合检索

        Args:
            query: 查询文本
            top_k: 返回数量
            use_rrf: True=RRF, False=WeightedRanker
            rrf_k: RRF 的 k 参数
            dense_weight: WeightedRanker dense 权重
            sparse_weight: WeightedRanker sparse 权重
            filter_category: 分类过滤

        Returns:
            List[Dict]: 融合排序后的结果
        """
        top_k = top_k or self._settings.RETRIEVAL_TOP_K
        rrf_k = rrf_k or self._settings.RRF_K
        dense_weight = dense_weight or self._settings.HYBRID_DENSE_WEIGHT
        sparse_weight = sparse_weight or self._settings.HYBRID_SPARSE_WEIGHT

        # Trace
        trace = TraceContext.get_current_trace()
        node = TraceContext.add_node(
            "hybrid_search",
            top_k=top_k,
            ranker="RRF" if use_rrf else "Weighted",
            rrf_k=rrf_k,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )

        # 构建过滤表达式
        filter_expr = None
        if filter_category:
            filter_expr = f'category == "{filter_category}"'

        # Embed query
        query_vector = self._embedder.embed_query(query)

        # Hybrid search
        try:
            results = self._milvus.hybrid_search(
                query_vector=query_vector,
                query_text=query,
                top_k=top_k,
                use_rrf=use_rrf,
                rrf_k=rrf_k,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
                filter_expr=filter_expr,
            )
        except Exception as e:
            _log.error(f"Hybrid search failed: {e}")
            TraceContext.finish_node(node, error=str(e))
            return []

        # Log
        ranker_name = f"RRF(k={rrf_k})" if use_rrf else f"Weighted(d={dense_weight},s={sparse_weight})"
        top_scores_str = ", ".join(f"{r['score']:.3f}" for r in results[:3])
        _log.info(
            f"Hybrid search [{ranker_name}]: {len(results)} results | top_scores=[{top_scores_str}]"
        )
        TraceContext.finish_node(
            node,
            output={
                "result_count": len(results),
                "top_score": results[0]["score"] if results else 0,
            },
        )

        return results

    def search_with_rerank(
        self,
        query: str,
        top_k: int = 10,
        candidate_multiplier: int = 3,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        带重排序的混合检索

        流程:
        1. Hybrid search 取 top_k × multiplier 候选
        2. Cross-encoder reranker 精排
        3. 返回 top_k

        这样做的理由：
        - Hybrid search 的融合分数是"无监督"的
        - Cross-encoder 可以直接计算 query-document 的相关性
        - 在候选集上 rerank 比全量 rerank 更高效
        """
        candidates = self.search(
            query=query,
            top_k=top_k * candidate_multiplier,
            **kwargs,
        )

        if not candidates:
            return []

        from retrieval.reranker import CrossEncoderReranker
        reranker = CrossEncoderReranker()

        # Rerank
        node = TraceContext.add_node("rerank", candidate_count=len(candidates))
        try:
            ranked = reranker.rerank(query=query, documents=candidates, top_k=top_k)
            TraceContext.finish_node(node, output={"final_count": len(ranked)})
            return ranked
        except Exception as e:
            _log.warning(f"Rerank failed ({e}), returning hybrid results as-is")
            TraceContext.finish_node(node, output={"final_count": len(candidates), "error": str(e)})
            return candidates[:top_k]
