"""
Enterprise RAG System - Reranker & Query Rewriter

模块职责：
1. CrossEncoderReranker: 使用 Cross-encoder 对候选结果精排
2. QueryRewriter: 优化用户查询（query expansion, query decomposition）

================================================================================
为什么需要 Reranker？
================================================================================

Hybrid Search (RRF/Weighted) 的排序基于"无监督"的融合分数：
- Dense score: query-document 的向量相似度（bi-encoder）
- Sparse score: BM25 关键词匹配分数
- RRF: 排名的倒数之和（不直接建模相关性）

这些分数都是"代理指标"，不是"真正的相关性"。

Cross-encoder reranker：
- 输入: (query, document) pair
- 输出: 相关性分数
- 直接建模 query-document 的相关性
- 比 bi-encoder 更精确（但更慢）

策略：
- Hybrid search 取 top_k × 3 候选 → Cross-encoder 精排 → 返回 top_k
- 在候选集上 rerank，不在全量上（效率权衡）

================================================================================
为什么需要 Query Rewriter？
================================================================================

用户的原始查询可能：
- 太短/模糊："怎么用？"
- 用词不专业："那个蓝色的东西"
- 缺少上下文

Query Rewriter 优化：
1. Query Expansion: 扩展同义词/相关术语
2. Query Decomposition: 复杂问题拆成子问题
3. Hypothetical Document Embedding (HyDE): 生成假设答案再检索
================================================================================
"""

from typing import List, Dict, Any, Optional, Tuple
import hashlib

from langchain_core.documents import Document
from loguru import logger

from utils.logger import get_logger

_log = get_logger(__name__)


class Reranker:
    """
    重排序器基类

    所有 reranker 的抽象接口。
    """

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        对候选文档重新排序

        Args:
            query: 用户查询
            documents: 候选文档列表
            top_k: 返回数量

        Returns:
            List[Dict]: 重排序后的文档列表
        """
        raise NotImplementedError


class CrossEncoderReranker(Reranker):
    """
    Cross-encoder 精排器

    使用 sentence-transformers 的 cross-encoder 模型：
    - BAAI/bge-reranker-base (中文)
    - BAAI/bge-reranker-v2-m3 (多语言)
    - cross-encoder/ms-marco-MiniLM-L-6-v2 (英文)

    工作原理：
    1. 将 (query, document) pair 输入 cross-encoder
    2. Cross-encoder 通过 attention 直接建模 query-document 交互
    3. 输出相关性分数（0~1）

    为什么比 bi-encoder 精确？
    - Bi-encoder: query 和 document 分别编码，交互只在最后的点积
    - Cross-encoder: query 和 document 一起编码，全程 attention 交互
    - 代价：慢 10-100x（因此只在候选集上使用）
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self._model_name = model_name
        self._model = None
        _log.info(f"CrossEncoderReranker: model={model_name}")

    @property
    def model(self):
        """延迟加载 cross-encoder"""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self._model_name, max_length=512)
                _log.info(f"CrossEncoder loaded: {self._model_name}")
            except ImportError:
                _log.warning("sentence-transformers not available, using score-based rerank")
                self._model = False
            except Exception as e:
                _log.warning(f"CrossEncoder load failed: {e}")
                self._model = False
        return self._model if self._model is not False else None

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Cross-encoder 精排

        Args:
            query: 用户查询
            documents: 候选文档
            top_k: 返回数量

        Returns:
            List[Dict]: 按 cross-encoder 分数降序排列
        """
        if not documents:
            return []

        model = self.model
        if model is None:
            # 降级：保持原顺序
            _log.debug("CrossEncoder unavailable, returning as-is")
            return documents[:top_k]

        # 准备 (query, doc) pairs
        pairs = [(query, doc["text"][:500]) for doc in documents]

        # 调用 cross-encoder
        try:
            scores = model.predict(pairs, show_progress_bar=False)
        except Exception as e:
            _log.warning(f"CrossEncoder predict failed: {e}")
            return documents[:top_k]

        # 按分数排序
        for doc, score in zip(documents, scores):
            doc["rerank_score"] = float(score)
            doc["score"] = float(score)  # 覆盖原始分数

        ranked = sorted(documents, key=lambda d: d.get("rerank_score", 0), reverse=True)
        _log.info(f"CrossEncoder rerank: {len(documents)} → {top_k} (top_score={ranked[0].get('rerank_score', 0):.3f})")
        return ranked[:top_k]


class QueryRewriter:
    """
    查询改写器

    优化用户查询以提高检索质量：

    策略 1 - Query Expansion（查询扩展）:
      用户: "怎么部署"
      扩展: "部署 安装 配置 Docker docker-compose 生产环境"

    策略 2 - HyDE (Hypothetical Document Embedding):
      用户: "Milvus 怎么扩容"
      假设答案: "Milvus 支持水平扩容，通过增加 data node 和 query node 实现..."
      用假设答案检索（可能比原始 query 更匹配文档风格）

    策略 3 - Step-back Prompting:
      用户: "BM25BuiltInFunction 的 k1 参数是什么"
      退回: "BM25 算法的参数配置"（更通用，召回更多相关文档）
    """

    def __init__(self):
        self._llm = None

    @property
    def llm(self):
        """延迟加载 LLM"""
        if self._llm is None:
            try:
                from langchain_openai import ChatOpenAI
                from config.settings import get_settings
                s = get_settings()
                self._llm = ChatOpenAI(
                    model=s.LLM_MODEL,
                    api_key=s.LLM_API_KEY,
                    base_url=s.LLM_BASE_URL,
                    temperature=0.0,
                )
            except Exception as e:
                _log.warning(f"LLM load failed: {e}")
                self._llm = False
        return self._llm if self._llm is not False else None

    def rewrite(self, query: str, strategy: str = "expansion") -> str:
        """
        改写查询

        Args:
            query: 原始查询
            strategy: "expansion" | "hyde" | "step_back" | "none"

        Returns:
            str: 改写后的查询
        """
        if strategy == "none":
            return query

        llm = self.llm
        if llm is None:
            _log.debug("LLM unavailable for query rewrite, returning original")
            return query

        try:
            if strategy == "expansion":
                return self._expand_query(query, llm)
            elif strategy == "hyde":
                return self._hyde_rewrite(query, llm)
            elif strategy == "step_back":
                return self._step_back_rewrite(query, llm)
            else:
                return query
        except Exception as e:
            _log.warning(f"Query rewrite failed: {e}")
            return query

    def _expand_query(self, query: str, llm) -> str:
        """查询扩展：添加同义词和相关术语"""
        prompt = f"""将以下查询扩展为更丰富的检索关键词。保持原意，添加同义词、相关术语和可能的文档表达方式。

原始查询: {query}

扩展查询（仅输出扩展后的文本，不要解释）:"""
        result = llm.invoke(prompt)
        expanded = result.content.strip()
        _log.debug(f"Query expanded: {query[:50]} → {expanded[:100]}")
        return expanded

    def _hyde_rewrite(self, query: str, llm) -> str:
        """HyDE：生成假设答案"""
        prompt = f"""请用一段话回答以下问题。不需要完全准确，只需要生成一个"看起来像正确答案"的段落，用于检索相关文档。

问题: {query}

假设答案:"""
        result = llm.invoke(prompt)
        hyde = result.content.strip()
        _log.debug(f"HyDE rewrite: {query[:50]} → {hyde[:100]}")
        return hyde

    def _step_back_rewrite(self, query: str, llm) -> str:
        """Step-back：退到更通用的层面"""
        prompt = f"""将以下具体查询改写为更通用、更宽泛的查询，以检索到更多相关背景文档。

具体查询: {query}

通用查询:"""
        result = llm.invoke(prompt)
        stepped = result.content.strip()
        _log.debug(f"Step-back rewrite: {query[:50]} → {stepped[:100]}")
        return stepped

    def rewrite_multi(self, query: str) -> List[str]:
        """
        多策略改写（返回多个版本，用于多路检索融合）

        Returns:
            List[str]: [原查询, expansion版本, hyde版本, step_back版本]
        """
        versions = [query]
        for strategy in ["expansion", "hyde", "step_back"]:
            try:
                rewritten = self.rewrite(query, strategy)
                if rewritten != query:
                    versions.append(rewritten)
            except Exception:
                pass
        return versions
