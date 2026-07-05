"""
Enterprise RAG System - Corrective RAG (CRAG)

================================================================================
CRAG 机制
================================================================================

Corrective RAG 是基于 Yan et al. (2024) 论文的实现。

核心思想：检索 → 评估质量 → 如果不满意 → 重新检索 → 再生成。

为什么需要 Corrective RAG？

问题：传统 RAG 假设检索到的文档都是相关的，但实际上：
1. 检索可能返回不相关的文档
2. 查询与文档可能有"词汇鸿沟"
3. 单一查询可能不够精确

CRAG 的解决方式：
1. 检索后评估质量（confidence 检查）
2. 如果质量低：
   a. 自动改写查询（Query Rewriter）
   b. 使用改写后的查询重新检索
   c. 合并两次检索结果
3. 如果仍不满意，最多重试 N 次
4. 最终用最好的结果生成答案

================================================================================
检索质量评估
================================================================================

评估维度：
1. 最高检索分数（top-1 score）
2. 平均检索分数
3. 分数分布（是否集中在前几个结果）
4. 语义覆盖度（检索结果的主题多样性）

低质量判定标准：
- top_score < threshold
- avg_score < threshold
- 结果数量太少
================================================================================
"""

from typing import List, Dict, Any, Optional, Tuple
import time

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger

from config.settings import get_settings
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import QueryRewriter
from rag.generator import AnswerGenerator
from utils.logger import get_logger
from utils.tracer import TraceContext

_log = get_logger(__name__)

# ─── Retrieval Quality Check Prompt ──────────────────────────

QUALITY_CHECK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个检索质量评估器。评估检索到的文档是否足以回答用户问题。

评估标准：
1. 相关性：文档内容是否与问题相关
2. 完整性：文档是否包含回答所需的信息
3. 准确性：文档信息是否可靠

输出 JSON 格式：
```json
{
  "score": 0.0-1.0,
  "relevant": true/false,
  "reason": "简短解释",
  "knowledge_gap": "如果 relevant=false，说明缺失什么信息"
}
```"""),
    ("user", """用户问题: {query}

检索到的文档:
{documents}

请评估检索质量。"""),
])


class CorrectiveRAG:
    """
    Corrective RAG 执行器

    完整流程：
    1. Cache check（Redis）
    2. Retrieve（Hybrid search）
    3. Evaluate quality
    4. If low quality → Rewrite query → Re-retrieve → Merge
    5. Generate answer
    6. Cache result

    状态机：
    ┌─────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
    │  Query  │ ──→ │ Retrieve │ ──→ │ Evaluate │ ──→ │ Generate │
    └─────────┘     └──────────┘     └──────────┘     └──────────┘
                         ↑                │
                         │   low quality  │
                         └── Rewrite ─────┘
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        query_rewriter: Optional[QueryRewriter] = None,
        answer_generator: Optional[AnswerGenerator] = None,
    ):
        self._retriever = hybrid_retriever
        self._rewriter = query_rewriter or QueryRewriter()
        self._generator = answer_generator or AnswerGenerator()
        self._settings = get_settings()
        self._llm: Optional[ChatOpenAI] = None

    @property
    def llm(self) -> ChatOpenAI:
        if self._llm is None:
            self._llm = ChatOpenAI(
                model=self._settings.LLM_MODEL,
                api_key=self._settings.LLM_API_KEY,
                base_url=self._settings.LLM_BASE_URL,
                temperature=0.0,
            )
        return self._llm

    def query(self, query: str, use_cache: bool = True) -> Dict[str, Any]:
        """
        Corrective RAG 主入口

        Args:
            query: 用户问题
            use_cache: 是否使用缓存

        Returns:
            Dict: {
                "answer": str,
                "sources": List[Dict],
                "confidence": float,
                "trace_id": str,
                "retry_count": int,
                "cache_hit": bool,
            }
        """
        trace = TraceContext.new_trace(query)
        trace_id = trace.trace_id
        _log.info(f"CRAG query [{trace_id}]: {query[:100]}")

        # Step 0: Cache check
        if use_cache:
            from utils.cache import get_cache
            cached = get_cache().get(query)
            if cached:
                _log.info(f"Cache HIT for query: {query[:50]}")
                trace.cache_hit = True
                trace.end_time = time.time()
                TraceContext.finish_trace(
                    answer=cached.get("answer", ""),
                    sources=cached.get("sources", []),
                    confidence=cached.get("confidence", 0.0),
                )
                from utils.tracer import TraceManager
                TraceManager.store(trace)
                cached["trace_id"] = trace_id
                cached["cache_hit"] = True
                return cached

        # Step 1-3: Retrieve → Evaluate → Correct (loop)
        final_docs, retry_count = self._retrieve_with_correction(query, trace)

        # Step 4: Generate
        result = self._generator.generate(query, final_docs)

        # Assemble result
        result["trace_id"] = trace_id
        result["retry_count"] = retry_count
        result["cache_hit"] = False

        # Step 5: Cache
        if use_cache:
            from utils.cache import get_cache
            get_cache().set(query, result)

        # Finish trace
        TraceContext.finish_trace(
            answer=result["answer"],
            sources=result.get("sources", []),
            confidence=result.get("confidence", 0.0),
        )
        trace.retry_count = retry_count
        from utils.tracer import TraceManager
        TraceManager.store(trace)

        return result

    def _retrieve_with_correction(
        self,
        query: str,
        trace,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        带纠正的检索循环

        Returns:
            (final_docs, retry_count)
        """
        max_retries = self._settings.CORRECTIVE_RAG_MAX_RETRIES
        threshold = self._settings.CORRECTIVE_RAG_CONFIDENCE_THRESHOLD
        all_docs: Dict[str, Dict] = {}  # 用于去重合并

        current_query = query
        retry_count = 0

        for attempt in range(max_retries + 1):
            # Retrieve
            node = TraceContext.add_node(
                f"retrieve_attempt_{attempt}",
                query=current_query[:100],
            )
            docs = self._retriever.search(current_query)
            TraceContext.finish_node(node, output={"result_count": len(docs)})

            # Merge（去重）
            for doc in docs:
                key = doc.get("chunk_id") or doc.get("text", "")[:100]
                if key not in all_docs:
                    all_docs[key] = doc

            # Evaluate quality
            quality_score, is_relevant, gap = self._evaluate_quality(query, docs)

            _log.info(
                f"CRAG attempt {attempt}: {len(docs)} docs, "
                f"quality={quality_score:.3f}, relevant={is_relevant}"
            )

            if is_relevant and quality_score >= threshold:
                _log.info(f"CRAG: retrieval quality OK (score={quality_score:.3f})")
                break

            if attempt < max_retries:
                # Rewrite query
                retry_count += 1
                _log.info(f"CRAG: low quality ({quality_score:.3f}), rewriting query (attempt {retry_count})")
                node = TraceContext.add_node("query_rewrite", attempt=retry_count)
                if gap:
                    current_query = self._rewriter.rewrite(
                        f"{query} (需要补充: {gap})", strategy="expansion"
                    )
                else:
                    current_query = self._rewriter.rewrite(query, strategy="expansion")
                TraceContext.finish_node(node, output={"rewritten_query": current_query[:100]})
            else:
                _log.warning(f"CRAG: max retries reached, using current results")

        # Convert merged docs to sorted list
        final_docs = sorted(
            all_docs.values(),
            key=lambda d: d.get("score", 0),
            reverse=True,
        )[:self._settings.RETRIEVAL_TOP_K]

        return final_docs, retry_count

    def _evaluate_quality(
        self,
        query: str,
        docs: List[Dict[str, Any]],
    ) -> Tuple[float, bool, str]:
        """
        评估检索质量

        使用 LLM 进行质量评估（更准确但更慢）。
        同时结合启发式规则（更快但更粗糙）。

        Returns:
            (quality_score, is_relevant, knowledge_gap)
        """
        # 启发式评估
        heuristic_score = self._heuristic_quality(docs)

        # 如果启发式已经很明确，直接返回
        if heuristic_score >= 0.8 and len(docs) >= 3:
            return heuristic_score, True, ""

        if heuristic_score <= 0.1 and len(docs) == 0:
            return 0.0, False, "No documents retrieved"

        # LLM 评估
        try:
            docs_text = "\n\n".join(
                f"[{i+1}] {d.get('section_title', '')}: {d.get('text', '')[:200]}"
                for i, d in enumerate(docs[:5])
            )
            messages = QUALITY_CHECK_PROMPT.format_messages(
                query=query,
                documents=docs_text,
            )
            response = self.llm.invoke(messages)
            content = response.content

            # 解析 JSON
            import re
            json_match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
            if json_match:
                import json
                result = json.loads(json_match.group(1))
                score = float(result.get("score", heuristic_score))
                relevant = bool(result.get("relevant", True))
                gap = str(result.get("knowledge_gap", ""))
                return max(score, heuristic_score * 0.5), relevant, gap

        except Exception as e:
            _log.warning(f"LLM quality evaluation failed: {e}")

        return heuristic_score, heuristic_score >= 0.3, ""

    def _heuristic_quality(self, docs: List[Dict[str, Any]]) -> float:
        """
        启发式检索质量评估

        规则：
        1. 结果数量（多有分）
        2. 最高分（高分好）
        3. 分数分布（集中好）
        """
        if not docs:
            return 0.0

        scores = [d.get("score", 0) for d in docs]
        count = len(docs)
        top_score = max(scores)
        avg_score = sum(scores) / count

        # 归一化（RRF score 通常在 0.02~0.15）
        score_norm = min(top_score * 5, 1.0) * 0.5
        avg_norm = min(avg_score * 8, 1.0) * 0.3
        count_norm = min(count / 5, 1.0) * 0.2

        return round(score_norm + avg_norm + count_norm, 4)
