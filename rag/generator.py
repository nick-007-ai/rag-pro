"""
Enterprise RAG System - Answer Generator

基于检索结果和 LLM 生成答案。

职责：
1. 构建 prompt（system + context + query）
2. 调用 LLM 生成答案
3. 返回结构化结果（answer + sources + confidence）

Prompt 设计原则：
- System prompt: 设定角色和行为约束
- Context: 结构化展示检索结果（保留 title, source）
- User query: 原始用户问题
- 要求引用来源
"""

from typing import List, Dict, Any, Optional
import json

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from loguru import logger

from config.settings import get_settings
from utils.logger import get_logger
from utils.tracer import TraceContext

_log = get_logger(__name__)

# ─── Prompt Templates ─────────────────────────────────────────

SYSTEM_PROMPT = """你是一个企业知识库的智能助手。你的回答基于公司内部文档和知识库。

核心规则：
1. 只基于提供的上下文回答，不要编造信息
2. 如果上下文不足以回答，明确说"根据现有文档，无法确定..."
3. 回答要结构化：先给结论，再给细节
4. 引用具体来源（文档标题、章节）
5. 使用中文回答（除非用户使用其他语言）

回答格式：
【结论】
一句话总结

【详细解答】
基于上下文的详细说明

【参考来源】
- 文档A - 章节B：相关内容摘要"""

USER_PROMPT_TEMPLATE = """基于以下上下文信息，回答用户的问题。

## 参考文档上下文

{context}

## 用户问题

{query}

请遵循系统指令中的格式要求回答。"""


class AnswerGenerator:
    """
    基于 RAG 的答案生成器

    流程：
    1. 将检索结果格式化为上下文
    2. 构建 ChatPromptTemplate
    3. 调用 LLM 生成答案
    4. 计算置信度
    """

    def __init__(self):
        self._settings = get_settings()
        self._llm: Optional[ChatOpenAI] = None
        self._prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("user", USER_PROMPT_TEMPLATE),
        ])

    @property
    def llm(self) -> ChatOpenAI:
        if self._llm is None:
            self._llm = ChatOpenAI(
                model=self._settings.LLM_MODEL,
                api_key=self._settings.LLM_API_KEY,
                base_url=self._settings.LLM_BASE_URL,
                temperature=0.3,
                max_tokens=2048,
            )
            _log.info(f"LLM initialized: model={self._settings.LLM_MODEL}")
        return self._llm

    def generate(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        生成答案

        Args:
            query: 用户问题
            retrieved_docs: 检索结果

        Returns:
            Dict: {
                "answer": str,
                "sources": List[Dict],
                "confidence": float,
            }
        """
        if not retrieved_docs:
            return {
                "answer": "未找到相关文档，无法回答该问题。请尝试修改查询或上传相关文档。",
                "sources": [],
                "confidence": 0.0,
            }

        # Trace
        node = TraceContext.add_node(
            "llm_generation",
            doc_count=len(retrieved_docs),
        )

        # 构建上下文
        context = self._format_context(retrieved_docs)

        # 构建 prompt
        messages = self._prompt.format_messages(
            context=context,
            query=query,
        )

        try:
            # 调用 LLM
            response = self.llm.invoke(messages)
            answer = response.content

            # 计算置信度
            confidence = self._calculate_confidence(retrieved_docs)

            # 格式化来源
            sources = self._format_sources(retrieved_docs)

            _log.info(
                f"Answer generated: len={len(answer)}, "
                f"confidence={confidence:.3f}, sources={len(sources)}"
            )
            TraceContext.finish_node(
                node,
                output={"answer_length": len(answer), "confidence": confidence},
            )

            return {
                "answer": answer,
                "sources": sources,
                "confidence": confidence,
            }

        except Exception as e:
            _log.error(f"LLM generation failed: {e}")
            TraceContext.finish_node(node, error=str(e))
            return {
                "answer": f"生成回答时出错: {str(e)}",
                "sources": self._format_sources(retrieved_docs),
                "confidence": 0.0,
            }

    def _format_context(self, docs: List[Dict[str, Any]]) -> str:
        """格式化检索结果为 prompt context"""
        parts = []
        for i, doc in enumerate(docs, 1):
            title = doc.get("full_title") or doc.get("section_title") or "未知文档"
            source = doc.get("source_file", "未知来源")
            text = doc.get("text", "")

            parts.append(
                f"[{i}] 来源: {source}\n"
                f"    章节: {title}\n"
                f"    内容: {text[:800]}"  # 截断过长文本
            )

        return "\n\n".join(parts)

    def _format_sources(self, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """格式化来源信息"""
        sources = []
        seen = set()
        for doc in docs:
            source_key = (doc.get("source_file", ""), doc.get("full_title", ""))
            if source_key in seen:
                continue
            seen.add(source_key)
            sources.append({
                "file": doc.get("source_file", ""),
                "title": doc.get("full_title", ""),
                "section": doc.get("section_title", ""),
                "score": round(doc.get("score", 0), 4),
                "text_preview": doc.get("text", "")[:200],
            })
        return sources

    def _calculate_confidence(self, docs: List[Dict[str, Any]]) -> float:
        """
        计算置信度

        基于：
        1. 检索结果的平均分数
        2. 最高分数的分布
        3. 结果数量

        Returns:
            float: 0.0 ~ 1.0
        """
        if not docs:
            return 0.0

        scores = [d.get("score", 0) for d in docs]

        # 归一化（简单版本）
        max_score = max(scores) if scores else 0
        avg_score = sum(scores) / len(scores) if scores else 0

        # 综合：最高分占 60%，平均分占 30%，数量 10%
        score_conf = min(max_score * 2, 1.0) * 0.6  # RRF score 通常在 0.02~0.15
        avg_conf = min(avg_score * 3, 1.0) * 0.3
        count_conf = min(len(docs) / 5, 1.0) * 0.1  # 至少 5 个结果满分

        return round(score_conf + avg_conf + count_conf, 4)
