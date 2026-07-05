"""
Enterprise RAG System - Semantic Chunker (Phase 2)

第二阶段切分：基于语义相似度的自适应切分。

核心原理：
1. 计算相邻句子的 embedding 相似度
2. 在相似度骤降处（breakpoint）切割
3. 使用 percentile 阈值自动适应不同文档

为什么需要 Semantic Chunking？
- 结构切分依赖于显式标题（Markdown）或启发式规则（TXT/PDF）
- 但很多文档结构混乱或标题不准确
- Semantic Chunking 通过语义相似度找到"真正的话题转换点"
- 保证每个 chunk 内部语义连贯，chunk 之间语义分离

实现基于 LangChain SemanticChunker，参数:
- breakpoint_threshold_type = "percentile"
- breakpoint_threshold_amount = 95.0 (top 5% 差异最大的点切割)
"""

from typing import List, Optional, Dict, Any

from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker as LangChainSemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from loguru import logger

from config.settings import get_settings
from utils.logger import get_logger

_log = get_logger(__name__)


class SemanticChunker:
    """
    语义切分器（第二阶段）

    在结构切分的基础上，对每个 chunk 进一步检查是否需要语义切分。

    使用场景：
    - 长 section 被结构切分后，仍可能混合多个子主题
    - Semantic Chunker 在语义边界处进一步细分
    - 确保最终 chunk 不仅结构合理，语义也内聚

    为什么使用 percentile 而不是 absolute threshold？
    - absolute threshold 需要对不同领域的文档调参
    - percentile 自适应：始终在差异最大的 top N% 处切割
    - 避免过碎（threshold 太低）或切不到位（threshold 太高）
    """

    def __init__(self):
        self._settings = get_settings()
        self._chunker: Optional[LangChainSemanticChunker] = None
        self._embeddings: Optional[HuggingFaceEmbeddings] = None

    @property
    def chunker(self) -> LangChainSemanticChunker:
        """延迟初始化 SemanticChunker（embedding 模型加载较重）"""
        if self._chunker is None:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self._settings.EMBEDDING_MODEL_NAME,
                model_kwargs={"device": self._settings.EMBEDDING_DEVICE},
                encode_kwargs={
                    "normalize_embeddings": True,
                    "batch_size": self._settings.EMBEDDING_BATCH_SIZE,
                },
            )
            self._chunker = LangChainSemanticChunker(
                embeddings=self._embeddings,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=self._settings.SEMANTIC_CHUNK_BREAKPOINT_THRESHOLD,
                buffer_size=1,         # 使用相邻句子的差异
                add_start_index=True,  # 记录 chunk 在原文档中的位置
            )
            _log.info(
                f"SemanticChunker initialized: "
                f"threshold=percentile/{self._settings.SEMANTIC_CHUNK_BREAKPOINT_THRESHOLD}"
            )
        return self._chunker

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        对 structural chunk 结果进行语义切分。

        只在 chunk 较大时进行语义切分，避免对小 chunk 的过度切分。

        Args:
            documents: 结构切分后的 Document 列表

        Returns:
            List[Document]: 语义切分后的 Document 列表
        """
        all_chunks: List[Document] = []
        semantic_split_count = 0

        for doc in documents:
            content = doc.page_content
            metadata = doc.metadata

            # 小 chunk 不需要语义切分
            if len(content) < 200:
                all_chunks.append(Document(
                    page_content=content,
                    metadata={**metadata, "chunk_type": "semantic", "semantic_split": False},
                ))
                continue

            try:
                # 使用 SemanticChunker 进行切分
                sub_docs = self.chunker.split_documents([doc])
                if len(sub_docs) > 1:
                    semantic_split_count += 1
                    _log.debug(
                        f"Semantic split: 1→{len(sub_docs)} chunks | "
                        f"section={metadata.get('full_title', 'N/A')[:80]}"
                    )

                # 更新元数据
                for i, sub_doc in enumerate(sub_docs):
                    sub_doc.metadata.update({
                        **metadata,
                        "chunk_type": "semantic",
                        "semantic_split": len(sub_docs) > 1,
                        "chunk_index": i,
                        "total_chunks_in_section": len(sub_docs),
                        "semantic_split_info": {
                            "breakpoint_threshold_type": "percentile",
                            "breakpoint_threshold_amount": self._settings.SEMANTIC_CHUNK_BREAKPOINT_THRESHOLD,
                        },
                    })
                    all_chunks.append(sub_doc)

            except Exception as e:
                _log.warning(f"SemanticChunker failed: {e}, keeping original chunk")
                all_chunks.append(Document(
                    page_content=content,
                    metadata={**metadata, "chunk_type": "semantic", "semantic_split": False, "semantic_error": str(e)},
                ))

        # 统计
        sizes = [len(c.page_content) for c in all_chunks]
        if sizes:
            _log.info(
                f"SemanticChunker: {len(documents)}→{len(all_chunks)} chunks | "
                f"semantic splits: {semantic_split_count} | "
                f"avg={sum(sizes)/len(sizes):.0f} chars, "
                f"min={min(sizes)}, max={max(sizes)}"
            )

        return all_chunks

    def get_breakpoint_debug_info(self, document: Document) -> Dict[str, Any]:
        """
        调试接口：显示 Semantic Chunker 的切分决策过程
        """
        try:
            sub_docs = self.chunker.split_documents([document])
            return {
                "original_length": len(document.page_content),
                "num_chunks": len(sub_docs),
                "chunk_sizes": [len(d.page_content) for d in sub_docs],
                "split_positions": [],
                "threshold_type": "percentile",
                "threshold": self._settings.SEMANTIC_CHUNK_BREAKPOINT_THRESHOLD,
            }
        except Exception as e:
            return {"error": str(e)}
