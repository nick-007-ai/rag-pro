"""
Enterprise RAG System - Structural Chunker (Phase 1)

第一阶段切分：基于文档结构（标题/段落）进行切分。

核心原则：
1. 不跨 section 切割——每个 chunk 必须属于同一个 parsed section
2. 优先在段落边界切割
3. 保留结构元数据（full_title, section_id, level 等）
4. 大小控制在 chunk_size 附近，但宁可偏小也不跨主题
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger
from utils.logger import get_logger

_log = get_logger(__name__)


@dataclass
class ChunkConfig:
    """切分配置"""
    chunk_size: int = 512       # 目标 chunk 大小（字符数）
    chunk_overlap: int = 50     # 重叠字符数
    min_chunk_size: int = 100   # 最小 chunk 大小（太小的合并到相邻 chunk）
    max_chunk_size: int = 1024  # 最大 chunk 大小（超过则强制切割）
    keep_separator: bool = True # 保留分隔符


class StructuralChunker:
    """
    结构感知切分器

    策略：
    1. 如果 section 内容 <= chunk_size：作为一个完整的 chunk
    2. 如果 section 内容 > chunk_size：在段落边界使用 RecursiveCharacterTextSplitter 切割
    3. 小块（< min_chunk_size）合并到前一个 chunk
    4. 每个 chunk 继承 section 的结构元数据

    为什么先做结构切分？
    - 保证语义完整：同一个 section 的内容属于同一个主题
    - 避免"跨主题污染"：一个 chunk 不会混合两个不相关的 section
    - 保留层级信息：chunk 知道自己属于哪个 section
    """

    def __init__(self, config: Optional[ChunkConfig] = None):
        self.config = config or ChunkConfig()
        # 内部分句器——用于 section 内部的细分
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            separators=["\n\n", "\n", "。", ".", "！", "!", "？", "?", "；", ";", " ", ""],
            keep_separator=self.config.keep_separator,
        )

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        对一系列 Document（通常是 parsed sections）进行结构切分。

        Args:
            documents: 已解析的 section Document 列表（每个带有 section_id, title 等元数据）

        Returns:
            List[Document]: chunk 后的 Document 列表
        """
        all_chunks: List[Document] = []

        for doc in documents:
            chunks = self._chunk_one(doc)
            all_chunks.extend(chunks)

        # 后处理：合并过小的 chunk
        all_chunks = self._merge_small_chunks(all_chunks)

        _log.info(f"StructuralChunker: {len(documents)} sections → {len(all_chunks)} chunks")
        return all_chunks

    def _chunk_one(self, document: Document) -> List[Document]:
        """对单个 section Document 进行切分"""
        content = document.page_content
        metadata = document.metadata

        # 小于目标大小 → 直接作为一个 chunk
        if len(content) <= self.config.chunk_size:
            return [Document(
                page_content=content,
                metadata={
                    **metadata,
                    "chunk_type": "structural",
                    "chunk_index": 0,
                    "total_chunks_in_section": 1,
                },
            )]

        # 大于目标大小 → 使用 text_splitter 在段落边界切分
        sub_chunks = self._text_splitter.split_text(content)

        documents = []
        for i, sub_content in enumerate(sub_chunks):
            doc = Document(
                page_content=sub_content,
                metadata={
                    **metadata,
                    "chunk_type": "structural",
                    "chunk_index": i,
                    "total_chunks_in_section": len(sub_chunks),
                },
            )
            documents.append(doc)

        return documents

    def _merge_small_chunks(self, chunks: List[Document]) -> List[Document]:
        """
        合并过小的 chunk。

        策略：如果 chunk 小于 min_chunk_size，且和前一个 chunk 属于同一个 section，
        则合并到前一个 chunk。
        """
        if len(chunks) <= 1:
            return chunks

        merged: List[Document] = []
        buffer: Optional[Document] = None

        for chunk in chunks:
            if len(chunk.page_content) < self.config.min_chunk_size:
                # 小块：合并到 buffer
                if buffer is None:
                    buffer = chunk
                else:
                    buffer = self._merge_pair(buffer, chunk)
            else:
                if buffer is not None:
                    # 检查是否属于同一个 section
                    if buffer.metadata.get("section_id") == chunk.metadata.get("section_id"):
                        buffer = self._merge_pair(buffer, chunk)
                        continue
                    else:
                        merged.append(buffer)
                        buffer = None
                buffer = chunk

        if buffer is not None:
            merged.append(buffer)

        # 检查合并后的 chunk 是否超过最大限制
        final: List[Document] = []
        for chunk in merged:
            if len(chunk.page_content) > self.config.max_chunk_size:
                # 强制再切
                sub = self._text_splitter.split_documents([chunk])
                final.extend(sub)
            else:
                final.append(chunk)

        return final

    def _merge_pair(self, a: Document, b: Document) -> Document:
        """合并两个 Document"""
        return Document(
            page_content=a.page_content + "\n\n" + b.page_content,
            metadata={
                **a.metadata,
                "chunk_index": a.metadata.get("chunk_index", 0),
                "merged_from": f"{a.metadata.get('chunk_index', 0)}+{b.metadata.get('chunk_index', 0)}",
            },
        )
