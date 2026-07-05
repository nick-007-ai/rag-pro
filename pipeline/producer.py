"""
Enterprise RAG System - Producer (Ingestion Pipeline)

Producer 职责：
1. 加载文档（ingestion.DocumentLoader）
2. 解析结构（parsing.MarkdownParser / StructureParser）
3. 结构切分（chunking.StructuralChunker）
4. 语义切分（chunking.SemanticChunker）
5. Embedding（embedding.EmbeddingManager）
6. 将处理好的 record 推入 queue

设计理由（为什么 Producer-Consumer 架构？）:

1. 解耦 I/O 和计算：
   - Producer 做 CPU 密集型工作（parsing, chunking, embedding）
   - Consumer 做网络 I/O（Milvus insert）
   - 分离后各自可以独立扩展

2. Queue Buffer 防 OOM：
   - 通过 max_queue_size 控制内存占用
   - Producer 在 queue 满时阻塞，防止无限堆积

3. 支持中断恢复：
   - 每个文件处理完立即入队
   - Consumer 批量 flush 到 Milvus
   - 中断后可以从断点继续

4. 并行处理：
   - 多个 Producer 进程可以并行处理不同文件
   - 单个 Consumer 批量写入保证顺序
"""

import os
import time
import hashlib
import multiprocessing as mp
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain_core.documents import Document
from loguru import logger

from config.settings import get_settings
from ingestion.loader import DocumentLoader
from parsing.markdown_parser import MarkdownParser
from parsing.structure_parser import StructureParser
from chunking.structural_chunker import StructuralChunker
from chunking.semantic_chunker import SemanticChunker
from embedding.embedder import EmbeddingManager
from utils.logger import get_logger

_log = get_logger(__name__)


class Producer:
    """
    数据摄入 Producer

    将原始文档经过完整的 ingestion pipeline 处理为可插入 Milvus 的 records。
    """

    def __init__(self, queue: mp.Queue, max_queue_size: int = 100):
        self._settings = get_settings()
        self._queue = queue
        self._max_queue_size = max_queue_size
        self._loader = DocumentLoader()
        self._md_parser = MarkdownParser()
        self._struct_parser = StructureParser()
        self._structural_chunker = StructuralChunker()
        self._semantic_chunker = SemanticChunker()
        self._embedder = EmbeddingManager()

    def process_file(self, file_path: str) -> int:
        """
        处理单个文件，将结果推入 queue

        Pipeline:
          文件 → Load → Parse → Structural Chunk → Semantic Chunk → Embed → Queue

        Returns:
            int: 生成的 record 数量
        """
        _log.info(f"Producer: processing {file_path}")
        start = time.time()

        try:
            # Step 1: Load
            raw_docs = self._loader.load(file_path)
            _log.debug(f"  [1/6] Loaded: {len(raw_docs)} pages")

            # Step 2: Parse (根据文件类型选择解析器)
            file_type = raw_docs[0].metadata.get("file_type", "txt") if raw_docs else "txt"
            parsed_docs = self._parse_documents(raw_docs, file_type)
            _log.debug(f"  [2/6] Parsed: {len(parsed_docs)} sections")

            # Step 3: Structural Chunk
            struct_chunks = self._structural_chunker.chunk_documents(parsed_docs)
            _log.debug(f"  [3/6] Structural chunks: {len(struct_chunks)}")

            # Step 4: Semantic Chunk
            final_chunks = self._semantic_chunker.chunk_documents(struct_chunks)
            _log.debug(f"  [4/6] Semantic chunks: {len(final_chunks)}")

            # Step 5: Embed
            records = self._embed_chunks(final_chunks)
            _log.debug(f"  [5/6] Embedded: {len(records)} records")

            # Step 6: Push to Queue
            pushed = self._push_to_queue(records)
            _log.debug(f"  [6/6] Pushed to queue: {pushed} records")

            elapsed = time.time() - start
            _log.info(
                f"Producer done: {file_path} → {pushed} records "
                f"in {elapsed:.2f}s ({pushed/elapsed:.1f} rec/s)"
            )
            return pushed

        except Exception as e:
            _log.error(f"Producer failed for {file_path}: {e}", exc_info=True)
            raise

    def process_batch(self, file_paths: List[str]) -> Dict[str, int]:
        """批量处理文件"""
        results = {}
        for fp in file_paths:
            try:
                results[fp] = self.process_file(fp)
            except Exception as e:
                _log.error(f"Batch processing failed for {fp}: {e}")
                results[fp] = 0
        return results

    # ─── Private ─────────────────────────────────────────────

    def _parse_documents(self, raw_docs: List[Document], file_type: str) -> List[Document]:
        """根据文件类型选择解析器"""
        all_parsed = []
        for doc in raw_docs:
            if file_type == "markdown" and doc.metadata.get("needs_parsing"):
                # Markdown: 使用 MarkdownParser
                sections = self._md_parser.parse_to_documents(
                    doc.page_content, doc.metadata
                )
                all_parsed.extend(sections)
            elif file_type in ("pdf", "txt"):
                # PDF/TXT: 使用 StructureParser
                sections = self._struct_parser.parse_document(doc)
                all_parsed.extend(sections)
            else:
                # 直接使用
                all_parsed.append(doc)
        return all_parsed

    def _embed_chunks(self, chunks: List[Document]) -> List[Dict[str, Any]]:
        """对 chunk 列表进行 embedding"""
        records = []
        texts = [c.page_content for c in chunks]
        vectors = self._embedder.embed_batch(texts)

        for chunk, vec in zip(chunks, vectors):
            meta = chunk.metadata
            records.append({
                "doc_id": meta.get("doc_id", hashlib.md5(
                    meta.get("source", "unknown").encode()
                ).hexdigest()[:12]),
                "chunk_id": hashlib.md5(
                    (meta.get("source", "") + meta.get("full_title", "") +
                     str(meta.get("chunk_index", 0))).encode()
                ).hexdigest()[:16],
                "text": chunk.page_content,
                "category": meta.get("file_type", "general"),
                "section_title": meta.get("title", ""),
                "full_title": meta.get("full_title", ""),
                "dense_vector": vec,
                "source": meta.get("source", ""),
            })

        return records

    def _push_to_queue(self, records: List[Dict[str, Any]]) -> int:
        """将 records 推入队列（带阻塞控制）"""
        pushed = 0
        for record in records:
            # 背压控制：queue 满时阻塞等待
            while self._queue.qsize() >= self._max_queue_size:
                time.sleep(0.1)
            self._queue.put(record)
            pushed += 1
        return pushed

    def push_sentinel(self):
        """推送终止信号"""
        self._queue.put(None)
