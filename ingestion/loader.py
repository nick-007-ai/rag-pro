"""
Enterprise RAG System - Document Loader

支持 PDF / Markdown / TXT 多格式文档加载。
保留 metadata (page, title, section)。
使用 LangChain Document 作为标准输出。
"""

import os
import hashlib
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime

from langchain_core.documents import Document
from loguru import logger

from config.settings import get_settings
from ingestion.models import DocumentType, DocumentMetadata, IngestionResult, ParseStatus
from utils.logger import get_logger

_log = get_logger(__name__)


class DocumentLoader:
    """
    多格式文档加载器

    支持格式：
    - PDF: 使用 PyPDFLoader，保留页码
    - Markdown: 保留原始结构，后续由 MarkdownParser 处理
    - TXT: 纯文本加载

    输出：List[langchain_core.documents.Document]
    每个 Document 的 metadata 包含: source, page, title, section, file_type, doc_id
    """

    def __init__(self):
        self._settings = get_settings()

    def load(self, file_path: str) -> List[Document]:
        """
        加载单个文档，返回 LangChain Document 列表

        Args:
            file_path: 文档路径

        Returns:
            List[Document]: LangChain Document 对象列表
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        file_type = self._detect_type(path)
        _log.info(f"Loading document: {path.name} | type={file_type.value}")

        if file_type == DocumentType.PDF:
            documents = self._load_pdf(path)
        elif file_type == DocumentType.MARKDOWN:
            documents = self._load_markdown(path)
        elif file_type == DocumentType.TXT:
            documents = self._load_txt(path)
        else:
            raise ValueError(f"Unsupported document type: {file_type}")

        # 统一注入元数据
        doc_id = hashlib.md5(str(path).encode()).hexdigest()[:12]
        file_stat = path.stat()

        base_metadata = {
            "doc_id": doc_id,
            "source": str(path.absolute()),
            "filename": path.name,
            "file_type": file_type.value,
            "file_size_bytes": file_stat.st_size,
            "ingested_at": datetime.now().isoformat(),
        }

        for doc in documents:
            doc.metadata.update(base_metadata)

        _log.info(f"Loaded {len(documents)} page(s) from {path.name}")
        return documents

    def load_batch(self, file_paths: List[str]) -> Dict[str, List[Document]]:
        """
        批量加载文档

        Returns:
            Dict[file_path, List[Document]]
        """
        results = {}
        for fp in file_paths:
            try:
                results[fp] = self.load(fp)
            except Exception as e:
                _log.error(f"Failed to load {fp}: {e}")
                results[fp] = []
        return results

    # ─── Private loaders ───────────────────────────────────────

    def _detect_type(self, path: Path) -> DocumentType:
        suffix = path.suffix.lower()
        mapping = {
            ".pdf": DocumentType.PDF,
            ".md": DocumentType.MARKDOWN,
            ".markdown": DocumentType.MARKDOWN,
            ".txt": DocumentType.TXT,
            ".docx": DocumentType.DOCX,
        }
        return mapping.get(suffix, DocumentType.TXT)

    def _load_pdf(self, path: Path) -> List[Document]:
        """使用 PyPDFLoader + pdfplumber 加载 PDF"""
        documents = []

        # 方法 1: PyPDFLoader（保留页码）
        try:
            from langchain_community.document_loaders import PyPDFLoader
            loader = PyPDFLoader(str(path))
            docs = loader.load()
            for i, doc in enumerate(docs):
                doc.metadata["page"] = i + 1
                doc.metadata["section"] = ""
            documents = docs
            _log.debug(f"PyPDFLoader loaded {len(docs)} pages")
        except Exception as e:
            _log.warning(f"PyPDFLoader failed ({e}), trying pdfplumber...")
            documents = self._load_with_pdfplumber(path)

        return documents

    def _load_with_pdfplumber(self, path: Path) -> List[Document]:
        """备用：使用 pdfplumber 加载 PDF"""
        import pdfplumber
        documents = []
        with pdfplumber.open(str(path)) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append(Document(
                        page_content=text,
                        metadata={"page": i + 1, "section": ""},
                    ))
        _log.debug(f"pdfplumber loaded {len(documents)} pages")
        return documents

    def _load_markdown(self, path: Path) -> List[Document]:
        """
        加载 Markdown 文件，保留原始内容。
        不做结构解析——结构解析由 parsing.MarkdownParser 负责。
        """
        text = path.read_text(encoding="utf-8")
        # 如果文件很大，先按一级标题粗分页
        if len(text) < 5000:
            return [Document(
                page_content=text,
                metadata={"page": 1, "section": "", "needs_parsing": True},
            )]

        # 大文件按 "---" 或 "##" 粗切
        parts = text.split("\n---\n")
        documents = []
        for i, part in enumerate(parts):
            if part.strip():
                documents.append(Document(
                    page_content=part,
                    metadata={"page": i + 1, "section": "", "needs_parsing": True},
                ))
        return documents

    def _load_txt(self, path: Path) -> List[Document]:
        """加载纯文本"""
        text = path.read_text(encoding="utf-8")
        # 按空行分段落
        paragraphs = text.split("\n\n")
        documents = []
        page = 1
        buffer = ""
        for para in paragraphs:
            if len(buffer) + len(para) < 2000:
                buffer += para + "\n\n"
            else:
                if buffer.strip():
                    documents.append(Document(
                        page_content=buffer.strip(),
                        metadata={"page": page, "section": ""},
                    ))
                    page += 1
                buffer = para + "\n\n"
        if buffer.strip():
            documents.append(Document(
                page_content=buffer.strip(),
                metadata={"page": page, "section": ""},
            ))
        return documents

    def get_metadata(self, file_path: str) -> DocumentMetadata:
        """提取文件级别元数据"""
        path = Path(file_path)
        stat = path.stat()
        return DocumentMetadata(
            filename=path.name,
            file_type=self._detect_type(path),
            file_path=str(path.absolute()),
            file_size_bytes=stat.st_size,
            title=path.stem,
        )
