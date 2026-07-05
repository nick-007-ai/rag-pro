"""
Enterprise RAG System - Ingestion Data Models

定义文档摄入阶段的全部数据模型。
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime


class DocumentType(str, Enum):
    PDF = "pdf"
    MARKDOWN = "markdown"
    TXT = "txt"
    DOCX = "docx"


class ParseStatus(str, Enum):
    PENDING = "pending"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXED = "indexed"
    FAILED = "failed"


@dataclass
class DocumentMetadata:
    """文档元数据 - 在整个 pipeline 中流转"""
    filename: str
    file_type: DocumentType
    file_path: str
    file_size_bytes: int = 0
    page_count: Optional[int] = None
    title: Optional[str] = None
    sections: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    custom_tags: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestionResult:
    """文档摄入结果"""
    doc_id: str
    status: ParseStatus
    metadata: DocumentMetadata
    chunk_count: int = 0
    error_message: Optional[str] = None
    duration_seconds: float = 0.0
