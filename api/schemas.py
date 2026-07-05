"""
Enterprise RAG System - API Schemas (Pydantic Models)

定义所有 API 的请求/响应模型。
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ─── Upload ──────────────────────────────────────────────────

class UploadResponse(BaseModel):
    """文档上传响应"""
    success: bool = Field(..., description="是否上传成功")
    filename: str = Field(..., description="文件名")
    file_type: str = Field(..., description="文件类型")
    doc_id: str = Field(..., description="文档 ID")
    chunk_count: Optional[int] = Field(None, description="Chunk 数量")
    message: str = Field("OK", description="状态消息")


class IndexRequest(BaseModel):
    """索引请求"""
    file_path: Optional[str] = Field(None, description="单文件路径")
    directory: Optional[str] = Field(None, description="目录路径（批量摄入）")
    force_recreate: bool = Field(False, description="是否强制重建 Collection")


class IndexResponse(BaseModel):
    """索引响应"""
    success: bool
    total_inserted: int = 0
    message: str = ""


# ─── Chat ────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """对话请求"""
    query: str = Field(..., description="用户问题", min_length=1, max_length=2000)
    top_k: Optional[int] = Field(10, description="检索数量", ge=1, le=100)
    use_hybrid: bool = Field(True, description="是否使用混合检索")
    use_rerank: bool = Field(False, description="是否使用 cross-encoder 精排")
    use_corrective_rag: bool = Field(True, description="是否启用 Corrective RAG")
    use_cache: bool = Field(True, description="是否使用缓存")
    filter_category: Optional[str] = Field(None, description="分类过滤")
    query_rewrite_strategy: Optional[str] = Field(
        None, description="查询改写策略: expansion | hyde | step_back | none"
    )


class SourceInfo(BaseModel):
    """来源信息"""
    file: str = ""
    title: str = ""
    section: str = ""
    score: float = 0.0
    text_preview: str = ""


class ChatResponse(BaseModel):
    """对话响应"""
    answer: str = Field(..., description="生成的回答")
    sources: List[SourceInfo] = Field(default_factory=list, description="参考来源")
    confidence: float = Field(0.0, description="置信度", ge=0.0, le=1.0)
    trace_id: str = Field("", description="追踪 ID")
    retry_count: int = Field(0, description="CRAG 重试次数")
    cache_hit: bool = Field(False, description="是否命中缓存")


# ─── Trace ───────────────────────────────────────────────────

class TraceNodeInfo(BaseModel):
    """追踪节点"""
    step: str
    duration_ms: float
    metadata: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class TraceResponse(BaseModel):
    """追踪查询响应"""
    trace_id: str
    query: str
    start_time: str
    total_duration_ms: float
    nodes: List[TraceNodeInfo] = Field(default_factory=list)
    final_answer: Optional[str] = None
    sources: List[SourceInfo] = Field(default_factory=list)
    confidence: float = 0.0
    retry_count: int = 0
    cache_hit: bool = False


class TraceListResponse(BaseModel):
    """追踪列表响应"""
    traces: List[TraceResponse] = Field(default_factory=list)
    total: int = 0


# ─── Health / Stats ──────────────────────────────────────────

class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = "healthy"
    version: str = "1.0.0"
    milvus_connected: bool = False
    redis_connected: bool = False
    collection_exists: bool = False
    document_count: int = 0


class SystemStatsResponse(BaseModel):
    """系统统计响应"""
    milvus: Dict[str, Any] = Field(default_factory=dict)
    traces: Dict[str, Any] = Field(default_factory=dict)
    uptime_seconds: float = 0.0


# ─── Search Modes ────────────────────────────────────────────

class SearchRequest(BaseModel):
    """高级搜索请求"""
    query: str = Field(..., min_length=1)
    mode: str = Field("hybrid", description="检索模式: dense | sparse | hybrid")
    top_k: int = Field(10, ge=1, le=100)
    filter_category: Optional[str] = None


class SearchResponse(BaseModel):
    """高级搜索响应"""
    results: List[Dict[str, Any]] = Field(default_factory=list)
    total: int = 0
    trace_id: str = ""
