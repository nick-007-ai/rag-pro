"""
Enterprise RAG System - FastAPI Routes

API Endpoints:
- POST /upload          - 上传文档
- POST /index           - 触发索引
- POST /chat            - RAG 对话
- POST /search          - 高级检索
- GET  /trace/{id}      - 查询追踪
- GET  /traces          - 追踪列表
- GET  /health          - 健康检查
- GET  /stats           - 系统统计
- GET  /docs            - API 文档
"""

import os
import shutil
import time
import uuid
from typing import Optional

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse

from loguru import logger

from api.schemas import (
    UploadResponse,
    IndexRequest,
    IndexResponse,
    ChatRequest,
    ChatResponse,
    SourceInfo,
    SearchRequest,
    SearchResponse,
    TraceResponse,
    TraceNodeInfo,
    TraceListResponse,
    HealthResponse,
    SystemStatsResponse,
)
from api.dependencies import (
    get_milvus,
    get_embedder,
    get_hybrid_retriever,
    get_corrective_rag,
    get_orchestrator,
    get_startup_time,
)
from utils.logger import get_logger
from utils.tracer import TraceManager, RetrievalTrace

_log = get_logger(__name__)

router = APIRouter()


# ─── Upload ──────────────────────────────────────────────────

@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    category: Optional[str] = Form("general"),
):
    """
    上传文档（PDF / Markdown / TXT）

    流程：
    1. 接收文件并保存到 data/documents/
    2. 自动触发 ingestion pipeline
    3. 返回文档 ID 和 chunk 数量
    """
    _log.info(f"Upload request: {file.filename} | category={category}")

    # 验证文件类型
    from config.settings import get_settings
    settings = get_settings()
    allowed_exts = [e.strip() for e in settings.ALLOWED_UPLOAD_EXTENSIONS.split(",")]
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {allowed_exts}")

    # 读取内容并验证文件大小
    content = await file.read()
    file_size_mb = len(content) / (1024 * 1024)
    max_mb = settings.MAX_UPLOAD_SIZE_MB
    if file_size_mb > max_mb:
        raise HTTPException(413, f"File too large: {file_size_mb:.1f}MB > {max_mb}MB limit")

    # 保存文件
    upload_dir = settings.DOCUMENTS_DIR
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_name = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    file_path = upload_dir / safe_name

    try:
        file_path.write_bytes(content)
        _log.info(f"File saved: {file_path} ({file_size_mb:.1f}MB)")
    except Exception as e:
        raise HTTPException(500, f"File save failed: {e}")

    # 触发 Ingestion Pipeline
    try:
        orchestrator = get_orchestrator()
        chunk_count = orchestrator.ingest_file(str(file_path))
    except Exception as e:
        _log.error(f"Ingestion failed: {e}")
        # 文件已保存，返回部分成功
        return UploadResponse(
            success=False,
            filename=file.filename,
            file_type=ext.lstrip("."),
            doc_id=safe_name,
            chunk_count=0,
            message=f"File saved but indexing failed: {e}",
        )

    return UploadResponse(
        success=True,
        filename=file.filename,
        file_type=ext.lstrip("."),
        doc_id=safe_name,
        chunk_count=chunk_count,
        message=f"File indexed: {chunk_count} chunks",
    )


# ─── Index ───────────────────────────────────────────────────

@router.post("/index", response_model=IndexResponse)
async def index_documents(request: IndexRequest):
    """
    手动触发索引（批量摄入）

    - 指定单文件: {"file_path": "data/documents/doc.pdf"}
    - 指定目录: {"directory": "data/documents/"}
    """
    try:
        orchestrator = get_orchestrator()

        if request.force_recreate:
            _log.warning("Force recreating collection...")
            from vectorstore.milvus_client import MilvusClientManager
            mgr = MilvusClientManager()
            mgr.create_collection(drop_if_exists=True)
            # Reset orchestrator
            from api.dependencies import _orchestrator
            _orchestrator = None
            orchestrator = get_orchestrator()

        if request.file_path:
            count = orchestrator.ingest_file(request.file_path)
        elif request.directory:
            count = orchestrator.ingest_directory(request.directory)
        else:
            raise HTTPException(400, "Either file_path or directory is required")

        return IndexResponse(
            success=True,
            total_inserted=count,
            message=f"Indexed {count} chunks",
        )
    except Exception as e:
        _log.error(f"Index failed: {e}")
        return IndexResponse(success=False, message=str(e))


# ─── Chat ────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    RAG 对话接口

    使用 Corrective RAG 流程：
    Cache → Retrieve → Evaluate → (Rewrite → Re-retrieve) → Generate

    支持参数：
    - use_hybrid: 是否使用混合检索（dense + sparse）
    - use_rerank: 是否使用 cross-encoder 精排
    - use_corrective_rag: 是否启用纠正机制
    - filter_category: 分类过滤
    - query_rewrite_strategy: 查询改写策略
    """
    _log.info(f"Chat request: {request.query[:100]} | hybrid={request.use_hybrid}")

    try:
        # 获取 CRAG 执行器
        crag = get_corrective_rag()

        # 查询
        result = crag.query(
            query=request.query,
            use_cache=request.use_cache,
        )

        # 格式化 sources
        sources = [
            SourceInfo(**s) for s in result.get("sources", [])
        ]

        return ChatResponse(
            answer=result.get("answer", ""),
            sources=sources,
            confidence=result.get("confidence", 0.0),
            trace_id=result.get("trace_id", ""),
            retry_count=result.get("retry_count", 0),
            cache_hit=result.get("cache_hit", False),
        )
    except Exception as e:
        _log.error(f"Chat failed: {e}", exc_info=True)
        raise HTTPException(500, f"Chat request failed: {e}")


# ─── Search ──────────────────────────────────────────────────

@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    高级检索接口（不做生成，只返回检索结果）

    用于调试检索效果。
    """
    _log.info(f"Search request: {request.query[:100]} | mode={request.mode}")

    try:
        retriever = get_hybrid_retriever()

        if request.mode == "dense":
            from retrieval.dense_retriever import DenseRetriever
            dr = DenseRetriever(get_milvus(), get_embedder())
            results = dr.search(request.query, top_k=request.top_k,
                                filter_category=request.filter_category)
        elif request.mode == "sparse":
            from retrieval.sparse_retriever import SparseRetriever
            sr = SparseRetriever(get_milvus())
            results = sr.search(request.query, top_k=request.top_k,
                                filter_category=request.filter_category)
        else:
            results = retriever.search(request.query, top_k=request.top_k,
                                       filter_category=request.filter_category)

        from utils.tracer import TraceContext
        trace = TraceContext.get_current_trace()

        return SearchResponse(
            results=results,
            total=len(results),
            trace_id=trace.trace_id if trace else "",
        )
    except Exception as e:
        _log.error(f"Search failed: {e}", exc_info=True)
        raise HTTPException(500, f"Search failed: {e}")


# ─── Trace ───────────────────────────────────────────────────

@router.get("/trace/{trace_id}", response_model=TraceResponse)
async def get_trace(trace_id: str):
    """
    查询检索追踪详情

    返回完整的检索链路：
    - 每一步的耗时
    - 每一步的参数和结果
    - 最终置信度
    """
    trace = TraceManager.get(trace_id)
    if trace is None:
        raise HTTPException(404, f"Trace not found: {trace_id}")

    d = trace.to_dict()
    return TraceResponse(
        trace_id=d["trace_id"],
        query=d["query"],
        start_time=d["start_time"],
        total_duration_ms=d["total_duration_ms"],
        nodes=[TraceNodeInfo(**n) for n in d.get("nodes", [])],
        final_answer=d.get("final_answer"),
        sources=[SourceInfo(**s) for s in d.get("sources", [])],
        confidence=d.get("confidence", 0.0),
        retry_count=d.get("retry_count", 0),
        cache_hit=d.get("cache_hit", False),
    )


@router.get("/traces", response_model=TraceListResponse)
async def list_traces(limit: int = 50):
    """获取最近的追踪记录列表"""
    traces = TraceManager.list_recent(limit=limit)
    return TraceListResponse(
        traces=[TraceResponse(**t) for t in traces],
        total=len(traces),
    )


# ─── Health ──────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    健康检查

    检查：
    - Milvus 连接
    - Redis 连接（可选）
    - Collection 是否存在
    - 文档数量
    """
    milvus_ok = False
    redis_ok = False
    collection_ok = False
    doc_count = 0

    # Milvus
    try:
        milvus = get_milvus()
        milvus_ok = True
        stats = milvus.get_stats()
        collection_ok = stats.get("row_count", -1) >= 0
        doc_count = stats.get("row_count", 0)
    except Exception as e:
        _log.warning(f"Milvus health check failed: {e}")

    # Redis
    try:
        from utils.cache import get_cache
        cache = get_cache()
        redis_ok = cache._redis_available
    except Exception:
        pass

    return HealthResponse(
        status="healthy" if milvus_ok else "degraded",
        milvus_connected=milvus_ok,
        redis_connected=redis_ok,
        collection_exists=collection_ok,
        document_count=doc_count,
    )


# ─── Stats ───────────────────────────────────────────────────

@router.get("/stats", response_model=SystemStatsResponse)
async def system_stats():
    """系统统计"""
    milvus_stats = {}
    trace_stats = {}
    uptime = 0.0

    try:
        milvus = get_milvus()
        milvus_stats = milvus.get_stats()
    except Exception:
        milvus_stats = {"error": "Milvus unavailable"}

    trace_stats = TraceManager.get_stats()
    uptime = time.time() - get_startup_time()

    return SystemStatsResponse(
        milvus=milvus_stats,
        traces=trace_stats,
        uptime_seconds=round(uptime, 1),
    )


# ─── Debug: Collection Info ──────────────────────────────────

@router.get("/debug/collection")
async def debug_collection():
    """调试接口：查看 Collection 信息"""
    try:
        milvus = get_milvus()
        from vectorstore.index import IndexManager
        idx_mgr = IndexManager(milvus)
        return {
            "stats": milvus.get_stats(),
            "indexes": idx_mgr.get_index_info(),
            "hybrid_params": milvus._schema_builder.get_hybrid_search_params(),
        }
    except Exception as e:
        return {"error": str(e)}
