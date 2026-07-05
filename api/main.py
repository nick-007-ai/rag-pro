"""
Enterprise RAG System - FastAPI Application Entry Point

启动方式:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

或:
    python -m api.main
"""

import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from config.settings import get_settings
from api.routes import router
from api.dependencies import init_components
from utils.logger import get_logger

_log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 生命周期管理

    Startup: 初始化所有组件
    Shutdown: 清理资源
    """
    # Startup
    _log.info("=" * 60)
    _log.info("Enterprise RAG System Starting...")
    _log.info("=" * 60)
    init_components()
    yield
    # Shutdown
    _log.info("Enterprise RAG System Shutting down...")


def create_app() -> FastAPI:
    """
    创建 FastAPI 应用

    包含：
    - CORS 中间件
    - 路由注册
    - 异常处理
    - 生命周期管理
    """
    settings = get_settings()

    app = FastAPI(
        title="Enterprise RAG System",
        description="""企业级混合检索 RAG 系统

## 核心能力
- **混合检索**: Dense (BGE) + Sparse (BM25) → RRF/Weighted Ranker 融合
- **Corrective RAG**: 检索质量评估 + 失败重检索机制
- **多格式文档**: PDF / Markdown / TXT 结构解析
- **两阶段切分**: 结构切分 + Semantic Chunking
- **全链路追踪**: 每次检索的完整 trace

## 技术栈
- **向量数据库**: Milvus 2.5+ (HNSW + BM25BuiltInFunction)
- **Embedding**: BAAI/bge-small-zh-v1.5
- **RAG 框架**: LangChain + LangGraph
- **部署**: Docker + docker-compose
        """,
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routes
    app.include_router(router)

    # Exception handlers
    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        _log.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": str(exc)},
        )

    @app.get("/", tags=["root"])
    async def root():
        return {
            "service": "Enterprise RAG System",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/health",
            "endpoints": {
                "upload": "POST /upload",
                "index": "POST /index",
                "chat": "POST /chat",
                "search": "POST /search",
                "trace": "GET /trace/{id}",
                "traces": "GET /traces",
                "stats": "GET /stats",
            },
        }

    return app


# ─── App Instance ─────────────────────────────────────────────

app = create_app()


# ─── Direct Run ───────────────────────────────────────────────

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        workers=1,       # 开发环境用 1 worker（调试方便）
        reload=True,     # 热重载
        log_level=settings.LOG_LEVEL.lower(),
    )
