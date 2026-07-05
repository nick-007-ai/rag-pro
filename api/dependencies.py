"""
Enterprise RAG System - FastAPI Dependencies

管理全局单例的依赖注入（FastAPI Depends 模式）。

所有核心组件在应用启动时初始化一次，通过 Depends 注入到路由。
"""

import os
import time
from typing import Optional

from config.settings import get_settings

# ─── 延迟加载的全局单例 ─────────────────────────────────────
# 不在模块导入时创建（避免 Milvus 未就绪时出错）
# 在 app startup 事件中初始化

_settings = None
_milvus_manager = None
_embedder = None
_hybrid_retriever = None
_reranker = None
_query_rewriter = None
_answer_generator = None
_corrective_rag = None
_orchestrator = None
_startup_time = None


def get_milvus():
    """获取 Milvus 客户端管理器"""
    global _milvus_manager
    if _milvus_manager is None:
        from vectorstore.milvus_client import MilvusClientManager
        _milvus_manager = MilvusClientManager()
    return _milvus_manager


def get_embedder():
    """获取 Embedding 管理器"""
    global _embedder
    if _embedder is None:
        from embedding.embedder import EmbeddingManager
        _embedder = EmbeddingManager()
    return _embedder


def get_hybrid_retriever():
    """获取混合检索器"""
    global _hybrid_retriever
    if _hybrid_retriever is None:
        from retrieval.hybrid_retriever import HybridRetriever
        _hybrid_retriever = HybridRetriever(
            milvus_manager=get_milvus(),
            embedder=get_embedder(),
        )
    return _hybrid_retriever


def get_corrective_rag():
    """获取 Corrective RAG 执行器"""
    global _corrective_rag
    if _corrective_rag is None:
        from rag.corrective_rag import CorrectiveRAG
        from retrieval.reranker import QueryRewriter
        from rag.generator import AnswerGenerator

        _corrective_rag = CorrectiveRAG(
            hybrid_retriever=get_hybrid_retriever(),
            query_rewriter=QueryRewriter(),
            answer_generator=AnswerGenerator(),
        )
    return _corrective_rag


def get_orchestrator():
    """获取 Pipeline Orchestrator"""
    global _orchestrator
    if _orchestrator is None:
        from pipeline.orchestrator import PipelineOrchestrator
        _orchestrator = PipelineOrchestrator(ensure_collection=True)
    return _orchestrator


def get_startup_time():
    """获取服务启动时间"""
    global _startup_time
    if _startup_time is None:
        _startup_time = time.time()
    return _startup_time


def init_components():
    """
    初始化所有组件（在 FastAPI startup 事件中调用）

    顺序很重要：
    1. Settings
    2. Milvus connection
    3. Embedding model
    4. Retrievers
    5. CorrectiveRAG
    """
    global _startup_time
    _startup_time = time.time()

    from utils.logger import get_logger
    _log = get_logger(__name__)

    _log.info("=" * 60)
    _log.info("Initializing Enterprise RAG System components...")
    _log.info("=" * 60)

    # 1. Settings
    settings = get_settings()
    _log.info(f"Settings loaded: model={settings.EMBEDDING_MODEL_NAME}, "
              f"milvus={settings.MILVUS_HOST}:{settings.MILVUS_PORT}")

    # 2. Milvus
    try:
        milvus = get_milvus()
        _log.info(f"Milvus connected: collection={milvus.collection_name}")
    except Exception as e:
        _log.warning(f"Milvus not available: {e}")
        _log.warning("Some features will be unavailable until Milvus is up")

    # 3. Embedder (warm-up: load model)
    try:
        embedder = get_embedder()
        _ = embedder.embeddings  # 触发模型加载
        _log.info(f"Embedder ready: dim={embedder.dimension}")
    except Exception as e:
        _log.warning(f"Embedder not available: {e}")

    # 4. Retrievers
    try:
        retriever = get_hybrid_retriever()
        _log.info("HybridRetriever ready")
    except Exception as e:
        _log.warning(f"HybridRetriever not available: {e}")

    # 5. CorrectiveRAG
    try:
        crag = get_corrective_rag()
        _log.info("CorrectiveRAG ready")
    except Exception as e:
        _log.warning(f"CorrectiveRAG not available: {e}")

    _log.info("=" * 60)
    elapsed = time.time() - _startup_time
    _log.info(f"All components initialized in {elapsed:.2f}s")
    _log.info("=" * 60)
