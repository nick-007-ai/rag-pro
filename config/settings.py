"""
Enterprise RAG System - Centralized Configuration

使用 pydantic-settings 管理所有配置项，支持 .env 文件和环境变量覆盖。
"""

import os
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """全局配置管理 - 所有参数均可通过环境变量覆盖"""

    # ============================================================
    # Project Paths
    # ============================================================
    PROJECT_ROOT: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    DATA_DIR: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent / "data")
    DOCUMENTS_DIR: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "documents")
    LOG_DIR: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent / "logs")

    # ============================================================
    # Milvus Configuration
    # ============================================================
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    MILVUS_URI: str = ""  # 若设置则直接作为 MilvusClient uri（支持 Milvus Lite 本地文件路径）
    MILVUS_DB_NAME: str = "default"
    MILVUS_COLLECTION_NAME: str = "enterprise_knowledge"

    # ============================================================
    # Embedding Configuration
    # ============================================================
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-zh-v1.5"
    EMBEDDING_DIM: int = 512
    EMBEDDING_DEVICE: str = "cpu"
    EMBEDDING_BATCH_SIZE: int = 32

    # ============================================================
    # LLM Configuration
    # ============================================================
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_API_KEY: str = "your-api-key-here"
    LLM_BASE_URL: str = "https://api.openai.com/v1"

    # ============================================================
    # Redis Configuration
    # ============================================================
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_CACHE_TTL: int = 3600

    # ============================================================
    # Chunking Configuration
    # ============================================================
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    SEMANTIC_CHUNK_BREAKPOINT_THRESHOLD: float = 95.0

    # ============================================================
    # Retrieval Configuration
    # ============================================================
    RETRIEVAL_TOP_K: int = 10
    RRF_K: int = 60
    HYBRID_DENSE_WEIGHT: float = 0.6
    HYBRID_SPARSE_WEIGHT: float = 0.4

    # ============================================================
    # Corrective RAG Configuration
    # ============================================================
    CORRECTIVE_RAG_CONFIDENCE_THRESHOLD: float = 0.5
    CORRECTIVE_RAG_MAX_RETRIES: int = 2

    # ============================================================
    # File Upload Configuration
    # ============================================================
    MAX_UPLOAD_SIZE_MB: int = 20
    ALLOWED_UPLOAD_EXTENSIONS: str = ".pdf,.md,.markdown,.txt"

    # ============================================================
    # API Configuration
    # ============================================================
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_WORKERS: int = 4
    GRADIO_PORT: int = 7860

    # ============================================================
    # Logging Configuration
    # ============================================================
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/rag_system.log"

    # ============================================================
    # BM25 Configuration (Milvus Built-in)
    # ============================================================
    BM25_K1: float = 1.5
    BM25_B: float = 0.75

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
    }


# Singleton
_settings_instance: Optional[Settings] = None


def get_settings() -> Settings:
    """获取 Settings 单例（同时配置 pymilvus 环境变量）"""
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
        _setup_milvus_env(_settings_instance)
    return _settings_instance


def _setup_milvus_env(settings: Settings):
    """
    在 pymilvus 导入前设置 MILVUS_URI 环境变量。

    pymilvus 3.x 在 import 时会校验 Config.MILVUS_URI，
    必须提前设为合法的 http:// 格式。
    如果配置了本地 .db 路径，则自动启动 Milvus Lite 嵌入式服务。
    """
    if settings.MILVUS_URI and settings.MILVUS_URI.endswith(".db"):
        # Milvus Lite: 先设置一个临时合法 URI 供 pymilvus 完成 import，
        # 再启动 milvus-lite 获取真实 URI。
        os.environ["MILVUS_URI"] = "http://localhost:19530"

        db_path = settings.MILVUS_URI
        if not os.path.isabs(db_path):
            db_path = str(settings.PROJECT_ROOT / db_path)
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        try:
            from milvus_lite import server_manager
            uri = server_manager.server_manager_instance.start_and_get_uri(db_path)
            if uri:
                os.environ["MILVUS_URI"] = uri
            # else: keep temp URI (won't work, but at least pymilvus can import)
        except Exception as e:
            # milvus-lite 启动失败（如 Docker Desktop 环境问题），
            # 保留临时 URI，下游在使用时会收到明确的连接错误。
            print(f"Failed to start MilvusLite server for {db_path}")
            import traceback
            traceback.print_exc()
    elif settings.MILVUS_URI:
        os.environ["MILVUS_URI"] = settings.MILVUS_URI
    else:
        os.environ["MILVUS_URI"] = (
            f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}"
        )
