"""
Enterprise RAG System - Milvus Initialization Script

用途：
1. 验证 Milvus 连接
2. 创建 Collection（含 BM25BuiltInFunction + HNSW + SPARSE_INVERTED_INDEX）
3. 验证索引

运行方式：
    python scripts/init_milvus.py
    python scripts/init_milvus.py --recreate  # 强制重建
"""

import sys
import os
import argparse
import time

# 添加项目根路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import get_settings
from vectorstore.milvus_client import MilvusClientManager
from vectorstore.index import IndexManager
from utils.logger import get_logger

_log = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Initialize Milvus for Enterprise RAG System")
    parser.add_argument("--recreate", action="store_true", help="Force recreate collection")
    parser.add_argument("--host", type=str, default=None, help="Milvus host")
    parser.add_argument("--port", type=int, default=None, help="Milvus port")
    args = parser.parse_args()

    # Override settings
    settings = get_settings()
    if args.host:
        settings.MILVUS_HOST = args.host
    if args.port:
        settings.MILVUS_PORT = args.port

    _log.info("=" * 60)
    _log.info("Milvus Initialization Script")
    _log.info(f"  Target: {settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
    _log.info(f"  Collection: {settings.MILVUS_COLLECTION_NAME}")
    _log.info(f"  Dense dim: {settings.EMBEDDING_DIM}")
    _log.info("=" * 60)

    # Step 1: Connect
    _log.info("Step 1: Connecting to Milvus...")
    try:
        mgr = MilvusClientManager()
        version = mgr.client.get_server_version()
        _log.info(f"✓ Connected: Milvus v{version}")
    except Exception as e:
        _log.error(f"✗ Failed to connect: {e}")
        _log.error("Please ensure Milvus is running: docker-compose up -d milvus etcd minio")
        sys.exit(1)

    # Step 2: Create Collection
    _log.info("Step 2: Creating Collection...")
    try:
        created = mgr.create_collection(drop_if_exists=args.recreate)
        _log.info(f"✓ Collection ready: {mgr.collection_name}")
    except Exception as e:
        _log.error(f"✗ Failed to create collection: {e}")
        sys.exit(1)

    # Step 3: Verify Indexes
    _log.info("Step 3: Verifying Indexes...")
    try:
        idx_mgr = IndexManager(mgr)
        indexes = idx_mgr.get_index_info()
        if indexes:
            for name, info in indexes.items():
                _log.info(f"  ✓ Index: {name} → {info}")
        else:
            _log.warning("  No indexes found (will be created on first insert)")
    except Exception as e:
        _log.warning(f"  Could not verify indexes: {e}")

    # Step 4: Verify BM25 Function
    _log.info("Step 4: Verifying BM25 Function...")
    try:
        funcs = mgr.client.list_functions(collection_name=mgr.collection_name)
        _log.info(f"  ✓ Functions registered: {funcs}")
    except Exception as e:
        _log.warning(f"  Function check skipped: {e}")

    _log.info("=" * 60)
    _log.info("✓ Milvus initialization complete!")
    _log.info(f"  Collection: {mgr.collection_name}")
    _log.info(f"  Now you can upload documents via API: POST /upload")
    _log.info(f"  Or index documents via: POST /index")
    _log.info("=" * 60)


if __name__ == "__main__":
    main()
