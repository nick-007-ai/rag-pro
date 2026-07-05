"""
Enterprise RAG System - Demo Script

最小可运行 Demo：演示完整的 ingestion → retrieval → generation 流程。

运行：
    python scripts/demo.py
"""

import sys
import os
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import get_settings
from utils.logger import get_logger

_log = get_logger(__name__)

SAMPLE_MARKDOWN = """# RAG 系统技术文档

## 概述
RAG (Retrieval-Augmented Generation) 是一种将信息检索与文本生成相结合的 AI 架构。
它能够在生成回答之前，先从知识库中检索相关文档，从而提高回答的准确性和可靠性。

## 核心组件

### 向量数据库
Milvus 是一个开源的、高性能的向量数据库。它支持：
- HNSW 索引（用于向量相似度搜索）
- BM25 关键词检索（通过 SPARSE_INVERTED_INDEX）
- 混合检索（Hybrid Search）
- 内置 BM25 Function（服务端自动生成 sparse vector）

### Embedding 模型
BGE (BAAI General Embedding) 是由智源研究院开发的中英文双语 embedding 模型：
- bge-small-zh-v1.5: 512 维，适合中文场景
- bge-base-en-v1.5: 768 维，适合英文场景
- 支持 normalize embedding（配合 IP metric 使用）

### 检索策略
系统支持三种检索模式：
1. **Dense Retrieval**: 使用 BGE embedding 进行向量相似度搜索
2. **Sparse Retrieval**: 使用 BM25 进行关键词匹配
3. **Hybrid Retrieval**: 结合 Dense + Sparse，通过 RRF 或 Weighted Ranker 融合

### 混合检索 (Hybrid Search)
混合检索是 RAG 系统的最佳实践。它结合了：
- Dense 检索的语义理解能力（"如何安装" ↔ "部署指南"）
- BM25 的精确匹配能力（"v1.30" ↔ 包含版本号的文档）
- RRF (Reciprocal Rank Fusion) 自动平衡两者贡献

## 部署方式

### Docker 部署
使用 Docker Compose 一键部署所有服务：
```yaml
services:
  rag-api:     # FastAPI 服务
  milvus:      # 向量数据库
  etcd:         # 元数据存储
  minio:        # 对象存储
  redis:        # 缓存服务
```

### 本地部署
```bash
pip install -r requirements.txt
python scripts/init_milvus.py
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## 配置参数

### HNSW 索引参数
- M=16: 每个节点最多 16 个连接（平衡精度和内存）
- efConstruction=64: 构建时搜索深度
- metric=IP: Inner Product（需要 normalize embedding）

### BM25 参数
- k1=1.5: 词频饱和度（1.2~2.0，越大越强调词频）
- b=0.75: 文档长度归一化

### Chunking 参数
- chunk_size=512: 目标 chunk 大小
- chunk_overlap=50: 重叠字符数
- semantic_threshold=95.0: Semantic Chunking 的分割阈值

## 最佳实践

1. **文档准备**: 确保文档有清晰的标题层级
2. **Chunk 大小**: 512 字符适合大多数场景
3. **检索策略**: 默认使用 Hybrid + RRF
4. **评估质量**: 使用 Corrective RAG 自动判断和重试
5. **监控追踪**: 通过 /trace API 分析检索链路
"""


def run_demo():
    """运行完整 Demo"""
    _log.info("=" * 60)
    _log.info("Enterprise RAG System - Demo")
    _log.info("=" * 60)

    # 1. Save sample document
    settings = get_settings()
    doc_path = settings.DOCUMENTS_DIR / "demo_rag_tech_doc.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
    _log.info(f"[1/5] Sample document created: {doc_path}")

    # 2. Initialize Milvus (check connection)
    from vectorstore.milvus_client import MilvusClientManager
    try:
        mgr = MilvusClientManager()
        ver = mgr.client.get_server_version()
        _log.info(f"[2/5] Milvus connected: v{ver}")
    except Exception as e:
        _log.error(f"Milvus not available: {e}")
        _log.error("Please start Milvus: docker-compose up -d milvus etcd minio")
        return

    # Ensure collection
    if not mgr.collection_exists():
        mgr.create_collection(drop_if_exists=False)
    else:
        mgr.load_collection()

    # 3. Ingest document
    from pipeline.orchestrator import PipelineOrchestrator
    orchestrator = PipelineOrchestrator(ensure_collection=False)
    count = orchestrator.ingest_file(str(doc_path))
    _log.info(f"[3/5] Document ingested: {count} chunks")

    if count == 0:
        _log.error("No chunks created, check the pipeline")
        return

    # 4. Test retrieval
    from api.dependencies import get_hybrid_retriever, get_corrective_rag

    _log.info("[4/5] Testing retrieval...")

    queries = [
        "什么是 RAG？",
        "Milvus 支持哪些索引？",
        "如何使用 Docker 部署？",
        "BM25 参数怎么配置？",
    ]

    crag = get_corrective_rag()

    for query in queries:
        _log.info(f"\n{'─'*40}")
        _log.info(f"Query: {query}")
        result = crag.query(query)

        _log.info(f"  Answer: {result['answer'][:200]}...")
        _log.info(f"  Confidence: {result['confidence']:.3f}")
        _log.info(f"  Sources: {len(result['sources'])}")
        _log.info(f"  Trace ID: {result['trace_id']}")
        _log.info(f"  Retries: {result['retry_count']}")
        _log.info(f"  Cache: {'HIT' if result['cache_hit'] else 'MISS'}")

    # 5. Show trace info
    _log.info(f"\n{'─'*40}")
    _log.info("[5/5] Trace visualization:")

    from utils.tracer import TraceManager
    traces = TraceManager.list_recent(limit=5)
    for t in traces:
        _log.info(f"  [{t['trace_id']}] {t['query'][:50]} | "
                   f"{t['total_duration_ms']:.0f}ms | "
                   f"confidence={t['confidence']:.3f} | "
                   f"nodes={len(t['nodes'])}")

    _log.info("=" * 60)
    _log.info("Demo Complete!")
    _log.info(f"API is available at: http://localhost:8000")
    _log.info(f"API docs: http://localhost:8000/docs")
    _log.info("=" * 60)


if __name__ == "__main__":
    run_demo()
