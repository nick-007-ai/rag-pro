# Enterprise RAG System

企业级混合检索 RAG 系统 — 支持 Dense + Sparse BM25 Hybrid Search，Corrective RAG，全链路追踪。

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                        FastAPI Layer                         │
│   /upload   /index   /chat   /search   /trace/{id}   /stats │
├─────────────────────────────────────────────────────────────┤
│                     Corrective RAG Layer                     │
│   Cache → Retrieve → Evaluate → Rewrite → Re-retrieve → Gen │
├──────────────────┬──────────────────┬───────────────────────┤
│  Dense Retriever │ Sparse Retriever │   Hybrid Retriever    │
│   (BGE + HNSW)   │  (BM25 Built-in) │  (RRF / Weighted)     │
├──────────────────┴──────────────────┴───────────────────────┤
│                     Milvus 2.5+                              │
│   HNSW Index (IP)  +  SPARSE_INVERTED_INDEX (BM25)         │
│   BM25BuiltInFunction (server-side sparse vector)           │
├─────────────────────────────────────────────────────────────┤
│                   Ingestion Pipeline                          │
│   Producer (Load→Parse→Chunk→Embed) → Queue → Consumer      │
├─────────────────────────────────────────────────────────────┤
│   Ingestion  │  Parsing  │  Chunking  │  Embedding           │
│   PDF/MD/TXT │ Structure │ Structural │  BGE (512d)          │
│              │  Parser   │ + Semantic │  normalize=True      │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 快速开始

### 1. 启动服务

```bash
# 一键启动所有服务 (Milvus + Redis + API)
docker-compose up -d

# 等待 Milvus 就绪
docker-compose ps

# 初始化 Milvus Collection
docker-compose exec rag-api python scripts/init_milvus.py
```

### 2. 上传文档

```bash
# 上传 PDF
curl -X POST http://localhost:8000/upload \
  -F "file=@example.pdf" \
  -F "category=technical"

# 上传 Markdown
curl -X POST http://localhost:8000/upload \
  -F "file=@docs/manual.md" \
  -F "category=manual"

# 批量索引目录
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{"directory": "data/documents/"}'
```

### 3. 对话

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Milvus 如何配置 HNSW 索引？",
    "use_hybrid": true,
    "use_corrective_rag": true
  }'
```

### 4. 查看追踪

```bash
# 查看最近追踪记录
curl http://localhost:8000/traces

# 查看特定追踪
curl http://localhost:8000/trace/{trace_id}
```

## 📁 项目结构

```
rag_pro/
├── api/                    # FastAPI 服务层
│   ├── main.py            # 应用入口
│   ├── routes.py          # API 路由
│   ├── schemas.py         # Pydantic 模型
│   └── dependencies.py    # 依赖注入
├── config/
│   └── settings.py        # 全局配置管理
├── ingestion/             # 文档摄入层
│   ├── loader.py          # PDF/MD/TXT 加载器
│   └── models.py          # 数据模型
├── parsing/               # 结构解析层
│   ├── markdown_parser.py # Markdown 层级解析
│   └── structure_parser.py# 通用结构推断
├── chunking/              # 切分层
│   ├── structural_chunker.py  # 阶段1: 结构切分
│   └── semantic_chunker.py    # 阶段2: 语义切分
├── embedding/
│   └── embedder.py        # BGE Embedding 管理
├── vectorstore/           # Milvus 向量存储层
│   ├── schema.py          # Collection Schema 定义
│   ├── milvus_client.py   # Milvus 客户端
│   └── index.py           # 索引管理
├── pipeline/              # 摄入管道
│   ├── producer.py        # Producer (处理+入队)
│   ├── consumer.py        # Consumer (批量写入)
│   └── orchestrator.py    # 编排器
├── retrieval/             # 检索层
│   ├── dense_retriever.py # Dense 检索 (BGE+HNSW)
│   ├── sparse_retriever.py# Sparse 检索 (BM25)
│   ├── hybrid_retriever.py# 混合检索 (RRF/Weighted)
│   └── reranker.py        # Cross-encoder 精排 + Query Rewriter
├── rag/                   # RAG 生成层
│   ├── corrective_rag.py  # Corrective RAG 机制
│   └── generator.py       # 答案生成器
├── utils/                 # 工具层
│   ├── logger.py          # 结构化日志
│   ├── tracer.py          # 全链路追踪
│   └── cache.py           # Redis 缓存
├── scripts/
│   └── init_milvus.py     # Milvus 初始化脚本
├── docker-compose.yml     # 一键部署
├── Dockerfile             # API 服务镜像
├── requirements.txt       # Python 依赖
└── .env                   # 环境变量配置
```

## 🔧 核心技术决策

### 为什么使用 RRF (Reciprocal Rank Fusion)？

RRF 不需要手动调权重，自动平衡 Dense 和 Sparse 的贡献：
- `score(d) = Σ 1/(k + rank_i(d))`
- k=60 经过大量实验验证为最优值
- 对 rank scale 不敏感，鲁棒性强

### 为什么使用 BM25BuiltInFunction（而非客户端 BM25）？

- **服务端统一计算**: 不需要客户端维护 BM25 模型
- **数据一致性**: BM25 参数与数据绑定
- **原生 hybrid_search**: Dense + Sparse 在同一个 query 中融合
- **零维护**: Milvus 自动处理 BM25 向量的生成和索引

### 为什么需要 Semantic Chunking？

- 结构切分依赖显式标题/段落标记，很多文档结构混乱
- Semantic Chunking 通过 embedding 相似度找到"真正的话题转换点"
- `breakpoint_threshold_type="percentile"` 自适应不同文档
- 保证：语义内聚 → 避免跨主题污染 → 提高检索准确率

### 为什么使用 Producer-Consumer 架构？

- **解耦**: Producer 做 CPU 密集工作（parsing/chunking/embedding），Consumer 做 I/O（Milvus insert）
- **防 OOM**: Queue buffer 限制内存占用
- **可扩展**: 多 Producer 并行，Consumer 独立扩容
- **容错**: 中断后可恢复

### 为什么 Dense + Sparse Hybrid？

| 方式 | 优势 | 短板 |
|------|------|------|
| Dense (BGE) | 语义匹配，跨语言 | 精确关键词弱 |
| Sparse (BM25) | 精确匹配，低频术语 | 无语义理解 |
| **Hybrid** | **优势互补** | — |

## 🧪 最小可运行 Demo

```bash
# 1. 启动基础设施
docker-compose up -d milvus etcd minio redis

# 2. 初始化 Milvus
python scripts/init_milvus.py

# 3. 本地启动 API (无需 Docker)
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 4. 创建测试文档
cat > data/documents/test.md << 'EOF'
# RAG 系统概述
RAG (Retrieval-Augmented Generation) 是结合检索和生成的 AI 架构。

## 核心组件
### 向量数据库
Milvus 是一个高性能向量数据库，支持 HNSW 和 BM25 混合检索。

### Embedding 模型
BGE (BAAI General Embedding) 是中英文双语 embedding 模型。

### 检索策略
混合检索结合向量相似度和关键词匹配，通过 RRF 算法融合排序。

## 部署方式
使用 Docker Compose 一键部署所有服务。
EOF

# 5. 上传并索引
curl -X POST http://localhost:8000/upload -F "file=@data/documents/test.md"

# 6. 对话测试
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "什么是 RAG 系统？"}'

# 7. 健康检查
curl http://localhost:8000/health
```

## 📊 API 文档

启动服务后访问：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### 主要端点

| Method | Path | 说明 |
|--------|------|------|
| POST | /upload | 上传文档（PDF/MD/TXT） |
| POST | /index | 触发索引 |
| POST | /chat | RAG 对话 |
| POST | /search | 高级检索（dense/sparse/hybrid） |
| GET | /trace/{id} | 查询追踪 |
| GET | /traces | 追踪列表 |
| GET | /health | 健康检查 |
| GET | /stats | 系统统计 |
| GET | /debug/collection | Collection 调试信息 |

## ⚙️ 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| MILVUS_HOST | localhost | Milvus 地址 |
| MILVUS_PORT | 19530 | Milvus 端口 |
| EMBEDDING_MODEL_NAME | BAAI/bge-small-zh-v1.5 | Embedding 模型 |
| EMBEDDING_DIM | 512 | 向量维度 |
| LLM_MODEL | gpt-4o-mini | LLM 模型 |
| CHUNK_SIZE | 512 | Chunk 大小 |
| RETRIEVAL_TOP_K | 10 | 检索数量 |
| RRF_K | 60 | RRF 参数 |
| CORRECTIVE_RAG_MAX_RETRIES | 2 | CRAG 最大重试 |

## 🐳 部署要求

- Docker Engine 20.10+
- 内存 ≥ 8GB（Milvus standalone）
- 磁盘 ≥ 20GB
- Python 3.10+（本地运行）
