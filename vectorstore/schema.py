"""
Enterprise RAG System - Milvus Collection Schema Definition

Schema 设计原理：

┌─────────────────────────────────────────────────────────┐
│  Field          │ Type            │ 用途                │
├─────────────────────────────────────────────────────────┤
│  id             │ INT64 (auto)    │ 主键，自增           │
│  doc_id         │ VARCHAR(64)     │ 文档级 ID            │
│  chunk_id       │ VARCHAR(64)     │ Chunk 级 ID          │
│  text           │ VARCHAR(65535)  │ 原始文本内容          │
│  category       │ VARCHAR(128)    │ 分类标签              │
│  section_title  │ VARCHAR(512)    │ 所属 section 标题     │
│  full_title     │ VARCHAR(1024)   │ 完整标题路径          │
│  dense_vector   │ FLOAT_VECTOR(N) │ Dense 向量（BGE）     │
│  sparse_vector  │ SPARSE_FLOAT_   │ Sparse 向量（BM25）   │
│                 │   VECTOR         │                      │
│  source         │ VARCHAR(512)    │ 源文件路径            │
│  created_at     │ INT64           │ 创建时间戳            │
└─────────────────────────────────────────────────────────┘

关键设计决策：

1. 为什么使用 BM25BuiltInFunction？
   - Milvus 2.5+ 内置 BM25，在服务端计算 sparse vector
   - 不需要客户端维护 BM25 模型（一致性保证）
   - 与 HNSW dense vector 在同一个 collection 中
   - 支持 hybrid_search 直接融合

2. 为什么 dense 用 IP (Inner Product) metric？
   - BGE embedding 已 normalize，IP = cosine similarity
   - IP 比 L2 在 ANN 搜索中效率更高（有更成熟的量化方案）
   - Milvus HNSW 对 IP 有深度优化

3. 为什么 SPARSE_INVERTED_INDEX？
   - BM25 的 sparse vector 天然适合倒排索引
   - DAAT_MAXSCORE 是最优的 top-k 检索算法
   - 比暴力检索快 10-100x
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass, field

from pymilvus import (
    CollectionSchema,
    FieldSchema,
    DataType,
)
from config.settings import get_settings


@dataclass
class CollectionConfig:
    """Collection 配置"""
    name: str = "enterprise_knowledge"
    description: str = "Enterprise RAG System - Hybrid Search Knowledge Base"
    dim: int = 512
    max_length_text: int = 65535
    shard_num: int = 1


class MilvusSchema:
    """
    Milvus Collection Schema 定义和构建

    使用方式：
        schema = MilvusSchema()
        milvus_schema = schema.build()

    注意：BM25BuiltInFunction 在 function.py 中定义，
    通过 MilvusClientManager.create_collection() 应用。
    """

    def __init__(self, config: Optional[CollectionConfig] = None):
        self._settings = get_settings()
        self.config = config or CollectionConfig(
            name=self._settings.MILVUS_COLLECTION_NAME,
            dim=self._settings.EMBEDDING_DIM,
        )

    def build(self) -> CollectionSchema:
        """
        构建 CollectionSchema

        字段说明：
        - id: INT64 主键，自动递增
        - doc_id / chunk_id: 文档和 chunk 标识，用于溯源
        - text: 原始文本（VARCHAR 支持最大 65535 字符）
        - category: 分类标签，用于过滤检索
        - section_title / full_title: 结构信息，用于结果展示
        - dense_vector: BGE embedding，维度由配置决定
        - sparse_vector: BM25 sparse vector，由 Built-in Function 生成
        - source: 源文件路径
        - created_at: 时间戳
        """
        fields = [
            # ── Primary Key ──
            FieldSchema(
                name="id",
                dtype=DataType.INT64,
                is_primary=True,
                auto_id=True,
                description="自增主键",
            ),

            # ── Document Identity ──
            FieldSchema(
                name="doc_id",
                dtype=DataType.VARCHAR,
                max_length=64,
                description="文档唯一标识",
            ),
            FieldSchema(
                name="chunk_id",
                dtype=DataType.VARCHAR,
                max_length=64,
                description="Chunk 唯一标识",
            ),

            # ── Content ──
            FieldSchema(
                name="text",
                dtype=DataType.VARCHAR,
                max_length=self.config.max_length_text,
                description="原始文本内容",
            ),
            FieldSchema(
                name="category",
                dtype=DataType.VARCHAR,
                max_length=128,
                description="文档分类",
            ),

            # ── Structure Metadata ──
            FieldSchema(
                name="section_title",
                dtype=DataType.VARCHAR,
                max_length=512,
                description="当前 section 标题",
            ),
            FieldSchema(
                name="full_title",
                dtype=DataType.VARCHAR,
                max_length=1024,
                description="完整标题路径",
            ),

            # ── Vectors ──
            FieldSchema(
                name="dense_vector",
                dtype=DataType.FLOAT_VECTOR,
                dim=self.config.dim,
                description="Dense embedding (BGE)",
            ),
            FieldSchema(
                name="sparse_vector",
                dtype=DataType.SPARSE_FLOAT_VECTOR,
                description="Sparse embedding (BM25 Built-in)",
            ),

            # ── Meta ──
            FieldSchema(
                name="source",
                dtype=DataType.VARCHAR,
                max_length=512,
                description="源文件路径",
            ),
            FieldSchema(
                name="created_at",
                dtype=DataType.INT64,
                description="创建时间戳",
            ),
        ]

        schema = CollectionSchema(
            fields=fields,
            description=self.config.description,
            enable_dynamic_field=False,  # 禁用动态字段以保证 schema 严格性
        )

        return schema

    def get_index_params(self) -> Dict[str, Any]:
        """
        获取完整的索引参数配置

        Returns:
            {
                "dense": {...},     # HNSW 索引参数
                "sparse": {...},    # SPARSE_INVERTED_INDEX 参数
                "bm25_function": {...}  # BM25 Built-in Function 参数
            }
        """
        return {
            "dense": {
                "field_name": "dense_vector",
                "index_name": "idx_dense_hnsw",
                "index_type": "HNSW",
                "metric_type": "IP",  # Inner Product (normalized vectors)
                "params": {
                    "M": 16,               # HNSW 图中每个节点的最大连接数
                    "efConstruction": 64,  # 构建时的搜索范围
                },
            },
            "sparse": {
                "field_name": "sparse_vector",
                "index_name": "idx_sparse_inverted",
                "index_type": "SPARSE_INVERTED_INDEX",
                "metric_type": "BM25",
                "params": {
                    "bm25_k1": 1.5,   # 词频饱和度参数（1.2~2.0）
                    "bm25_b": 0.75,   # 文档长度归一化参数
                    "drop_ratio_build": 0.1,  # 构建时丢弃低分词的比率
                },
            },
            "bm25_function": {
                "name": "bm25_func",
                "function_type": "BM25",
                "input_field_names": ["text"],
                "output_field_names": ["sparse_vector"],
                "params": {
                    "bm25_k1": 1.5,
                    "bm25_b": 0.75,
                },
            },
        }

    def get_hybrid_search_params(self) -> Dict[str, Any]:
        """
        获取混合检索推荐参数

        RRF (Reciprocal Rank Fusion):
        - k=60 是常用值，对排名差异不太敏感
        - 不需要调权重，自动平衡 dense 和 sparse 的贡献
        - 数学原理：score = SUM(1 / (k + rank_i))

        WeightedRanker（备选）:
        - 显式控制 dense/sparse 权重
        - 适合对某一方有明确偏好的场景
        """
        return {
            "rrf": {
                "k": 60,
                "description": "Reciprocal Rank Fusion - 自动平衡 dense/sparse",
            },
            "weighted": {
                "dense_weight": 0.6,
                "sparse_weight": 0.4,
                "description": "WeightedRanker - 显式权重控制",
            },
            "top_k": 10,
            "nprobe": 16,  # HNSW 搜索时探测的 cluster 数
        }
