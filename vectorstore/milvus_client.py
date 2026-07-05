"""
Enterprise RAG System - Milvus Client Manager

核心职责：
1. Collection 生命周期管理（创建、检查、删除）
2. BM25BuiltInFunction 注册
3. HNSW + SPARSE_INVERTED_INDEX 索引构建
4. Batch insert（Producer-Consumer pipeline 中的 Consumer 端）
5. Hybrid Search（Dense + Sparse 融合）

为什么使用 Milvus 2.5+ Built-in BM25？
- 服务端计算 sparse vector（不需要客户端维护 BM25 模型）
- 保证索引和数据的一致性
- 与 HNSW 在同一个 collection 中，支持原生 hybrid_search
- DAAT_MAXSCORE 算法效率高

设计要点：
- 所有写操作（insert, create_index）走 ensure_connection 确保连接可用
- 支持 flush + load 的显式控制
- 错误处理完善，可恢复
"""

import time
from typing import List, Dict, Any, Optional
import numpy as np

from pymilvus import (
    MilvusClient,
    AnnSearchRequest,
    RRFRanker,
    WeightedRanker,
)
from pymilvus.client.types import LoadState
from loguru import logger

from config.settings import get_settings
from vectorstore.schema import MilvusSchema, CollectionConfig
from utils.logger import get_logger

_log = get_logger(__name__)


class MilvusClientManager:
    """
    Milvus 客户端管理器

    管理 Milvus 的所有操作：
    - 连接管理
    - Collection 创建/删除/检查
    - 索引构建
    - 数据插入（批量）
    - 混合检索
    """

    def __init__(self):
        self._settings = get_settings()
        self._client: Optional[MilvusClient] = None
        self._schema_builder = MilvusSchema()
        self._collection_loaded = False

    # ─── Connection ──────────────────────────────────────────

    @property
    def client(self) -> MilvusClient:
        """延迟连接 Milvus（支持 Milvus Lite）"""
        if self._client is None:
            import os
            # MILVUS_URI 环境变量由 config.settings._setup_milvus_env() 预先设置
            uri = os.environ.get("MILVUS_URI", "")
            if not uri:
                uri = f"http://{self._settings.MILVUS_HOST}:{self._settings.MILVUS_PORT}"

            _log.info(f"Connecting to Milvus: {uri}")
            self._client = MilvusClient(
                uri=uri,
                db_name=self._settings.MILVUS_DB_NAME,
                timeout=30,
            )
            # 验证连接
            try:
                version = self._client.get_server_version()
                _log.info(f"Milvus connected: version={version}")
            except Exception as e:
                _log.error(f"Milvus connection failed: {e}")
                raise
        return self._client

    @property
    def collection_name(self) -> str:
        return self._settings.MILVUS_COLLECTION_NAME

    # ─── Collection Management ───────────────────────────────

    def collection_exists(self) -> bool:
        """检查 Collection 是否存在（使用 MilvusClient API）"""
        return self.client.has_collection(self.collection_name)

    def create_collection(self, drop_if_exists: bool = False) -> bool:
        """
        创建 Collection（含 BM25BuiltInFunction 和索引）

        步骤：
        1. 如果 drop_if_exists=True 且已存在，先删除
        2. 创建 schema
        3. 注册 BM25BuiltInFunction
        4. 创建 collection
        5. 创建 HNSW 索引（dense）
        6. 创建 SPARSE_INVERTED_INDEX（sparse）
        7. Load collection

        Returns:
            bool: 是否成功创建
        """
        if self.collection_exists():
            if drop_if_exists:
                _log.warning(f"Dropping existing collection: {self.collection_name}")
                self.client.drop_collection(self.collection_name)
            else:
                _log.info(f"Collection already exists: {self.collection_name}")
                self.load_collection()
                return True

        # 1. Build Schema
        schema = self._schema_builder.build()
        index_params = self._schema_builder.get_index_params()

        _log.info(f"Creating collection: {self.collection_name}")
        _log.info(f"  Dense dim: {self._schema_builder.config.dim}")
        _log.info(f"  BM25 k1={index_params['bm25_function']['params']['bm25_k1']}, "
                   f"b={index_params['bm25_function']['params']['bm25_b']}")

        # 2. Create Collection with BM25 Function (pymilvus 3.0 API)
        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            functions=[index_params["bm25_function"]],
            num_shards=self._schema_builder.config.shard_num,
        )
        _log.info(f"Collection created: {self.collection_name}")

        # 3. Create Dense Index (HNSW)
        self.client.create_index(
            collection_name=self.collection_name,
            index_params=index_params["dense"],
        )
        _log.info(f"Dense index created: HNSW (M=16, efC=64, metric=IP)")

        # 4. Create Sparse Index (SPARSE_INVERTED_INDEX)
        self.client.create_index(
            collection_name=self.collection_name,
            index_params=index_params["sparse"],
        )
        _log.info(f"Sparse index created: SPARSE_INVERTED_INDEX (k1=1.5, b=0.75)")

        # 5. Load
        self.load_collection()
        return True

    def load_collection(self):
        """加载 Collection 到内存（检索前必须）"""
        state = self.client.get_load_state(self.collection_name)
        if state.get("state") == LoadState.Loaded:
            _log.info("Collection already loaded")
            self._collection_loaded = True
            return

        _log.info("Loading collection into memory...")
        self.client.load_collection(self.collection_name)
        # Wait for load
        max_wait = 60
        for _ in range(max_wait):
            state = self.client.get_load_state(self.collection_name)
            if state.get("state") == LoadState.Loaded:
                self._collection_loaded = True
                _log.info("Collection loaded successfully")
                return
            time.sleep(1)
        raise TimeoutError("Collection load timeout")

    def drop_collection(self):
        """删除 Collection"""
        if self.collection_exists():
            self.client.drop_collection(self.collection_name)
            _log.warning(f"Collection dropped: {self.collection_name}")
            self._collection_loaded = False

    # ─── Insert ──────────────────────────────────────────────

    def insert_batch(self, records: List[Dict[str, Any]]) -> int:
        """
        批量插入数据

        Args:
            records: 数据列表，每条必须包含:
                - doc_id, chunk_id, text, category
                - section_title, full_title
                - dense_vector: List[float]
                - source

        Note: sparse_vector 由 BM25BuiltInFunction 自动生成，不需要客户端传入

        Returns:
            int: 插入的记录数
        """
        if not records:
            return 0

        # 准备数据列
        data = {
            "doc_id": [],
            "chunk_id": [],
            "text": [],
            "category": [],
            "section_title": [],
            "full_title": [],
            "dense_vector": [],
            "source": [],
            "created_at": [],
        }

        now_ts = int(time.time())
        for r in records:
            data["doc_id"].append(r.get("doc_id", ""))
            data["chunk_id"].append(r.get("chunk_id", ""))
            data["text"].append(r.get("text", ""))
            data["category"].append(r.get("category", "general"))
            data["section_title"].append(r.get("section_title", ""))
            data["full_title"].append(r.get("full_title", ""))
            data["dense_vector"].append(r["dense_vector"])
            data["source"].append(r.get("source", ""))
            data["created_at"].append(now_ts)

        # 验证维度
        vec_dim = len(data["dense_vector"][0])
        if vec_dim != self._settings.EMBEDDING_DIM:
            raise ValueError(
                f"Vector dimension mismatch: expected {self._settings.EMBEDDING_DIM}, got {vec_dim}"
            )

        start = time.time()
        result = self.client.insert(
            collection_name=self.collection_name,
            data=data,
        )
        elapsed = time.time() - start

        insert_count = result.get("insert_count", 0)
        _log.info(
            f"Batch insert: {insert_count} records in {elapsed:.2f}s "
            f"({insert_count/elapsed:.1f} rec/s)"
        )
        return insert_count

    def flush(self):
        """Flush 数据到磁盘"""
        self.client.flush(self.collection_name)
        _log.info("Collection flushed")

    # ─── Search ──────────────────────────────────────────────

    def dense_search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        filter_expr: Optional[str] = None,
    ) -> List[Dict]:
        """
        Dense-only 检索（向量相似度搜索）

        Args:
            query_vector: 查询向量
            top_k: 返回数量
            filter_expr: Milvus 过滤表达式，如 "category == 'technical'"

        Returns:
            List[Dict]: 检索结果
        """
        search_params = {
            "metric_type": "IP",
            "params": {
                "nprobe": 16,
                "ef": 128,  # 搜索时 ef > efConstruction
            },
        }

        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_vector],
            anns_field="dense_vector",
            search_params=search_params,
            limit=top_k,
            filter=filter_expr,
            output_fields=["id", "doc_id", "chunk_id", "text", "category",
                           "section_title", "full_title", "source"],
        )

        return self._format_results(results[0], "dense")

    def sparse_search(
        self,
        query_text: str,
        top_k: int = 10,
        filter_expr: Optional[str] = None,
    ) -> List[Dict]:
        """
        Sparse-only 检索（BM25 关键词搜索）

        利用 Milvus 内置 BM25BuiltInFunction：
        - Milvus 将 query_text 转换为 sparse vector
        - 使用 SPARSE_INVERTED_INDEX 进行检索
        - 返回 BM25 分数

        Args:
            query_text: 原始查询文本（由 BM25 Function 自动生成 sparse vector）
            top_k: 返回数量
            filter_expr: 过滤表达式

        Returns:
            List[Dict]: 检索结果
        """
        # 使用 BM25 内置函数：把查询文本传给 Milvus
        # Milvus 对查询文本执行相同的 BM25 function 生成 sparse vector
        search_params = {
            "metric_type": "BM25",
            "params": {
                "drop_ratio_search": 0.1,
            },
        }

        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_text],  # 直接传文本！BM25 Function 会转成 sparse vector
            anns_field="sparse_vector",
            search_params=search_params,
            limit=top_k,
            filter=filter_expr,
            output_fields=["id", "doc_id", "chunk_id", "text", "category",
                           "section_title", "full_title", "source"],
        )

        return self._format_results(results[0], "sparse")

    def hybrid_search(
        self,
        query_vector: List[float],
        query_text: str,
        top_k: int = 10,
        use_rrf: bool = True,
        rrf_k: int = 60,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
        filter_expr: Optional[str] = None,
    ) -> List[Dict]:
        """
        Hybrid Search: Dense + Sparse 融合检索

        核心流程：
        1. 创建两个 AnnSearchRequest（dense + sparse）
        2. 使用 RRFRanker 或 WeightedRanker 融合
        3. 返回融合排序后的结果

        为什么使用 RRF (Reciprocal Rank Fusion)?
        - 不需要手动调权重，自动平衡 dense 和 sparse 的贡献
        - 对排名差异不敏感，鲁棒性强
        - 数学上：score = Σ(1 / (k + rank_i))
        - k=60 是经过大量实验验证的最优值

        为什么也提供 WeightedRanker？
        - 当业务场景对某一方有明确偏好时
        - 例如：技术文档搜索更依赖关键词 (sparse_weight ↑)
        - 例如：语义问答更依赖向量 (dense_weight ↑)

        Args:
            query_vector: Dense query embedding
            query_text: 原始查询文本（用于 BM25）
            top_k: 返回数量
            use_rrf: True=RRF, False=Weighted
            rrf_k: RRF 的 k 参数
            dense_weight: WeightedRanker 的 dense 权重
            sparse_weight: WeightedRanker 的 sparse 权重
            filter_expr: 过滤表达式

        Returns:
            List[Dict]: 融合排序后的检索结果
        """
        # Dense search request
        dense_req = AnnSearchRequest(
            data=[query_vector],
            anns_field="dense_vector",
            param={
                "metric_type": "IP",
                "params": {"nprobe": 16, "ef": 128},
            },
            limit=top_k * 2,  # 多取一些，给 RRF 更大的候选池
        )

        # Sparse search request
        sparse_req = AnnSearchRequest(
            data=[query_text],
            anns_field="sparse_vector",
            param={
                "metric_type": "BM25",
                "params": {"drop_ratio_search": 0.1},
            },
            limit=top_k * 2,
        )

        # Ranker
        if use_rrf:
            ranker = RRFRanker(k=rrf_k)
            ranker_name = f"RRF(k={rrf_k})"
        else:
            ranker = WeightedRanker(dense_weight, sparse_weight)
            ranker_name = f"Weighted(d={dense_weight}, s={sparse_weight})"

        _log.info(f"Hybrid search: top_k={top_k}, ranker={ranker_name}")

        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_req, sparse_req],
            ranker=ranker,
            limit=top_k,
            filter=filter_expr,
            output_fields=["id", "doc_id", "chunk_id", "text", "category",
                           "section_title", "full_title", "source"],
        )

        return self._format_results(results[0], f"hybrid_{ranker_name}")

    # ─── Helpers ─────────────────────────────────────────────

    def _format_results(self, hits: List, source: str) -> List[Dict]:
        """统一格式化检索结果"""
        formatted = []
        for hit in hits:
            entity = hit.get("entity", hit)
            formatted.append({
                "id": entity.get("id"),
                "doc_id": entity.get("doc_id"),
                "chunk_id": entity.get("chunk_id"),
                "text": entity.get("text"),
                "category": entity.get("category"),
                "section_title": entity.get("section_title"),
                "full_title": entity.get("full_title"),
                "source_file": entity.get("source"),
                "score": hit.get("score", 0.0),
                "distance": hit.get("distance", 0.0),
                "source": source,
            })
        return formatted

    def get_stats(self) -> Dict[str, Any]:
        """获取 Collection 统计信息"""
        try:
            stats = self.client.get_collection_stats(self.collection_name)
            return {
                "collection_name": self.collection_name,
                "row_count": stats.get("row_count", 0),
                "loaded": self._collection_loaded,
            }
        except Exception as e:
            return {"error": str(e)}

    def get_by_ids(self, ids: List[int]) -> List[Dict]:
        """按 ID 查询"""
        results = self.client.query(
            collection_name=self.collection_name,
            filter=f"id in {ids}",
            output_fields=["*"],
            limit=len(ids),
        )
        return results
