"""
Enterprise RAG System - Index Manager

管理 Milvus 索引的创建、重建和优化。

索引策略说明：

1. HNSW (Dense):
   - M=16: 每个节点最多 16 个邻居，平衡精度和内存
   - efConstruction=64: 构建时搜索深度，更高=更精确但更慢
   - metric=IP: Inner Product，因为 BGE embedding 已 normalize

2. SPARSE_INVERTED_INDEX (Sparse):
   - BM25 k1=1.5: 词频饱和度，比默认 1.2 更强调词频
   - b=0.75: 文档长度归一化，标准值
   - drop_ratio_build=0.1: 构建时丢弃 10% 最低频词，减少索引大小
   - DAAT_MAXSCORE: 最优 top-k 检索算法
"""

from typing import Dict, Any, Optional
from loguru import logger
from pymilvus import utility
from vectorstore.milvus_client import MilvusClientManager
from utils.logger import get_logger

_log = get_logger(__name__)


class IndexManager:
    """
    索引管理器

    职责：
    - 创建/删除索引
    - 索引状态检查
    - 搜索参数推荐
    """

    def __init__(self, milvus_manager: MilvusClientManager):
        self._milvus = milvus_manager

    def create_all_indexes(self):
        """创建全部索引"""
        params = self._milvus._schema_builder.get_index_params()

        # Dense HNSW
        self._milvus.client.create_index(
            collection_name=self._milvus.collection_name,
            index_params=params["dense"],
        )
        _log.info(f"Dense HNSW index created: M=16, efConstruction=64, metric=IP")

        # Sparse SPARSE_INVERTED_INDEX
        self._milvus.client.create_index(
            collection_name=self._milvus.collection_name,
            index_params=params["sparse"],
        )
        _log.info(f"Sparse index created: SPARSE_INVERTED_INDEX, k1=1.5, b=0.75")

    def rebuild_index(self, index_name: str):
        """重建指定索引"""
        _log.info(f"Rebuilding index: {index_name}")
        self._milvus.client.drop_index(
            collection_name=self._milvus.collection_name,
            index_name=index_name,
        )
        self.create_all_indexes()
        _log.info(f"Index {index_name} rebuilt")

    def get_index_info(self) -> Dict[str, Any]:
        """获取索引信息"""
        try:
            indexes = self._milvus.client.list_indexes(self._milvus.collection_name)
            info = {}
            for idx_name in indexes:
                desc = self._milvus.client.describe_index(
                    self._milvus.collection_name, idx_name
                )
                info[idx_name] = desc
            return info
        except Exception as e:
            return {"error": str(e)}

    def get_search_params(self, search_type: str = "hybrid") -> Dict[str, Any]:
        """
        获取推荐搜索参数

        Args:
            search_type: "dense" | "sparse" | "hybrid"

        Returns:
            Dict: 搜索参数
        """
        if search_type == "dense":
            return {
                "metric_type": "IP",
                "params": {"nprobe": 16, "ef": 128},
                "limit": 10,
            }
        elif search_type == "sparse":
            return {
                "metric_type": "BM25",
                "params": {"drop_ratio_search": 0.1},
                "limit": 10,
            }
        else:  # hybrid
            return {
                "dense": {
                    "metric_type": "IP",
                    "params": {"nprobe": 16, "ef": 128},
                    "limit": 20,
                },
                "sparse": {
                    "metric_type": "BM25",
                    "params": {"drop_ratio_search": 0.1},
                    "limit": 20,
                },
                "ranker": "RRF",
                "rrf_k": 60,
                "limit": 10,
            }
