"""
Enterprise RAG System - Embedding Manager

基于 BGE 模型的 embedding 服务：
- BAAI/bge-small-zh-v1.5 (中文优化，512维)
- BAAI/bge-base-en-v1.5 (英文，768维)
- 支持 CPU/GPU 切换
- 支持 batch embedding
- normalize_embeddings = True（对 IP 距离度量至关重要）

为什么使用 BGE？
- BGE 系列在 MTEB/C-MTEB 排行榜上表现优异
- 支持中英文混合检索
- 512 维在精度和性能之间取得良好平衡
- normalize 后可以使用 IP (Inner Product) 作为相似度度量
"""

from typing import List, Optional, Dict, Any
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np
from loguru import logger

from config.settings import get_settings
from utils.logger import get_logger

_log = get_logger(__name__)


class EmbeddingManager:
    """
    Embedding 管理器

    功能：
    1. 单文本/批量文本 embedding
    2. Document 列表 embedding（保留元数据）
    3. Query embedding（用于检索）
    4. CPU/GPU 设备切换

    设计要点：
    - normalize_embeddings=True 必须开启（与 Milvus IP metric 匹配）
    - batch_size 控制 GPU 内存使用
    - 线程安全的 embedding 调用
    """

    def __init__(self):
        self._settings = get_settings()
        self._embeddings: Optional[HuggingFaceEmbeddings] = None
        self._executor = ThreadPoolExecutor(max_workers=2)

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """延迟加载 embedding 模型"""
        if self._embeddings is None:
            _log.info(
                f"Loading embedding model: {self._settings.EMBEDDING_MODEL_NAME} "
                f"| device={self._settings.EMBEDDING_DEVICE} "
                f"| dim={self._settings.EMBEDDING_DIM}"
            )
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self._settings.EMBEDDING_MODEL_NAME,
                model_kwargs={
                    "device": self._settings.EMBEDDING_DEVICE,
                },
                encode_kwargs={
                    "normalize_embeddings": True,  # 关键！对 IP metric 必须 normalize
                    "batch_size": self._settings.EMBEDDING_BATCH_SIZE,
                },
            )
            _log.info(f"Embedding model loaded successfully")
        return self._embeddings

    def embed_query(self, query: str) -> List[float]:
        """
        单条查询 embedding

        Args:
            query: 查询文本

        Returns:
            List[float]: 512 维向量
        """
        vector = self.embeddings.embed_query(query)
        _log.debug(f"Query embedded: dim={len(vector)}, preview={query[:80]}...")
        return vector

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        批量文本 embedding

        Args:
            texts: 文本列表

        Returns:
            List[List[float]]: 向量列表
        """
        if not texts:
            return []
        vectors = self.embeddings.embed_documents(texts)
        _log.debug(f"Batch embedded: {len(texts)} texts → {len(vectors)} vectors, dim={len(vectors[0]) if vectors else 0}")
        return vectors

    def embed_document_objects(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """
        Embed Document 对象列表，保留元数据

        Args:
            documents: LangChain Document 列表

        Returns:
            List[Dict]: 包含 text, vector, metadata 的字典列表
        """
        texts = [doc.page_content for doc in documents]
        vectors = self.embed_documents(texts)

        results = []
        for doc, vec in zip(documents, vectors):
            results.append({
                "text": doc.page_content,
                "dense_vector": vec,
                "metadata": doc.metadata,
            })
        return results

    def embed_batch(self, texts: List[str], batch_size: Optional[int] = None) -> List[List[float]]:
        """
        分批 embedding（用于大批量文本，防止 OOM）

        Args:
            texts: 文本列表
            batch_size: 每批大小（默认使用配置值）

        Returns:
            List[List[float]]: 向量列表
        """
        bs = batch_size or self._settings.EMBEDDING_BATCH_SIZE
        all_vectors = []
        for i in range(0, len(texts), bs):
            batch = texts[i:i + bs]
            vectors = self.embed_documents(batch)
            all_vectors.extend(vectors)
            _log.debug(f"Batch [{i}:{i+len(batch)}] / {len(texts)} embedded")
        return all_vectors

    @property
    def dimension(self) -> int:
        return self._settings.EMBEDDING_DIM

    def switch_device(self, device: str):
        """切换设备（cpu/cuda）"""
        _log.info(f"Switching embedding device: {self._settings.EMBEDDING_DEVICE} → {device}")
        self._settings.EMBEDDING_DEVICE = device
        self._embeddings = None  # 重新加载
        _ = self.embeddings  # 触发加载

    def compute_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        计算两个向量的余弦相似度（即内积，因为已 normalize）

        IP (Inner Product) = cosine similarity when vectors are normalized.
        """
        return float(np.dot(vec1, vec2))
