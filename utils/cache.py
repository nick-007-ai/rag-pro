"""
Enterprise RAG System - Redis Cache Module

缓存检索结果，加速重复查询：
- 基于 query 的语义哈希作为缓存 key
- 支持 TTL 过期
- 降级策略：Redis 不可用时降级为本地 LRU 缓存
"""

import hashlib
import json
import threading
from typing import Any, Dict, Optional
from collections import OrderedDict

from loguru import logger
from config.settings import get_settings

_log = logger.bind(trace_id="cache").bind(name="cache")


class LRUCache:
    """线程安全的 LRU 本地缓存（Redis 降级用）"""

    def __init__(self, max_size: int = 256):
        self._cache: OrderedDict = OrderedDict()
        self._max_size = max_size
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def set(self, key: str, value: Any):
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = value
            while len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

    def clear(self):
        with self._lock:
            self._cache.clear()


class CacheManager:
    """缓存管理器 - Redis 优先，LRU 降级"""

    def __init__(self):
        self._settings = get_settings()
        self._redis_client = None
        self._lru = LRUCache(max_size=256)
        self._redis_available = False
        self._init_redis()

    def _init_redis(self):
        """尝试初始化 Redis 连接"""
        try:
            import redis
            self._redis_client = redis.Redis(
                host=self._settings.REDIS_HOST,
                port=self._settings.REDIS_PORT,
                db=self._settings.REDIS_DB,
                socket_connect_timeout=2,
                socket_timeout=2,
                decode_responses=True,
            )
            self._redis_client.ping()
            self._redis_available = True
            _log.info(f"Redis connected: {self._settings.REDIS_HOST}:{self._settings.REDIS_PORT}")
        except Exception as e:
            _log.warning(f"Redis unavailable ({e}), falling back to LRU cache")

    def _make_key(self, query: str, prefix: str = "rag") -> str:
        """生成缓存 key（基于 query 的 MD5 哈希）"""
        normalized = query.strip().lower()
        hash_val = hashlib.md5(normalized.encode()).hexdigest()[:16]
        return f"{prefix}:{hash_val}"

    def get(self, query: str) -> Optional[Dict[str, Any]]:
        """获取缓存的检索结果"""
        key = self._make_key(query)
        try:
            if self._redis_available and self._redis_client:
                val = self._redis_client.get(key)
                if val:
                    _log.debug(f"Cache HIT (redis): {key}")
                    return json.loads(val)
            # Fallback to LRU
            val = self._lru.get(key)
            if val:
                _log.debug(f"Cache HIT (lru): {key}")
            return val
        except Exception as e:
            _log.warning(f"Cache get error: {e}")
            return self._lru.get(key)

    def set(self, query: str, result: Dict[str, Any]):
        """缓存检索结果"""
        key = self._make_key(query)
        ttl = self._settings.REDIS_CACHE_TTL
        try:
            result_json = json.dumps(result, ensure_ascii=False, default=str)
            if self._redis_available and self._redis_client:
                self._redis_client.setex(key, ttl, result_json)
            self._lru.set(key, result)
            _log.debug(f"Cache SET: {key}, ttl={ttl}s")
        except Exception as e:
            _log.warning(f"Cache set error: {e}")
            self._lru.set(key, result)

    def clear(self):
        """清空缓存"""
        self._lru.clear()
        if self._redis_available and self._redis_client:
            self._redis_client.flushdb()
        _log.info("Cache cleared")


# 全局单例
_cache_instance: Optional[CacheManager] = None


def get_cache() -> CacheManager:
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = CacheManager()
    return _cache_instance
