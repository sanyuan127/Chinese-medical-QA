"""
向量库模块
- 默认实现：FAISS（Milvus 需要额外服务；FAISS 是开箱即用的等价方案）
- 支持按 6 个科室分区
- 距离度量：内积（已 L2 归一化，等价于余弦相似度）
- ID 全程使用完整字符串 mysql_id（如 "pediatrics_0"），与 SQLite 主键一致
"""
from __future__ import annotations

import json
import os
import threading
from typing import Dict, List, Tuple

import numpy as np

import config

# 延迟加载
try:
    import faiss  # type: ignore
    _FAISS_OK = True
except Exception:
    _FAISS_OK = False
    faiss = None  # type: ignore


class VectorDB:
    """
    多分区向量库，每个分区对应一个科室。
    每个分区的索引都是独立的 IndexFlatIP。
    """

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.dim = config.VECTOR_DIM
        self.partitions: Dict[str, "faiss.IndexFlatIP"] = {}
        # 存储完整 mysql_id 字符串，与 SQLite 主键一一对应
        self.id_maps: Dict[str, List[str]] = {}
        self.id_counters: Dict[str, int] = {}
        self._load_or_init()

    # ------------------------------------------------------------------
    def _load_or_init(self):
        if not _FAISS_OK:
            raise RuntimeError("未安装 faiss，请先运行 `pip install faiss-cpu`")

        # 只依赖 faiss_meta.json（向量保存在 JSON 中）
        if os.path.exists(config.FAISS_META_PATH):
            self._load()
        else:
            for dept in config.DEPARTMENTS.keys():
                self._new_partition(dept)

    def _new_partition(self, dept: str):
        self.partitions[dept] = faiss.IndexFlatIP(self.dim)
        self.id_maps[dept] = []
        self.id_counters[dept] = 0

    def _load(self):
        for dept in config.DEPARTMENTS.keys():
            self._new_partition(dept)
        with open(config.FAISS_META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        for dept in config.DEPARTMENTS.keys():
            ids = meta[dept]["ids"]
            vecs = np.array(meta[dept]["vectors"], dtype=np.float32)
            if vecs.size:
                self.partitions[dept].add(vecs)
            self.id_maps[dept] = ids
            self.id_counters[dept] = meta[dept]["counter"]

    def save(self):
        meta = {}
        for dept in config.DEPARTMENTS.keys():
            idx = self.partitions[dept]
            n = idx.ntotal
            vecs = np.zeros((n, self.dim), dtype=np.float32)
            if n > 0:
                for i in range(n):
                    vecs[i] = idx.reconstruct(i)
            meta[dept] = {
                "ids": self.id_maps[dept],
                "vectors": vecs.tolist(),
                "counter": self.id_counters[dept],
            }
        os.makedirs(os.path.dirname(config.FAISS_META_PATH), exist_ok=True)
        with open(config.FAISS_META_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)

    # ------------------------------------------------------------------
    # 插入：返回完整 mysql_id
    # ------------------------------------------------------------------
    def insert(self, dept: str, vector: np.ndarray, mysql_id: str) -> str:
        """插入一个向量，返回完整 mysql_id"""
        if dept not in self.partitions:
            raise ValueError(f"未知科室: {dept}")
        with VectorDB._lock:
            v = vector.astype(np.float32).reshape(1, -1)
            norm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
            v = v / norm
            self.partitions[dept].add(v)
            self.id_maps[dept].append(mysql_id)
            return mysql_id

    # ------------------------------------------------------------------
    # 搜索：返回完整 mysql_id（与 SQLite 主键一致）
    # ------------------------------------------------------------------
    def search(
        self, dept: str, query_vec: np.ndarray, top_k: int = config.TOP_K
    ) -> List[Tuple[str, float]]:
        """返回 [(mysql_id, similarity), ...]"""
        if dept not in self.partitions:
            raise ValueError(f"未知科室: {dept}")
        idx = self.partitions[dept]
        if idx.ntotal == 0:
            return []
        q = query_vec.astype(np.float32).reshape(1, -1)
        norm = np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
        q = q / norm
        k = min(top_k, idx.ntotal)
        sims, locs = idx.search(q, k)
        results: List[Tuple[str, float]] = []
        for sim, loc in zip(sims[0].tolist(), locs[0].tolist()):
            loc_i = int(loc)
            if loc_i < 0 or loc_i >= len(self.id_maps[dept]):
                continue
            mysql_id = self.id_maps[dept][loc_i]
            results.append((mysql_id, float(sim)))
        return results

    def reset(self):
        for dept in list(self.partitions.keys()):
            self._new_partition(dept)


# ----------------------------------------------------------------------
# 全局单例
# ----------------------------------------------------------------------
_instance: VectorDB | None = None


def get_vectordb() -> VectorDB:
    global _instance
    if _instance is None:
        _instance = VectorDB()
    return _instance
