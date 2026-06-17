"""
数据录入脚本

将医疗问答数据按科室写入数据库与向量库。

数据格式（data/medical_qa.json）:
[
  {"dept": "肿瘤科", "sent": "...", "answer": "..."},
  ...
]
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Dict

import numpy as np

import config
from model.encoder import get_encoder
from vector_db.client import get_vectordb
from relational_db.client import get_rdb


def load_qa_data(path: str = config.QA_DATA_PATH) -> List[Dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"问答数据不存在: {path}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def build_all():
    """把全部数据写入向量库 + MySQL"""
    items = load_qa_data()
    encoder = get_encoder()
    vdb = get_vectordb()
    rdb = get_rdb()

    # 按科室分批处理（节省内存）
    by_dept: Dict[str, List[Dict]] = {dept: [] for dept in config.DEPARTMENTS.values()}
    for it in items:
        dept_cn = it["dept"]
        if dept_cn not in by_dept:
            print(f"[WARN] 未知科室: {dept_cn}，已跳过")
            continue
        by_dept[dept_cn].append(it)

    # 1) 清空旧数据
    vdb.reset()
    # SQLite 简单起见直接重建表
    if config.RDB_BACKEND == "sqlite":
        rdb.impl.conn.execute("DELETE FROM medical_qa")
        rdb.impl.conn.commit()

    # 2) 逐科室编码 + 入库
    total = 0
    for dept_cn, rows in by_dept.items():
        if not rows:
            continue
        dept_en = config.DEPT_CN2EN.get(dept_cn)
        if not dept_en:
            print(f"[WARN] 未知科室: {dept_cn}，已跳过")
            continue
        texts = [r["sent"] for r in rows]
        vecs = encoder.encode(texts)  # (N, 768)
        for i, r in enumerate(rows):
            # MySQL ID：使用 "科室英文名_序号" 保证全局唯一
            mysql_id = f"{dept_en}_{i}"
            vdb.insert(dept_en, vecs[i], mysql_id)
            rdb.insert(mysql_id, r["sent"], r["answer"])
            total += 1
    vdb.save()
    print(f"[Init] 完成。共写入 {total} 条 QA，向量库 + MySQL 已就绪。")


if __name__ == "__main__":
    build_all()
