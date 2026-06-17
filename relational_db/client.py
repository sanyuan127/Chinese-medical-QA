"""
关系数据库

字段：
  ID       VARCHAR(30)  主键，对应向量库返回的 id
  sent     TEXT         中文问题
  answer   TEXT         中文答案

默认后端：SQLite（开箱即用）。如需切换到 MySQL，把 config.RDB_BACKEND 改为 'mysql'
并 `pip install pymysql`。
"""
from __future__ import annotations

import os
import sqlite3
import threading
from typing import List, Dict, Optional

import config


class _MySQLWrapper:
    """MySQL 包装（需要 PyMySQL）"""

    def __init__(self):
        try:
            import pymysql  # type: ignore
        except ImportError as e:
            raise RuntimeError("请先 pip install pymysql") from e
        self.pymysql = pymysql
        self.conn = pymysql.connect(**config.MYSQL_CONFIG)
        self._create_table()

    def _create_table(self):
        sql = """
        CREATE TABLE IF NOT EXISTS medical_qa (
            ID    VARCHAR(30) NOT NULL PRIMARY KEY,
            sent  TEXT NOT NULL,
            answer TEXT NOT NULL
        ) CHARACTER SET utf8mb4
        """
        with self.conn.cursor() as cur:
            cur.execute(sql)
        self.conn.commit()

    def insert(self, id_: str, sent: str, answer: str):
        sql = "INSERT INTO medical_qa (ID, sent, answer) VALUES (%s, %s, %s) " \
              "ON DUPLICATE KEY UPDATE sent=VALUES(sent), answer=VALUES(answer)"
        with self.conn.cursor() as cur:
            cur.execute(sql, (id_, sent, answer))
        self.conn.commit()

    def fetch_by_ids(self, ids: List[str]) -> Dict[str, Dict]:
        if not ids:
            return {}
        fmt = ",".join(["%s"] * len(ids))
        sql = f"SELECT ID, sent, answer FROM medical_qa WHERE ID IN ({fmt})"
        with self.conn.cursor(self.pymysql.cursors.DictCursor) as cur:
            cur.execute(sql, ids)
            rows = cur.fetchall()
        return {r["ID"]: {"sent": r["sent"], "answer": r["answer"]} for r in rows}

    def close(self):
        self.conn.close()


class _SQLiteWrapper:
    """SQLite 包装（默认）"""

    def __init__(self):
        os.makedirs(os.path.dirname(config.SQLITE_PATH), exist_ok=True)
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(config.SQLITE_PATH, check_same_thread=False)
        self.conn.execute("PRAGMA encoding = 'UTF-8'")
        self._create_table()

    def _create_table(self):
        sql = """
        CREATE TABLE IF NOT EXISTS medical_qa (
            ID    TEXT NOT NULL PRIMARY KEY,
            sent  TEXT NOT NULL,
            answer TEXT NOT NULL
        )
        """
        with self.lock:
            self.conn.execute(sql)
            self.conn.commit()

    def insert(self, id_: str, sent: str, answer: str):
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO medical_qa (ID, sent, answer) VALUES (?, ?, ?)",
                (str(id_), sent, answer),
            )
            self.conn.commit()

    def fetch_by_ids(self, ids: List[str]) -> Dict[str, Dict]:
        if not ids:
            return {}
        placeholders = ",".join(["?"] * len(ids))
        sql = f"SELECT ID, sent, answer FROM medical_qa WHERE ID IN ({placeholders})"
        with self.lock:
            cur = self.conn.execute(sql, [str(i) for i in ids])
            rows = cur.fetchall()
        return {
            str(r[0]): {"sent": r[1], "answer": r[2]} for r in rows
        }

    def close(self):
        self.conn.close()

    def count(self) -> int:
        with self.lock:
            cur = self.conn.execute("SELECT COUNT(*) FROM medical_qa")
            return cur.fetchone()[0]


class RelationalDB:
    """统一关系数据库访问接口"""

    _instance = None

    def __init__(self):
        if config.RDB_BACKEND == "mysql":
            self.impl = _MySQLWrapper()
        else:
            self.impl = _SQLiteWrapper()
        print(f"[RDB] 使用后端: {config.RDB_BACKEND}")

    # ---- 写入 -------------------------------------------------------
    def insert(self, id_: str, sent: str, answer: str):
        self.impl.insert(id_, sent, answer)

    # ---- 批量按 ID 查询 ---------------------------------------------
    def fetch_by_ids(self, ids: List[str]) -> Dict[str, Dict]:
        return self.impl.fetch_by_ids(ids)

    def count(self) -> int:
        if hasattr(self.impl, "count"):
            return self.impl.count()
        # MySQL
        with self.impl.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM medical_qa")
            return cur.fetchone()[0]

    def close(self):
        self.impl.close()


def get_rdb() -> RelationalDB:
    if RelationalDB._instance is None:
        RelationalDB._instance = RelationalDB()
    return RelationalDB._instance
