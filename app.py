"""
基于 COV-BIGRU 语义相似度的中文医疗问答系统

API（全部使用 JSON 协议，AJAX 调用）:
  POST /api/ask        主问答接口   {dept, question}
  GET  /api/init       数据/模型状态
  GET  /api/departments  列出所有支持的科室
"""
from __future__ import annotations

import time
from typing import List, Tuple

from flask import Flask, jsonify, render_template, request

import config
from model.encoder import get_encoder
from vector_db.client import get_vectordb
from relational_db.client import get_rdb


app = Flask(__name__, template_folder="web/templates", static_folder="web/static")


# ----------------------------------------------------------------------
# 启动时延迟加载（避免 import 时的副作用）
# ----------------------------------------------------------------------
_encoder = None
_vdb = None
_rdb = None


def get_components():
    global _encoder, _vdb, _rdb
    if _encoder is None:
        _encoder = get_encoder()
    if _vdb is None:
        _vdb = get_vectordb()
    if _rdb is None:
        _rdb = get_rdb()
    return _encoder, _vdb, _rdb


# ----------------------------------------------------------------------
# 页面
# ----------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", departments=config.DEPARTMENTS)


# ----------------------------------------------------------------------
# API
# ----------------------------------------------------------------------
@app.route("/api/departments", methods=["GET"])
def api_departments():
    return jsonify({"ok": True, "data": config.DEPARTMENTS})


@app.route("/api/init", methods=["GET"])
def api_init():
    _, vdb, rdb = get_components()
    counts = {d: vdb.partitions[d].ntotal for d in config.DEPARTMENTS.keys()}
    return jsonify(
        {
            "ok": True,
            "data": {
                "vector_backend": config.VECTOR_DB_BACKEND,
                "rdb_backend": config.RDB_BACKEND,
                "encoder_mode": _encoder.mode,
                "department_counts": counts,
                "total_qa": rdb.count(),
            },
        }
    )


@app.route("/api/ask", methods=["POST"])
def api_ask():
    """
    主问答接口
    请求体：{"dept": "儿科", "question": "小儿肥胖的治疗方案"}
    响应体：
      {
        ok: true,
        data: {
          best: {id, sent, answer, similarity},
          candidates: [{id, sent, similarity}, ...]   // 备选相似问题
        }
      }
    """
    payload = request.get_json(silent=True) or {}
    dept_cn = (payload.get("dept") or "").strip()
    question = (payload.get("question") or "").strip()

    if not dept_cn:
        return jsonify({"ok": False, "msg": "请先选择问诊科室！"}), 400
    if not question:
        return jsonify({"ok": False, "msg": "请先输入您的问题！"}), 400

    dept_en = config.DEPT_CN2EN.get(dept_cn)
    if not dept_en:
        return jsonify({"ok": False, "msg": f"未知科室: {dept_cn}"}), 400

    encoder, vdb, rdb = get_components()

    t0 = time.time()
    # 1) 文本向量化
    q_vec = encoder.encode_one(question)
    # 2) 相似度计算
    results = vdb.search(dept_en, q_vec, top_k=config.TOP_K)
    if not results:
        return jsonify({"ok": False, "msg": "该科室暂无知识库，请先初始化数据。"}), 200

    # 3) 答案检索
    ids = [r[0] for r in results]
    rows = rdb.fetch_by_ids(ids)

    candidates: List[dict] = []
    for mid, sim in results:
        row = rows.get(str(mid))
        if not row:
            continue
        candidates.append(
            {
                "id": str(mid),
                "sent": row["sent"],
                "answer": row["answer"],
                "similarity": round(float(sim), 4),
            }
        )

    if not candidates:
        return jsonify({"ok": False, "msg": "未找到匹配答案。"}), 200

    # 最相似的一个作为主答案，其余 4 个作为备选
    best = candidates[0]
    similar_questions = [
        {"id": c["id"], "sent": c["sent"], "similarity": c["similarity"]}
        for c in candidates[1:]
    ]

    return jsonify(
        {
            "ok": True,
            "data": {
                "question": question,
                "department": dept_cn,
                "best": {
                    "id": best["id"],
                    "sent": best["sent"],
                    "answer": best["answer"],
                    "similarity": best["similarity"],
                },
                "similar_questions": similar_questions,
                "elapsed_ms": int((time.time() - t0) * 1000),
            },
        }
    )


# ----------------------------------------------------------------------
# 入口
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  基于 COV-BIGRU 语义相似度的中文医疗问答系统")
    print("=" * 60)
    print(f"  访问地址: http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    print("=" * 60)
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
    )
