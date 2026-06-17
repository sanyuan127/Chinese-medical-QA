"""
全局配置文件
本系统涉及：
- 文本编码器：COV-BIGRU（BERT + CNN + BIGRU + FC + L2 归一化）
- 向量库：FAISS（开箱即用）
- 关系数据库：SQLite（开箱即用）
- Web 框架：Flask
"""
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ========== 国内镜像加速 ==========
# 设置 HuggingFace 镜像站点（解决国内网络问题）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 文本编码器相关 ---------------------------------------------------------
# 默认使用中文 BERT，联网时会自动从 HuggingFace 镜像下载模型权重。
# BERT_MODEL_NAME = "hfl/chinese-bert-wwm"  # 有兼容性问题
# BERT_MODEL_NAME = "bert-base-chinese"  # 标准中文 BERT，兼容性更好
BERT_MODEL_NAME = os.path.join(BASE_DIR, "models", "bert-base-chinese")  # 使用本地模型
MAX_SEQ_LEN = 20               # 句长上限（含特殊字符）
EMBED_DIM = 768                # BERT-base 隐藏层维度
ENCODER_DIM = 768              # 编码器最终输出向量维度

# 特征编码层参数 --------------------------------------------------------
CNN_IN_CHANNELS = 768
CNN_OUT_CHANNELS = 384
CNN_KERNEL_SIZE = 5
CNN_STRIDE = 1
CNN_PADDING = 0

BIGRU_INPUT_SIZE = 384
BIGRU_HIDDEN_SIZE = 192        # 双向 => 实际输出 384
BIGRU_BIDIRECTIONAL = True

# 训练超参数 -----------------------------------------------------------
LEARNING_RATE = 3e-3
BATCH_SIZE = 64
NUM_EPOCHS = 30
LOSS_FN = "BCELoss"            # 二元交叉熵
DEVICE = "cuda" if os.environ.get("USE_CUDA", "0") == "1" else "cpu"

# 推理阈值 -------------------------------------------------------------
SIMILARITY_THRESHOLD = 0.6
TOP_K = 5                      # 返回前 5 个相似问题

# 向量库 ----------------------------------------------------------------
# 'milvus' 使用 Milvus；'faiss' 使用本地 FAISS
VECTOR_DB_BACKEND = "faiss"
VECTOR_DIM = ENCODER_DIM

# 6 个科室分区 --------------------------------------------------------
DEPARTMENTS = {
    "pediatrics":      "儿科",
    "obgyn":           "妇产科",
    "andrology":       "男科",
    "oncology":        "肿瘤科",
    "internal_med":    "内科",
    "surgery":         "外科",
}
# 中文名 -> 英文名（用于查找 Milvus / FAISS 分区名）
DEPT_CN2EN = {v: k for k, v in DEPARTMENTS.items()}

# 关系数据库 ------------------------------------------------------------
# 'mysql' 使用 PyMySQL；'sqlite' 使用本地 SQLite（开箱即用）
RDB_BACKEND = "sqlite"
SQLITE_PATH = os.path.join(BASE_DIR, "data", "medical_qa.db")
MYSQL_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "root",
    "database": "medical_qa",
    "charset": "utf8mb4",
}

# 模型与向量索引路径 ----------------------------------------------------
MODEL_DIR = os.path.join(BASE_DIR, "models")
ENCODER_WEIGHTS = os.path.join(MODEL_DIR, "cov_bigru.pth")
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "data", "faiss_index.bin")
FAISS_META_PATH = os.path.join(BASE_DIR, "data", "faiss_meta.json")

# 训练数据 --------------------------------------------------------------
TRAIN_DATA_PATH = os.path.join(BASE_DIR, "data", "train_pairs.json")
QA_DATA_PATH = os.path.join(BASE_DIR, "data", "medical_qa.json")

# Web 服务 --------------------------------------------------------------
FLASK_HOST = "127.0.0.1"
FLASK_PORT = 5000
FLASK_DEBUG = False
