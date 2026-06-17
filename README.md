# 中文医疗问答系统

基于深度学习的医疗问答系统，实现对用户提出的医疗问题进行智能回答。系统采用 COV-BIGRU 孪生网络架构，结合 BERT 预训练模型，能够准确匹配相似问题并返回专业的医疗建议。

## ✨ 功能特性

- **智能问答**：基于深度学习模型，精准匹配用户问题与知识库中的医疗问答对
- **科室分区**：支持 6 个科室（儿科、妇产科、男科、肿瘤科、内科、外科）的精准检索
- **相似问题推荐**：自动推荐 Top-5 相似问题，帮助用户快速找到相关信息
- **多轮答案更新**：支持最多 4 次备选答案切换，提高回答覆盖率
- **现代化界面**：响应式设计，美观的医疗主题界面
- **实时反馈**：打字机效果、加载动画、Toast 通知等交互体验

## 🏗️ 技术架构

### 模型架构

系统采用 COV-BIGRU 孪生网络架构：

1. **文本表示层**：使用 BERT-base-chinese 将输入文本转换为 768 维向量表示
2. **特征编码层**：
   - CNN：提取局部特征（384 个输出通道，卷积核大小 5）
   - BiGRU：捕获双向上下文依赖（隐藏层维度 192，双向输出 384）
   - 全连接层 + Batch Normalization：特征融合与归一化
3. **相似度计算**：L2 归一化后计算内积（等价于余弦相似度）

### 系统架构

```
用户输入 → 科室选择 → 文本向量化 → 向量库检索 → 数据库查询 → 答案返回
                    ↓                    ↓
              COV-BIGRU 编码器      FAISS 向量索引
                                      ↓
                               按科室分区检索
                                      ↓
                          相似度阈值过滤（0.6）
```

### 技术栈

| 模块 | 技术 |
|------|------|
| Web 框架 | Flask 2.3 |
| 深度学习 | PyTorch 2.1 + Transformers |
| 向量检索 | FAISS |
| 数据库 | SQLite（支持 MySQL） |
| 前端 | HTML5 + CSS3 + JavaScript |

## 📁 项目结构

```
中文医疗问答系统/
├── app.py                     # Flask Web 主入口
├── config.py                  # 全局配置文件
├── data_loader.py             # 数据初始化脚本
├── download_model.py          # BERT 模型下载脚本
├── start.py                   # 一键启动脚本
├── requirements.txt           # Python 依赖
├── data/
│   ├── medical_qa.json        # 医疗问答数据集（60万条）
│   ├── train_pairs.json       # 相似度训练对（167 条）
│   └── faiss_meta.json        # FAISS 向量元数据
├── model/
│   ├── cov_bigru.py           # COV-BIGRU 孪生网络模型
│   ├── dataset.py             # PyTorch 数据集类
│   ├── train.py               # 模型训练脚本
│   └── encoder.py             # 推理编码器
├── vector_db/
│   └── client.py              # FAISS 向量库客户端
├── relational_db/
│   └── client.py              # SQLite/MySQL 客户端
└── web/
    ├── templates/index.html   # 前端主页面
    └── static/css/style.css   # 样式文件
```

## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch 2.1+
- 16GB+ 内存（推荐）

### 安装依赖

```bash
pip install -r requirements.txt
```

### 下载 BERT 模型

```bash
python download_model.py
```

### 数据初始化

```bash
python data_loader.py
```

### 启动服务

```bash
python app.py
```

服务启动后，访问 http://127.0.0.1:5000 即可使用系统。

### 一键启动（推荐）

```bash
# 首次使用（训练 + 初始化 + 启动）
python start.py --init

# 已训练后，仅启动 Web
python start.py
```

## 📊 数据集

系统包含以下数据集：

1. **医疗问答数据集**：60万条高质量医疗问答对，覆盖 6 个科室
   - 儿科：小儿发烧、腹泻、感冒等常见问题
   - 妇产科：妊娠高血压、孕期护理等
   - 男科：前列腺疾病、性功能障碍等
   - 肿瘤科：肺癌、胃癌等常见肿瘤问题
   - 内科：高血压、糖尿病、心脏病等
   - 外科：阑尾炎、骨折、手术护理等

2. **相似度训练对**：16万 条语义相似度训练样本，用于训练孪生网络

## 🧪 模型训练

```bash
# 训练 COV-BIGRU 模型
python model/train.py

# 训练参数（可在 config.py 中修改）
# - 学习率：3e-3
# - 批次大小：64
# - 训练轮数：30
# - 损失函数：二元交叉熵（BCELoss）
```

## 🔧 配置说明

主要配置项位于 `config.py`：

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `BERT_MODEL_NAME` | `models/bert-base-chinese` | BERT 模型路径 |
| `VECTOR_DB_BACKEND` | `faiss` | 向量库后端（faiss/milvus） |
| `RDB_BACKEND` | `sqlite` | 关系数据库（sqlite/mysql） |
| `SIMILARITY_THRESHOLD` | `0.6` | 相似度匹配阈值 |
| `TOP_K` | `5` | 返回相似问题数量 |
| `FLASK_PORT` | `5000` | Web 服务端口 |

## 📝 API 接口

### 1. 初始化接口

```
GET /api/init
```

返回系统状态信息（向量库、数据库、编码器状态）。

### 2. 问答接口

```
POST /api/ask
Content-Type: application/json

{
  "dept": "儿科",
  "question": "宝宝发烧怎么办？"
}
```

返回：

```json
{
  "ok": true,
  "data": {
    "best": {
      "sent": "小儿发烧的处理方法",
      "answer": "建议物理降温，如温水擦浴...",
      "similarity": 0.95
    },
    "similar_questions": [
      {"sent": "小孩发烧吃什么药", "similarity": 0.88},
      {"sent": "婴儿发烧怎么办", "similarity": 0.82}
    ]
  }
}
```

## 📖 使用说明

1. **选择科室**：点击左侧科室卡片，选择咨询的科室
2. **输入问题**：在底部输入框中输入您的医疗问题
3. **获取答案**：点击发送按钮，系统返回最匹配的答案及相似度
4. **查看相似问题**：点击橙色标签可快速查看相似问题
5. **更新答案**：点击"换一条答案"按钮获取备选答案（最多 4 次）
6. **清空对话**：点击清空按钮重新开始

## ⚠️ 免责声明

本系统仅供参考和学习使用，不能替代专业医生的诊断和治疗建议。如有医疗需求，请咨询专业医疗机构和医生。