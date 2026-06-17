# Chinese Medical QA System

A deep learning-based medical question answering system that provides intelligent responses to medical questions posed by users. The system employs a COV-BIGRU Siamese network architecture combined with a BERT pre-trained model to accurately match similar questions and return professional medical advice.

## ✨ Features

- **Intelligent QA**: Based on deep learning models, accurately matches user questions with medical QA pairs in the knowledge base
- **Department Partitioning**: Supports precise retrieval across 6 departments (Pediatrics, Obstetrics & Gynecology, Andrology, Oncology, Internal Medicine, Surgery)
- **Similar Question Recommendation**: Automatically recommends Top-5 similar questions to help users quickly find relevant information
- **Multi-round Answer Update**: Supports up to 4 alternative answer switches to improve answer coverage
- **Modern Interface**: Responsive design with a beautiful medical-themed interface
- **Real-time Feedback**: Typewriter effects, loading animations, Toast notifications, and other interactive experiences

## 🏗️ Technical Architecture

### Model Architecture

The system adopts a COV-BIGRU Siamese network architecture:

1. **Text Representation Layer**: Uses BERT-base-chinese to convert input text into 768-dimensional vector representations
2. **Feature Encoding Layer**:
   - CNN: Extracts local features (384 output channels, kernel size 5)
   - BiGRU: Captures bidirectional context dependencies (hidden dimension 192, bidirectional output 384)
   - Fully Connected Layer + Batch Normalization: Feature fusion and normalization
3. **Similarity Calculation**: Computes inner product after L2 normalization (equivalent to cosine similarity)

### System Architecture

```
User Input → Department Selection → Text Vectorization → Vector Database Retrieval → Database Query → Answer Return
                    ↓                    ↓
              COV-BIGRU Encoder      FAISS Vector Index
                                      ↓
                               Department-specific Retrieval
                                      ↓
                          Similarity Threshold Filter (0.6)
```

### Technology Stack

| Module | Technology |
|--------|------------|
| Web Framework | Flask 2.3 |
| Deep Learning | PyTorch 2.1 + Transformers |
| Vector Retrieval | FAISS |
| Database | SQLite (MySQL supported) |
| Frontend | HTML5 + CSS3 + JavaScript |

## 📁 Project Structure

```
Chinese Medical QA System/
├── app.py                     # Flask Web Entry
├── config.py                  # Global Configuration
├── data_loader.py             # Data Initialization Script
├── download_model.py          # BERT Model Download Script
├── start.py                   # One-click Startup Script
├── requirements.txt           # Python Dependencies
├── data/
│   ├── medical_qa.json        # Medical QA Dataset (600,000 entries)
│   ├── train_pairs.json       # Similarity Training Pairs (167 entries)
│   └── faiss_meta.json        # FAISS Vector Metadata
├── model/
│   ├── cov_bigru.py           # COV-BIGRU Siamese Network Model
│   ├── dataset.py             # PyTorch Dataset Class
│   ├── train.py               # Model Training Script
│   └── encoder.py             # Inference Encoder
├── vector_db/
│   └── client.py              # FAISS Vector Database Client
├── relational_db/
│   └── client.py              # SQLite/MySQL Client
└── web/
    ├── templates/index.html   # Frontend Main Page
    └── static/css/style.css   # Style File
```

## 🚀 Quick Start

### Environment Requirements

- Python 3.8+
- PyTorch 2.1+
- 16GB+ RAM (recommended)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Download BERT Model

```bash
python download_model.py
```

### Initialize Data

```bash
python data_loader.py
```

### Start Service

```bash
python app.py
```

After the service starts, visit http://127.0.0.1:5000 to use the system.

### One-click Startup (Recommended)

```bash
# First use (training + initialization + startup)
python start.py --init

# After training, only start Web
python start.py
```

## 📊 Dataset

The system includes the following datasets:

1. **Medical QA Dataset**: 60 high-quality medical QA pairs covering 6 departments
   - Pediatrics: Common issues like fever, diarrhea, colds in children
   - Obstetrics & Gynecology: Gestational hypertension, prenatal care, etc.
   - Andrology: Prostate diseases, sexual dysfunction, etc.
   - Oncology: Common tumors like lung cancer, gastric cancer, etc.
   - Internal Medicine: Hypertension, diabetes, heart diseases, etc.
   - Surgery: Appendicitis, fractures, surgical care, etc.

2. **Similarity Training Pairs**: 167t semantic similarity training samples for training the Siamese network

## 🧪 Model Training

```bash
# Train COV-BIGRU model
python model/train.py

# Training parameters (modifiable in config.py)
# - Learning rate: 3e-3
# - Batch size: 64
# - Training epochs: 30
# - Loss function: Binary Cross Entropy (BCELoss)
```

## 🔧 Configuration

Main configuration items are in `config.py`:

| Configuration | Default Value | Description |
|---------------|---------------|-------------|
| `BERT_MODEL_NAME` | `models/bert-base-chinese` | BERT model path |
| `VECTOR_DB_BACKEND` | `faiss` | Vector database backend (faiss/milvus) |
| `RDB_BACKEND` | `sqlite` | Relational database (sqlite/mysql) |
| `SIMILARITY_THRESHOLD` | `0.6` | Similarity matching threshold |
| `TOP_K` | `5` | Number of similar questions to return |
| `FLASK_PORT` | `5000` | Web service port |

## 📝 API Endpoints

### 1. Initialization Endpoint

```
GET /api/init
```

Returns system status information (vector database, database, encoder status).

### 2. QA Endpoint

```
POST /api/ask
Content-Type: application/json

{
  "dept": "儿科",
  "question": "宝宝发烧怎么办？"
}
```

Response:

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

## 📖 Usage Instructions

1. **Select Department**: Click on the department cards on the left to select the department for consultation
2. **Input Question**: Enter your medical question in the input box at the bottom
3. **Get Answer**: Click the send button, the system returns the most matching answer with similarity
4. **View Similar Questions**: Click on orange tags to quickly view similar questions
5. **Update Answer**: Click "换一条答案" button to get alternative answers (up to 4 times)
6. **Clear Conversation**: Click clear button to start over

## ⚠️ Disclaimer

This system is for reference and learning purposes only and cannot replace professional medical diagnosis and treatment advice. For medical needs, please consult professional medical institutions and doctors.