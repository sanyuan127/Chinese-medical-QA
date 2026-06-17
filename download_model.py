"""
下载 BERT 模型到本地目录
"""
import os
import requests
from tqdm import tqdm

# 模型保存目录
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "bert-base-chinese")
os.makedirs(MODEL_DIR, exist_ok=True)

# 需要下载的文件
FILES = [
    "config.json",
    "vocab.txt",
    "pytorch_model.bin",
    "tokenizer_config.json",
    "special_tokens_map.json",
]

# 使用国内镜像
BASE_URL = "https://hf-mirror.com/bert-base-chinese/resolve/main/"

def download_file(url, dest):
    if os.path.exists(dest):
        print(f"  已存在: {os.path.basename(dest)}")
        return True

    print(f"  下载: {os.path.basename(dest)}")
    try:
        resp = requests.get(url, stream=True, timeout=60, verify=False)
        resp.raise_for_status()
        total = int(resp.headers.get('content-length', 0))
        with open(dest, 'wb') as f:
            with tqdm(total=total, unit='B', unit_scale=True, desc=os.path.basename(dest)) as pbar:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        return True
    except Exception as e:
        print(f"  下载失败: {e}")
        return False

def main():
    print("=" * 50)
    print("下载 bert-base-chinese 模型到本地...")
    print(f"目标目录: {MODEL_DIR}")
    print("=" * 50)

    import urllib3
    urllib3.disable_warnings()

    success = True
    for fname in FILES:
        url = BASE_URL + fname
        dest = os.path.join(MODEL_DIR, fname)
        if not download_file(url, dest):
            success = False

    if success:
        print("\n下载完成！模型已保存到:", MODEL_DIR)
    else:
        print("\n部分文件下载失败，请检查网络后重试。")

    return MODEL_DIR if success else None

if __name__ == "__main__":
    main()
