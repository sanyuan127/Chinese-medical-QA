"""
一键启动脚本：训练 + 初始化数据 + 启动 Web 服务
使用：
  python start.py --init     # 第一次：先训练再初始化向量库
  python start.py --train    # 仅训练
  python start.py --build    # 仅初始化数据
  python start.py            # 直接启动 Web（无训练也无初始化时使用 BERT fallback）
"""
import argparse
import sys
import os


def banner(msg):
    print("\n" + "=" * 60)
    print(f"  {msg}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="训练 COV-BIGRU 模型")
    parser.add_argument("--build", action="store_true", help="构建向量库与数据库")
    parser.add_argument("--init", action="store_true", help="等价于 --train --build")
    parser.add_argument("--port", type=int, default=5000, help="Web 端口")
    args = parser.parse_args()

    if args.init:
        args.train = True
        args.build = True

    # 1) 训练
    if args.train:
        banner("Step 1/3 训练 COV-BIGRU 模型")
        from model import train as train_mod
        train_mod.main()

    # 2) 初始化数据
    if args.build:
        banner("Step 2/3 构建向量库与数据库")
        from data_loader import build_all
        build_all()

    # 3) 启动 Web
    banner("Step 3/3 启动 Web 服务")
    import config
    config.FLASK_PORT = args.port
    from app import app
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=False,
    )


if __name__ == "__main__":
    main()
