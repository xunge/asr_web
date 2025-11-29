#!/usr/bin/env python3
"""
启动后端API服务
"""

import os
import sys
import subprocess
import signal
import time

def signal_handler(sig, frame):
    print('\n🛑 正在停止后端服务...')
    sys.exit(0)

if __name__ == "__main__":
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    print("🚀 启动ASR后端API服务...")
    print("📍 服务地址: http://localhost:8001")
    print("📖 API文档: http://localhost:8001/docs")
    print("❤️  健康检查: http://localhost:8001/health")
    print("按 Ctrl+C 停止服务\n")

    try:
        # 启动后端服务
        subprocess.run([
            sys.executable, "backend_server.py"
        ], check=True)
    except KeyboardInterrupt:
        print("\n👋 后端服务已停止")
    except subprocess.CalledProcessError as e:
        print(f"❌ 启动失败: {e}")
        sys.exit(1)