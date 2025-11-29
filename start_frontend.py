#!/usr/bin/env python3
"""
启动前端服务
"""

import os
import sys
import subprocess
import signal

def signal_handler(sig, frame):
    print('\n🛑 正在停止前端服务...')
    sys.exit(0)

if __name__ == "__main__":
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    print("🎨 启动ASR前端服务...")
    print("📍 服务地址: http://localhost:7979")
    print("🔗 后端API: http://localhost:8001")
    print("按 Ctrl+C 停止服务\n")

    try:
        # 启动前端服务
        subprocess.run([
            sys.executable, "frontend_server.py"
        ], check=True)
    except KeyboardInterrupt:
        print("\n👋 前端服务已停止")
    except subprocess.CalledProcessError as e:
        print(f"❌ 启动失败: {e}")
        sys.exit(1)