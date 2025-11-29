#!/usr/bin/env python3
"""
同时启动前端和后端服务
"""

import os
import sys
import subprocess
import signal
import time
import threading
from concurrent.futures import ThreadPoolExecutor

class ServiceManager:
    def __init__(self):
        self.processes = {}
        self.running = True

    def start_backend(self):
        """启动后端服务"""
        try:
            print("🚀 启动后端服务...")
            self.processes['backend'] = subprocess.Popen(
                [sys.executable, "backend_server.py"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1
            )

            # 实时输出日志
            for line in iter(self.processes['backend'].stdout.readline, ''):
                if not self.running:
                    break
                print(f"[后端] {line}", end='')

            self.processes['backend'].wait()

        except Exception as e:
            print(f"❌ 后端服务启动失败: {e}")

    def start_frontend(self):
        """启动前端服务"""
        try:
            # 等待后端启动
            time.sleep(3)

            print("🎨 启动前端服务...")
            self.processes['frontend'] = subprocess.Popen(
                [sys.executable, "frontend_server.py"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1
            )

            # 实时输出日志
            for line in iter(self.processes['frontend'].stdout.readline, ''):
                if not self.running:
                    break
                print(f"[前端] {line}", end='')

            self.processes['frontend'].wait()

        except Exception as e:
            print(f"❌ 前端服务启动失败: {e}")

    def stop_all(self):
        """停止所有服务"""
        print("\n🛑 正在停止所有服务...")
        self.running = False

        for name, process in self.processes.items():
            if process and process.poll() is None:
                print(f"停止{name}服务...")
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()

def signal_handler(sig, frame):
    print('\n收到停止信号...')
    manager.stop_all()
    sys.exit(0)

if __name__ == "__main__":
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    print("="*60)
    print("🚀 ASR 服务管理器")
    print("="*60)
    print("📍 前端服务: http://localhost:7979")
    print("📍 后端API: http://localhost:8001")
    print("📖 API文档: http://localhost:8001/docs")
    print("="*60)
    print("按 Ctrl+C 停止所有服务\n")

    manager = ServiceManager()

    try:
        # 使用线程池同时启动前后端服务
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_backend = executor.submit(manager.start_backend)
            future_frontend = executor.submit(manager.start_frontend)

            # 等待所有任务完成
            future_backend.result()
            future_frontend.result()

    except KeyboardInterrupt:
        signal_handler(None, None)
    except Exception as e:
        print(f"❌ 服务启动失败: {e}")
        manager.stop_all()
        sys.exit(1)