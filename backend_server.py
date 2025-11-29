#!/usr/bin/env python3
"""
ASR后端API服务
前后端分离架构的后端服务
"""

import os
import sys
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = '5'

from config import (
    API_HOST,
    API_PORT,
    API_TITLE,
    API_VERSION,
    LOG_LEVEL,
    UPLOAD_DIR,
    OUTPUT_DIR,
    DEFAULT_MODEL_NAME,
    AVAILABLE_MODELS
)

# 设置日志
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 确保目录存在
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时执行
    logger.info("🚀 Starting ASR Backend Service...")

    # 初始化默认模型
    try:
        from api.models import model_manager

        # 检查默认模型路径是否存在
        default_model_config = AVAILABLE_MODELS.get(DEFAULT_MODEL_NAME)
        if default_model_config and os.path.exists(default_model_config["model_path"]):
            device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
            success = await model_manager.load_model(
                DEFAULT_MODEL_NAME,
                default_model_config["model_path"],
                device
            )
            if success:
                logger.info(f"✅ Default model '{DEFAULT_MODEL_NAME}' loaded successfully")
            else:
                logger.warning(f"⚠️ Failed to load default model '{DEFAULT_MODEL_NAME}'")
        else:
            logger.warning(f"⚠️ Default model path not found: {default_model_config.get('model_path') if default_model_config else 'None'}")

    except Exception as e:
        logger.error(f"❌ Failed to initialize default model: {e}")

    logger.info("✅ Backend service started successfully")

    yield

    # 关闭时执行
    logger.info("🛑 Shutting down ASR Backend Service...")
    try:
        from api.models import model_manager
        await model_manager.unload_current_model()
        logger.info("✅ Models unloaded successfully")
    except Exception as e:
        logger.error(f"❌ Error during shutdown: {e}")

    logger.info("🧹 Backend service stopped")


# 自定义中间件来处理大文件上传
class MaxFileSizeMiddleware:
    def __init__(self, app, max_size: int = None):
        self.app = app
        self.max_size = max_size  # 以字节为单位

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST":
            # 检查是否为文件上传请求
            content_type = scope.get("headers", {})
            content_type_str = None
            for header in content_type:
                if header[0].decode("utf-8").lower() == "content-type":
                    content_type_str = header[1].decode("utf-8")
                    break

            # 如果是文件上传，绕过大小限制检查
            if content_type_str and "multipart/form-data" in content_type_str:
                return await self.app(scope, receive, send)

        return await self.app(scope, receive, send)

# 创建FastAPI应用
app = FastAPI(
    title=API_TITLE,
    description="ASR Backend API Service - 前后端分离架构",
    version=API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# 添加大文件处理中间件
app.add_middleware(MaxFileSizeMiddleware, max_size=10000*1024*1024)  # 10GB

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:7979",
        "http://localhost:3000",
        "http://127.0.0.1:7979",
        "http://127.0.0.1:3000",
        "*"  # 开发环境允许所有源，生产环境应该限制具体域名
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# 挂载静态文件
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

# 包含API路由
from api.routes import router
app.include_router(router, prefix="/api/v1", tags=["ASR"])

# 根路径重定向到API文档
@app.get("/")
async def root():
    """根路径"""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")

@app.get("/health")
async def simple_health():
    """简单健康检查"""
    import torch
    from api.models import model_manager

    model_info = model_manager.get_current_model_info()

    return {
        "status": "healthy",
        "service": "asr-backend",
        "version": API_VERSION,
        "gpu_available": torch.cuda.is_available(),
        "model_loaded": model_info["model_loaded"],
        "current_model": model_info["current_model"]
    }

# 异常处理器
@app.exception_handler(404)
async def not_found_handler(request, exc):
    """404错误处理"""
    return {
        "error": "Not Found",
        "message": f"Resource not found: {request.url.path}",
        "status_code": 404
    }

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """500错误处理"""
    logger.error(f"Internal server error: {exc}")
    return {
        "error": "Internal Server Error",
        "message": "An internal error occurred",
        "status_code": 500
    }

# 启动信息
@app.on_event("startup")
async def print_startup_info():
    """打印启动信息"""
    print("\n" + "="*60)
    print("🚀 ASR Backend Service")
    print("="*60)
    print(f"📋 Title: {API_TITLE}")
    print(f"🌐 Host: {API_HOST}:{API_PORT}")
    print(f"📖 API Docs: http://{API_HOST}:{API_PORT}/docs")
    print(f"❤️  Health Check: http://{API_HOST}:{API_PORT}/health")
    print(f"📁 Uploads: {UPLOAD_DIR}")
    print(f"📁 Outputs: {OUTPUT_DIR}")
    print(f"🤖 Default Model: {DEFAULT_MODEL_NAME}")
    print("="*60)
    print("✅ Backend service is ready!")
    print("="*60 + "\n")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend_server:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
        log_level=LOG_LEVEL.lower(),
        access_log=True
    )