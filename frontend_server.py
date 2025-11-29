#!/usr/bin/env python3
"""
ASR前端服务
前后端分离架构的前端服务
"""

import os
import sys
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
import httpx

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    FRONTEND_HOST,
    FRONTEND_PORT,
    BACKEND_BASE_URL,
    LOG_LEVEL
)

import logging

# 设置日志
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="ASR Frontend Service",
    description="ASR前端服务 - 提供静态文件和代理功能",
    version="2.0.0"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# 挂载静态文件
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.exists(static_dir):
    # 挂载静态文件到/static路径
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
else:
    logger.warning(f"Static directory not found: {static_dir}")

# 后端API客户端，增加超时配置
backend_client = httpx.AsyncClient(
    base_url=BACKEND_BASE_URL,
    timeout=120.0,  # 统一超时120秒（模型切换可能需要更长时间）
    limits=httpx.Limits(max_keepalive_connections=None, max_connections=None)  # 移除连接限制
)

@app.get("/")
async def root():
    """根路径重定向到前端主页"""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return RedirectResponse(url="/index.html")
    else:
        return {
            "message": "ASR Frontend Service",
            "status": "running",
            "static_dir": static_dir,
            "note": "Static files not found. Please ensure the static directory exists."
        }

@app.get("/index.html")
async def serve_index():
    """提供前端主页"""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        from fastapi.responses import FileResponse
        return FileResponse(index_path)
    else:
        return JSONResponse(
            {"error": "Frontend not found", "message": "index.html not found"},
            status_code=404
        )

# API代理路由
@app.api_route("/api/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def proxy_api(request: Request, path: str):
    """代理API请求到后端服务"""
    try:
        # 构建后端URL
        backend_url = f"/api/v1/{path}"

        # 获取请求数据
        headers = dict(request.headers)
        headers.pop("host", None)  # 移除host头

        # 获取请求体
        body = await request.body()

        # 发送请求到后端
        response = await backend_client.request(
            method=request.method,
            url=backend_url,
            headers=headers,
            content=body,
            params=request.query_params
        )

        # 返回响应
        return JSONResponse(
            content=response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text,
            status_code=response.status_code,
            headers=dict(response.headers)
        )

    except httpx.RequestError as e:
        logger.error(f"Backend request failed: {e}")
        return JSONResponse(
            {"error": "Backend service unavailable", "detail": str(e)},
            status_code=503
        )
    except Exception as e:
        logger.error(f"Proxy error: {e}")
        return JSONResponse(
            {"error": "Internal server error", "detail": str(e)},
            status_code=500
        )

# 兼容性路由 - 支持旧的API路径
@app.get("/health")
async def health_proxy():
    """健康检查代理"""
    try:
        response = await backend_client.get("/health")
        return response.json()
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": "Backend unavailable",
            "detail": str(e)
        }

@app.get("/models")
async def models_proxy():
    """模型列表代理"""
    try:
        response = await backend_client.get("/api/v1/models")
        return response.json()
    except Exception as e:
        return {
            "error": "Models endpoint unavailable",
            "detail": str(e)
        }

@app.post("/models/switch")
async def switch_model_proxy(request: Request):
    """模型切换代理"""
    try:
        data = await request.json()
        response = await backend_client.post("/api/v1/models/switch", json=data)
        return response.json()
    except Exception as e:
        return {
            "error": "Model switch endpoint unavailable",
            "detail": str(e)
        }

@app.post("/transcribe")
async def transcribe_proxy(request: Request):
    """转录代理"""
    try:
        # 获取表单数据
        form_data = await request.form()

        # 构建multipart数据
        files = {}
        data = {}

        for key, value in form_data.items():
            if hasattr(value, 'file'):
                # 文件字段
                files[key] = (value.filename, await value.read(), value.content_type)
            else:
                # 普通字段
                data[key] = value

        response = await backend_client.post("/api/v1/transcribe", files=files, data=data)
        return response.json()
    except Exception as e:
        return {
            "error": "Transcribe endpoint unavailable",
            "detail": str(e)
        }

@app.get("/api")
async def api_info_proxy():
    """API信息代理"""
    try:
        response = await backend_client.get("/api/v1")
        return response.json()
    except Exception as e:
        return {
            "error": "API info endpoint unavailable",
            "detail": str(e)
        }

# 关闭事件
@app.on_event("shutdown")
async def shutdown_event():
    """关闭事件"""
    await backend_client.aclose()
    logger.info("Frontend service stopped")

# 启动信息
@app.on_event("startup")
async def print_startup_info():
    """打印启动信息"""
    print("\n" + "="*60)
    print("🎨 ASR Frontend Service")
    print("="*60)
    print(f"🌐 Host: {FRONTEND_HOST}:{FRONTEND_PORT}")
    print(f"📱 Frontend URL: http://{FRONTEND_HOST}:{FRONTEND_PORT}")
    print(f"🔗 Backend URL: {BACKEND_BASE_URL}")
    print(f"📁 Static Dir: {static_dir}")
    print("="*60)
    print("✅ Frontend service is ready!")
    print("="*60 + "\n")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "frontend_server:app",
        host=FRONTEND_HOST,
        port=FRONTEND_PORT,
        reload=True,
        log_level=LOG_LEVEL.lower(),
        access_log=True
    )