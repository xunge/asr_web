#!/usr/bin/env python3
"""
ASR API路由模块
"""

import os
import logging
import time
from typing import Dict, Any, List
import torch
import numpy as np
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from api.models import model_manager
from config import AVAILABLE_MODELS

logger = logging.getLogger(__name__)

# 创建路由器
router = APIRouter()

# 请求模型
class TranscriptionConfig(BaseModel):
    """转录配置"""
    language: str = "zh"
    task: str = "transcribe"
    temperature: float = 0.0
    return_timestamps: bool = True

class ModelSwitchRequest(BaseModel):
    """模型切换请求"""
    model_name: str = Field(..., description="要切换到的模型名称")
    use_vllm: bool = Field(None, description="是否使用VLLM加速")

class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    model_loaded: bool
    current_model: str
    gpu_available: bool
    device: str

class ModelsResponse(BaseModel):
    """模型列表响应"""
    available_models: Dict[str, Any]
    current_model: str
    loaded_models: List[str]

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查端点"""
    gpu_available = torch.cuda.is_available()
    model_info = model_manager.get_current_model_info()

    return HealthResponse(
        status="healthy",
        model_loaded=model_info["model_loaded"],
        current_model=model_info["current_model"],
        gpu_available=gpu_available,
        device="cuda" if gpu_available else "cpu"
    )

@router.get("/models", response_model=ModelsResponse)
async def get_models():
    """获取可用模型列表"""
    model_info = model_manager.get_current_model_info()

    return ModelsResponse(
        available_models=AVAILABLE_MODELS,
        current_model=model_info["current_model"],
        loaded_models=[model_info["current_model"]] if model_info["current_model"] else []
    )

@router.post("/models/switch")
async def switch_model(request: ModelSwitchRequest):
    """切换模型"""
    try:
        model_name = request.model_name
        if not model_name:
            raise HTTPException(status_code=400, detail="模型名称不能为空")

        # 检查模型是否可用
        if model_name not in AVAILABLE_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"模型 '{model_name}' 不可用。可用模型: {list(AVAILABLE_MODELS.keys())}"
            )

        # 获取模型配置
        model_config = AVAILABLE_MODELS[model_name]
        model_path = model_config["model_path"]

        # 检查模型路径是否存在
        if not os.path.exists(model_path):
            raise HTTPException(
                status_code=404,
                detail=f"模型路径不存在: {model_path}"
            )

        # 切换模型
        device = "cuda" if torch.cuda.is_available() else "cpu"
        success = await model_manager.load_model(model_name, model_path, device)

        if not success:
            raise HTTPException(status_code=500, detail="模型加载失败")

        logger.info(f"Model switched successfully to: {model_name}")

        return {
            "status": "success",
            "message": f"模型已切换到 {model_name}",
            "current_model": model_name,
            "model_loaded": True
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Model switching failed: {e}")
        raise HTTPException(status_code=500, detail=f"模型切换失败: {str(e)}")

@router.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    config: str = Form('{}'),
    model_settings: str = Form('{}')
):
    """转录音频文件"""
    try:
        # 解析配置
        try:
            import json
            config_data = json.loads(config)
            transcription_config = TranscriptionConfig(**config_data)
        except:
            transcription_config = TranscriptionConfig()

        try:
            model_data = json.loads(model_settings)
            # model_settings 在新架构中主要用于日志记录
        except:
            model_data = {}

        # 验证文件类型
        allowed_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg']
        if not any(file.filename.lower().endswith(ext) for ext in allowed_extensions):
            raise HTTPException(status_code=400, detail="不支持的音频格式")

        # 读取文件
        audio_bytes = await file.read()

        # 检查文件大小 (10GB限制)
        if len(audio_bytes) > 10000 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="文件太大，请上传小于10GB的文件")

        # 加载和预处理音频
        audio, sample_rate = await load_audio_from_bytes(audio_bytes)
        audio = preprocess_audio(audio, sample_rate)

        # 检查音频长度 (6小时限制)
        duration = len(audio) / 16000
        if duration > 21600:  # 6 hours
            raise HTTPException(status_code=413, detail="音频太长，请上传小于6小时的音频")

        # 转录
        start_time = time.time()
        result = await model_manager.transcribe(
            audio,
            16000,
            transcription_config.dict()
        )
        processing_time = time.time() - start_time

        # 添加元数据
        result["processing_time"] = processing_time
        result["filename"] = file.filename
        result["duration"] = duration

        return {
            "status": "success",
            "result": result
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise HTTPException(status_code=500, detail=f"转录失败: {str(e)}")

@router.get("/api")
async def api_info():
    """API信息端点"""
    return {
        "message": "ASR API Service",
        "version": "2.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
        "models": "/models",
        "transcribe": "/transcribe",
        "architecture": "backend_frontend_separated"
    }


# 音频处理辅助函数
async def load_audio_from_bytes(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """从字节数据加载音频"""
    try:
        import io
        import soundfile as sf
        import librosa

        # 使用soundfile
        audio, sr = sf.read(io.BytesIO(audio_bytes))
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)  # 转换为单声道
        return audio, sr

    except Exception as e:
        logger.warning(f"Failed to load audio with soundfile: {e}")
        try:
            # 使用librosa作为备选
            import io
            audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
            return audio, sr
        except Exception as e2:
            logger.error(f"Failed to load audio with librosa: {e2}")
            raise ValueError(f"无法加载音频文件: {e2}")

def preprocess_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """预处理音频"""
    try:
        import librosa
        # 重采样到目标采样率
        if sample_rate != 16000:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)

        # 简单的标准化
        if len(audio) > 0:
            audio = audio / np.max(np.abs(audio)) * 0.95

        return audio
    except ImportError:
        # 如果librosa不可用，返回原始音频
        if sample_rate != 16000:
            # 简单重采样（线性插值）
            ratio = 16000 / sample_rate
            new_length = int(len(audio) * ratio)
            old_indices = np.arange(len(audio))
            new_indices = np.linspace(0, len(audio) - 1, new_length)
            audio = np.interp(new_indices, old_indices, audio)
        return audio