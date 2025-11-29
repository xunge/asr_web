import os
import logging
from typing import Dict, Any, Optional
import torch

# Setup logger
logger = logging.getLogger(__name__)


# =================== Environment Configuration ===================
# Set environment variables before importing VLLM
if torch.version.cuda == '11.8':
    os.environ["TRITON_PTXAS_PATH"] = "/usr/local/cuda-11.8/bin/ptxas"

# Available models configuration
AVAILABLE_MODELS = {
    "sensevoice-small": {
        "model_path": "/home/jiang/model/SenseVoiceSmall/",
        "display_name": "SenseVoice Small",
        "description": "Alibaba's multilingual ASR model, optimized for Chinese and other Asian languages",
        "supports_multilingual": True,
        "default_language": "zh",
        "vllm_compatible": False,  # May need custom implementation
        "max_tokens": 1024,
        "sample_rate": 16000
    },
    "whisper-large-v3-turbo": {
        "model_path": "/home/jiang/model/whisper-large-v3-turbo/",
        "display_name": "Whisper Large V3 Turbo",
        "description": "Optimized Whisper model, 8x faster than large-v3 with minimal quality loss",
        "supports_multilingual": True,
        "default_language": "zh",
        "vllm_compatible": True,
        "max_tokens": 448,
        "sample_rate": 16000
    }
}

# Default model to use
DEFAULT_MODEL_NAME = "sensevoice-small"

# Model configuration
MODEL_NAME = os.getenv("ASR_MODEL_NAME", DEFAULT_MODEL_NAME)
MODEL_PATH = AVAILABLE_MODELS.get(MODEL_NAME, AVAILABLE_MODELS[DEFAULT_MODEL_NAME])["model_path"]

# Service configuration
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "8"))
GPU_MEMORY_UTILIZATION = float(os.getenv("GPU_MEMORY_UTILIZATION", "0.85"))
TENSOR_PARALLEL_SIZE = int(os.getenv("TENSOR_PARALLEL_SIZE", "1"))
MAX_MODEL_LEN = int(os.getenv("MAX_MODEL_LEN", "4096"))
SWAP_SPACE = int(os.getenv("SWAP_SPACE", "0"))
BLOCK_SIZE = int(os.getenv("BLOCK_SIZE", "256"))

# Audio processing configuration
MAX_AUDIO_SIZE = int(os.getenv("MAX_AUDIO_SIZE", "10000"))  # MB (10GB, effectively unlimited)
SUPPORTED_AUDIO_FORMATS = [".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".webm"]
DEFAULT_SAMPLE_RATE = 16000
MAX_AUDIO_LENGTH = int(os.getenv("MAX_AUDIO_LENGTH", "1800"))  # 30 minutes in seconds

# VLLM configuration
VLLM_USE_V1 = os.getenv("VLLM_USE_V1", "1")  # Use V1 for better performance
TRUST_REMOTE_CODE = os.getenv("TRUST_REMOTE_CODE", "true")
ENFORCE_EAGER = os.getenv("ENFORCE_EAGER", "false")
DISABLE_MM_PREPROCESSOR_CACHE = os.getenv("DISABLE_MM_PREPROCESSOR_CACHE", "true")

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# API Configuration - Backend Service
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8001"))  # 后端服务端口
API_TITLE = "ASR Backend API Service"
API_VERSION = "2.0.0"

# Frontend Service Configuration
FRONTEND_HOST = os.getenv("FRONTEND_HOST", "0.0.0.0")
FRONTEND_PORT = int(os.getenv("FRONTEND_PORT", "7979"))  # 前端服务端口

# Backend API URL (for frontend to connect)
BACKEND_BASE_URL = os.getenv("BACKEND_BASE_URL", "http://localhost:8001")

# File storage
UPLOAD_DIR = "/home/jiang/project/asr/uploads"
OUTPUT_DIR = "/home/jiang/project/asr/outputs"

# Task configuration
ENABLE_BACKGROUND_TASKS = os.getenv("ENABLE_BACKGROUND_TASKS", "true")
TASK_TIMEOUT = int(os.getenv("TASK_TIMEOUT", "3600"))  # 1 hour

# Model switching
ENABLE_MODEL_SWITCHING = os.getenv("ENABLE_MODEL_SWITCHING", "true")
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "/tmp/asr_models")

# Feature flags
ENABLE_SPEAKER_DIARIZATION = os.getenv("ENABLE_SPEAKER_DIARIZATION", "false")
ENABLE_TIMESTAMP_OUTPUT = os.getenv("ENABLE_TIMESTAMP_OUTPUT", "true")
ENABLE_CONFIDENCE_SCORES = os.getenv("ENABLE_CONFIDENCE_SCORES", "false")

def get_model_config(model_name: Optional[str] = None) -> Dict[str, Any]:
    """Get configuration for a specific model."""
    if model_name is None:
        model_name = MODEL_NAME

    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Model '{model_name}' not available. Available models: {list(AVAILABLE_MODELS.keys())}")

    return AVAILABLE_MODELS[model_name]

def list_available_models() -> Dict[str, Dict[str, Any]]:
    """List all available models with their configurations."""
    return AVAILABLE_MODELS.copy()

