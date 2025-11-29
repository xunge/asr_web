# ASR 语音识别服务

一个基于前后端分离架构的现代化语音识别服务，支持 Whisper 和 SenseVoice 模型的音频文件识别。

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8+-green.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-red.svg)
![Vue.js](https://img.shields.io/badge/Vue.js-3.0+-brightgreen.svg)

## ✨ 特性

### 🎯 核心功能
- **多模型支持**: 支持 Whisper-large-v3-turbo 和 SenseVoice Small 模型
- **文件上传识别**: 支持 WAV, MP3, M4A, FLAC, OGG 等多种音频格式
- **实时音频播放**: 内置音频播放器，支持播放速度和音量调节
- **拖拽上传**: 支持拖拽文件到上传区域
- **多语言支持**: 支持中文、英文、日文、韩文等多种语言
- **时间戳输出**: 可选择是否输出详细时间戳信息

### 🏗️ 架构特性
- **前后端分离**: 采用现代化架构，前端和后端独立部署
- **API代理**: 前端服务自动代理API请求到后端
- **响应式设计**: 完美适配桌面端和移动端
- **实时状态监控**: 显示服务器状态和模型加载情况
- **异步处理**: 支持异步操作，提高并发性能

### 🎨 用户体验
- **美观界面**: 现代化Bootstrap 5设计
- **直观操作**: 简洁易用的用户界面
- **实时反馈**: 丰富的状态提示和进度显示
- **结果管理**: 支持复制、下载识别结果

## 🚀 快速开始

### 环境要求

- Python 3.8+
- CUDA 11.8+ (可选，用于GPU加速)
- 8GB+ GPU内存 (推荐24GB+)
- Node.js 14+ (可选，用于前端开发)

### 安装依赖

```bash
# 克隆项目
git clone <repository-url>
cd asr

# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 配置模型路径

编辑 `config.py` 文件，修改模型路径：

```python
AVAILABLE_MODELS = {
    "whisper-large-v3-turbo": {
        "model_path": "/path/to/your/whisper-large-v3-turbo/",
        "display_name": "Whisper Large V3 Turbo",
        "description": "OpenAI Whisper模型，支持多语言识别",
        "use_vllm": True
    },
    "sensevoice-small": {
        "model_path": "/path/to/your/sensevoice-small/",
        "display_name": "SenseVoice Small",
        "description": "阿里巴巴SenseVoice模型，中文优化",
        "use_vllm": False
    }
}
```

### 启动服务

#### 方式一：同时启动前后端（推荐）
```bash
python start_all.py
```

#### 方式二：分别启动
```bash
# 终端1：启动后端服务
python start_backend.py

# 终端2：启动前端服务
python start_frontend.py
```

#### 方式三：直接启动
```bash
# 后端服务
python backend_server.py

# 前端服务
python frontend_server.py
```

### Docker部署

```bash
# 使用Docker Compose
docker-compose up -d
```

## 📖 使用指南

### Web界面

访问 http://localhost:7979 使用Web界面：

1. **选择模型**: 在模型选择区域选择要使用的ASR模型
2. **上传音频**:
   - 点击"选择音频文件"按钮选择文件
   - 或直接拖拽音频文件到上传区域
3. **播放预览**: 使用内置播放器预览音频内容
4. **配置参数**: 设置识别语言、任务类型、温度参数等
5. **开始识别**: 点击"开始识别"按钮进行语音识别
6. **查看结果**: 查看识别结果，支持复制和下载

### API接口

#### 上传音频识别

```bash
curl -X POST "http://localhost:7979/api/v1/transcribe" \
  -F "file=@audio.wav" \
  -F 'config={"language":"zh","task":"transcribe","temperature":0.0,"return_timestamps":true}' \
  -F 'model_settings={"model_name":"whisper-large-v3-turbo","use_vllm":true}'
```

#### 模型切换

```bash
curl -X POST "http://localhost:7979/api/v1/models/switch" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "whisper-large-v3-turbo",
    "use_vllm": true
  }'
```

#### 健康检查

```bash
curl http://localhost:7979/api/v1/health
```

#### 获取模型列表

```bash
curl http://localhost:7979/api/v1/models
```

## 🔧 配置说明

### 环境变量

```bash
# API配置
API_HOST=0.0.0.0
API_PORT=8001

# 前端配置
FRONTEND_HOST=0.0.0.0
FRONTEND_PORT=7979

# 后端API地址（前端连接用）
BACKEND_BASE_URL=http://localhost:8001

# 模型配置
DEFAULT_MODEL_NAME=whisper-large-v3-turbo
GPU_MEMORY_UTILIZATION=0.85
MAX_CONCURRENCY=4

# 文件配置
MAX_AUDIO_SIZE=10000  # MB (10GB, effectively unlimited)
MAX_AUDIO_LENGTH=21600  # seconds (6 hours)
```

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情

## 🙏 致谢

- [OpenAI Whisper](https://github.com/openai/whisper) - 强大的多语言ASR模型
- [SenseVoice](https://github.com/modelscope/SenseVoice) - 阿里巴巴的多语言ASR模型
- [FastAPI](https://fastapi.tiangolo.com/) - 现代、快速的Web框架
- [Bootstrap](https://getbootstrap.com/) - 响应式CSS框架
- [Transformers](https://github.com/huggingface/transformers) - Hugging Face模型库
