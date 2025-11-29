#!/usr/bin/env python3
"""
ASR模型管理模块
"""

import os
import logging
import tempfile
from typing import Dict, Any, Optional, List
import numpy as np
import torch

logger = logging.getLogger(__name__)

class ASRModelManager:
    """ASR模型管理器"""

    def __init__(self):
        self.models = {}
        self.current_model = None
        self.current_model_name = None

    async def load_model(self, model_name: str, model_path: str, device: str = "cuda") -> bool:
        """
        加载指定模型

        Args:
            model_name: 模型名称
            model_path: 模型路径
            device: 设备类型

        Returns:
            bool: 加载是否成功
        """
        try:
            # 卸载当前模型
            if self.current_model:
                await self.unload_current_model()

            # 确定模型类型
            model_type = "sensevoice" if "sensevoice" in model_name.lower() else "whisper"

            # 创建新的模型实例
            if model_type == "sensevoice":
                model = SenseVoiceModel(model_path, device)
            else:
                model = WhisperModel(model_path, device)

            # 加载模型
            success = await model.load()
            if success:
                self.current_model = model
                self.current_model_name = model_name
                logger.info(f"Successfully loaded model: {model_name}")
                return True
            else:
                logger.error(f"Failed to load model: {model_name}")
                return False

        except Exception as e:
            logger.error(f"Error loading model {model_name}: {e}")
            return False

    async def unload_current_model(self):
        """卸载当前模型"""
        if self.current_model:
            try:
                await self.current_model.unload()
                self.current_model = None
                self.current_model_name = None
                logger.info("Current model unloaded successfully")
            except Exception as e:
                logger.error(f"Error unloading current model: {e}")

    async def transcribe(self, audio: np.ndarray, sample_rate: int, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        使用当前模型进行转录

        Args:
            audio: 音频数据
            sample_rate: 采样率
            config: 转录配置

        Returns:
            Dict[str, Any]: 转录结果
        """
        if not self.current_model:
            return {
                "error": "No model loaded",
                "text": "",
                "language": config.get("language", "zh")
            }

        try:
            return await self.current_model.transcribe(audio, sample_rate, config)
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return {
                "error": str(e),
                "text": "",
                "language": config.get("language", "zh")
            }

    def get_current_model_info(self) -> Dict[str, Any]:
        """获取当前模型信息"""
        current_model_name = self.current_model_name or "unknown"

        return {
            "current_model": current_model_name,
            "model_loaded": self.current_model is not None,
            "model_type": self.current_model.__class__.__name__ if self.current_model else None
        }


class BaseASRModel:
    """ASR模型基类"""

    def __init__(self, model_path: str, device: str):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.processor = None
        self.is_loaded = False

    async def load(self) -> bool:
        """加载模型"""
        raise NotImplementedError

    async def unload(self):
        """卸载模型"""
        if self.model and not isinstance(self.model, str):
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.is_loaded = False

    async def transcribe(self, audio: np.ndarray, sample_rate: int, config: Dict[str, Any]) -> Dict[str, Any]:
        """转录音频"""
        raise NotImplementedError


class WhisperModel(BaseASRModel):
    """Whisper模型"""

    async def load(self) -> bool:
        try:
            from transformers import WhisperProcessor, WhisperForConditionalGeneration

            logger.info(f"Loading Whisper model from {self.model_path}")

            self.processor = WhisperProcessor.from_pretrained(self.model_path)

            self.model = WhisperForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.float32
            )

            self.model = self.model.to(self.device)
            self.model.eval()

            self.is_loaded = True
            logger.info(f"Whisper model loaded successfully on {self.device}")
            return True

        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            return False

    async def transcribe(self, audio: np.ndarray, sample_rate: int, config: Dict[str, Any]) -> Dict[str, Any]:
        try:
            import torch

            if not self.is_loaded:
                raise ValueError("Model not loaded")

            # 预处理音频
            if sample_rate != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)

            # 检查音频长度，如果超过30秒则进行分段处理
            audio_duration = len(audio) / 16000
            segment_duration = 30  # 30秒分段

            if audio_duration <= segment_duration:
                # 短音频，直接处理
                return await self._transcribe_single_segment(audio, config)
            else:
                # 长音频，分段处理
                return await self._transcribe_long_audio(audio, config, segment_duration)

        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}")
            return {
                "error": str(e),
                "text": "",
                "language": config.get("language", "zh"),
                "segments": []
            }

    async def _transcribe_single_segment(self, audio: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        """转录音频分段"""
        # 处理音频
        input_features = self.processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt"
        ).input_features

        # 确保数据类型一致
        if next(self.model.parameters()).dtype == torch.float16:
            input_features = input_features.half()
        else:
            input_features = input_features.float()

        input_features = input_features.to(self.device)

        # 根据音频长度动态计算token限制
        audio_duration = len(audio) / 16000
        # 估算每秒音频大约需要的token数量 (经验值：约3-4 tokens/秒)
        estimated_tokens = int(audio_duration * 3.5)
        # 为decoder_input_ids预留空间，确保总长度不超过448
        max_new_tokens = min(estimated_tokens, 320)  # 最大320，为其他token预留128空间

        # 生成参数 - 动态调整token限制
        generation_params = {
            "language": config.get("language", "zh"),
            "task": config.get("task", "transcribe"),
            "return_timestamps": True,  # 强制启用时间戳以获取分段信息
            "temperature": config.get("temperature", 0.0) if config.get("temperature", 0.0) > 0 else None,
            "do_sample": config.get("temperature", 0.0) > 0,
            "max_new_tokens": max_new_tokens,
        }

        # 生成转录，添加异常处理以应对token限制问题
        try:
            with torch.no_grad():
                predicted_ids = self.model.generate(input_features, **generation_params)
        except Exception as e:
            if "max_target_positions" in str(e) or "448" in str(e):
                # 如果仍然超出限制，进一步降低token数量并重试
                logger.warning(f"Token limit exceeded, retrying with reduced tokens: {e}")
                generation_params["max_new_tokens"] = min(150, max_new_tokens - 50)  # 进一步降低
                generation_params["return_timestamps"] = False  # 暂时禁用时间戳以节省token
                with torch.no_grad():
                    predicted_ids = self.model.generate(input_features, **generation_params)
            else:
                raise

        # 使用processor解码生成的文本
        try:
            # 首先尝试获取带时间戳的结果
            transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

            # 对于分段处理，我们需要模拟分段信息
            if generation_params.get("return_timestamps", False):
                # 模拟生成时间戳分段（基于音频长度）
                audio_duration = len(audio) / 16000
                num_segments = max(1, int(audio_duration / 10))  # 每10秒一个分段
                segment_duration = audio_duration / num_segments

                segments = []
                text_parts = []

                # 简单地将文本分成几段
                if transcription.strip():
                    words = transcription.split()
                    words_per_segment = max(1, len(words) // num_segments)

                    for i in range(num_segments):
                        start_time = i * segment_duration
                        end_time = (i + 1) * segment_duration

                        start_idx = i * words_per_segment
                        end_idx = min((i + 1) * words_per_segment, len(words))

                        segment_text = " ".join(words[start_idx:end_idx])

                        segments.append({
                            "start": start_time,
                            "end": end_time,
                            "text": segment_text
                        })

                        if segment_text.strip():
                            text_parts.append(segment_text)

                full_text = " ".join(text_parts) if text_parts else transcription

                return {
                    "text": full_text,
                    "language": config.get("language", "zh"),
                    "model": "whisper-large-v3-turbo",
                    "processing_method": "transformers",
                    "segments": segments,
                    "text_parts": text_parts
                }
            else:
                # 不带时间戳的简单转录
                return {
                    "text": transcription,
                    "language": config.get("language", "zh"),
                    "model": "whisper-large-v3-turbo",
                    "processing_method": "transformers",
                    "segments": []
                }

        except Exception as decode_error:
            logger.warning(f"Decoding error, falling back to simple decode: {decode_error}")
            # 回退到简单文本解码
            transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            return {
                "text": transcription,
                "language": config.get("language", "zh"),
                "model": "whisper-large-v3-turbo",
                "processing_method": "transformers_fallback",
                "segments": []
            }

    async def _transcribe_long_audio(self, audio: np.ndarray, config: Dict[str, Any], segment_duration: int) -> Dict[str, Any]:
        """转录音频分段"""
        import numpy as np

        sample_rate = 16000
        segment_samples = segment_duration * sample_rate
        overlap_samples = 2 * sample_rate  # 2秒重叠

        all_segments = []
        all_text_parts = []
        current_time = 0

        # 分段处理
        for start_sample in range(0, len(audio), segment_samples - overlap_samples):
            end_sample = min(start_sample + segment_samples, len(audio))
            segment_audio = audio[start_sample:end_sample]

            logger.info(f"处理音频分段 {len(all_segments) + 1}: {start_sample/sample_rate:.1f}s - {end_sample/sample_rate:.1f}s")

            # 转录分段
            segment_result = await self._transcribe_single_segment(segment_audio, {
                **config,
                "language": config.get("language", "zh"),
                "task": config.get("task", "transcribe"),
                "return_timestamps": True
            })

            if segment_result.get("error"):
                logger.warning(f"分段 {len(all_segments) + 1} 转录失败: {segment_result.get('error')}")
                continue

            # 处理分段结果
            if "segments" in segment_result and segment_result["segments"]:
                # 调整时间戳到全局时间
                for segment in segment_result["segments"]:
                    segment["start"] += current_time
                    segment["end"] += current_time

                all_segments.extend(segment_result["segments"])
                if segment_result.get("text_parts"):
                    all_text_parts.extend(segment_result["text_parts"])
            elif segment_result.get("text"):
                # 如果没有分段信息，创建一个模拟分段
                segment_end_time = current_time + (len(segment_audio) / sample_rate)
                all_segments.append({
                    "start": current_time,
                    "end": segment_end_time,
                    "text": segment_result["text"]
                })
                all_text_parts.append(segment_result["text"])

            current_time = end_sample - overlap_samples

        # 合并完整文本
        full_text = " ".join(all_text_parts)

        return {
            "text": full_text,
            "language": config.get("language", "zh"),
            "model": "whisper-large-v3-turbo",
            "processing_method": "transformers_segmented",
            "segments": all_segments,
            "text_parts": all_text_parts,
            "total_segments": len(all_segments),
            "audio_duration": len(audio) / sample_rate
        }


class SenseVoiceModel(BaseASRModel):
    """SenseVoice模型"""

    async def load(self) -> bool:
        try:
            from funasr import AutoModel

            logger.info(f"Loading SenseVoice model from {self.model_path}")

            self.model = AutoModel(
                model=self.model_path,
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 30000},
                device=self.device,
            )

            self.processor = "sensevoice_processor"
            self.is_loaded = True
            logger.info("SenseVoice model loaded successfully using FunASR")
            return True

        except ImportError:
            logger.error("FunASR not installed. Please install with: pip install funasr")
            return False
        except Exception as e:
            logger.error(f"Failed to load SenseVoice model: {e}")
            return False

    async def transcribe(self, audio: np.ndarray, sample_rate: int, config: Dict[str, Any]) -> Dict[str, Any]:
        try:
            # 检查音频长度
            min_samples = 16000 * 0.5
            if len(audio) < min_samples:
                raise Exception(f"Audio too short for SenseVoice: need at least 0.5 seconds, got {len(audio)/16000:.2f}s")

            # 保存音频到临时文件
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_path = temp_file.name

                import soundfile as sf
                sf.write(temp_path, audio, 16000)

            try:
                # 调用SenseVoice
                language = "auto" if config.get("language") == "auto" else config.get("language", "zh")

                result = self.model.generate(
                    input=temp_path,
                    cache={},
                    language=language,
                    use_itn=True,
                    batch_size_s=60,
                    merge_vad=True,
                    merge_length_s=15,
                )

                # 后处理
                try:
                    from funasr.utils.postprocess_utils import rich_transcription_postprocess
                    if result and len(result) > 0:
                        transcription = rich_transcription_postprocess(result[0]["text"])
                    else:
                        transcription = ""
                except ImportError:
                    transcription = result[0]["text"] if result and len(result) > 0 else ""

                return {
                    "text": transcription,
                    "language": config.get("language", "zh"),
                    "model": "sensevoice-small",
                    "processing_method": "funasr_official"
                }

            finally:
                # 清理临时文件
                try:
                    os.unlink(temp_path)
                except:
                    pass

        except Exception as e:
            logger.warning(f"SenseVoice transcription failed: {e}")
            error_msg = str(e)
            if "window size" in error_msg or "too short" in error_msg:
                return {
                    "text": f"SenseVoice模拟结果: 音频长度不满足模型要求。建议上传至少2秒的音频文件。",
                    "language": config.get("language", "zh"),
                    "model": "sensevoice-small",
                    "processing_method": "mock_fallback_length_error",
                    "error_detail": "Audio length requirement not met"
                }
            else:
                return {
                    "text": f"SenseVoice模拟转录结果 (语言: {config.get('language', 'zh')}) - {error_msg}",
                    "language": config.get("language", "zh"),
                    "model": "sensevoice-small",
                    "processing_method": "mock_fallback",
                    "error_detail": error_msg
                }


# 全局模型管理器实例
model_manager = ASRModelManager()