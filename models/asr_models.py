import os
import logging
import json
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import torch
from transformers import AutoTokenizer, AutoProcessor
from config import get_model_config

logger = logging.getLogger(__name__)

class BaseASRModel(ABC):
    """Base class for all ASR models."""

    def __init__(self, model_name: str, model_path: str, **kwargs):
        """
        Initialize ASR model.

        Args:
            model_name: Name of the model
            model_path: Path or identifier for the model
            **kwargs: Additional model-specific parameters
        """
        self.model_name = model_name
        self.model_path = model_path
        self.config = get_model_config(model_name)
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_loaded = False

    @abstractmethod
    def load_model(self, **kwargs):
        """Load the model and required components."""
        pass

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int, **kwargs) -> Dict[str, Any]:
        """
        Transcribe audio to text.

        Args:
            audio: Audio array
            sample_rate: Sample rate of the audio
            **kwargs: Additional transcription parameters

        Returns:
            Dictionary containing transcription results
        """
        pass

    @abstractmethod
    def cleanup(self):
        """Cleanup model resources."""
        pass

class WhisperASRModel(BaseASRModel):
    """Whisper ASR model implementation with VLLM support."""

    def __init__(self, model_name: str, model_path: str, **kwargs):
        super().__init__(model_name, model_path, **kwargs)
        self.use_vllm = kwargs.get("use_vllm", True)
        self.vllm_engine = None

    def load_model(self, **kwargs):
        """Load Whisper model using VLLM or transformers."""
        try:
            if self.use_vllm:
                self._load_with_vllm(**kwargs)
            else:
                self._load_with_transformers(**kwargs)

            self.is_loaded = True
            logger.info(f"Whisper model '{self.model_name}' loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise

    def _load_with_vllm(self, **kwargs):
        """Load model using VLLM."""
        try:
            from vllm import LLM, SamplingParams

            # VLLM specific parameters
            vllm_config = {
                "model": self.model_path,
                "trust_remote_code": True,
                "max_model_len": kwargs.get("max_model_len", self.config.get("max_tokens", 4096)),
                "tensor_parallel_size": kwargs.get("tensor_parallel_size", 1),
                "gpu_memory_utilization": kwargs.get("gpu_memory_utilization", 0.85),
                "enforce_eager": kwargs.get("enforce_eager", False),
                "swap_space": kwargs.get("swap_space", 0),
                "block_size": kwargs.get("block_size", 256),
                "disable_mm_preprocessor_cache": True
            }

            self.vllm_engine = LLM(**vllm_config)

            # Load tokenizer separately for processing
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

            logger.info("Whisper model loaded with VLLM")

        except Exception as e:
            logger.error(f"Failed to load with VLLM, falling back to transformers: {e}")
            self._load_with_transformers(**kwargs)

    def _load_with_transformers(self, **kwargs):
        """Load model using transformers."""
        try:
            from transformers import WhisperProcessor, WhisperForConditionalGeneration

            self.processor = WhisperProcessor.from_pretrained(self.model_path)
            self.model = WhisperForConditionalGeneration.from_pretrained(self.model_path)

            # Move to GPU if available
            if torch.cuda.is_available():
                self.model = self.model.to(self.device)
                if kwargs.get("use_float16", True):
                    self.model = self.model.half()

            self.model.eval()

            logger.info("Whisper model loaded with transformers")

        except Exception as e:
            logger.error(f"Failed to load with transformers: {e}")
            raise

    def transcribe(self, audio: np.ndarray, sample_rate: int, **kwargs) -> Dict[str, Any]:
        """
        Transcribe audio using Whisper.

        Args:
            audio: Audio array
            sample_rate: Sample rate
            **kwargs: Additional parameters (language, task, etc.)

        Returns:
            Dictionary with transcription results
        """
        try:
            language = kwargs.get("language", "zh")
            task = kwargs.get("task", "transcribe")
            return_timestamps = kwargs.get("return_timestamps", True)
            temperature = kwargs.get("temperature", 0.0)

            if self.use_vllm and self.vllm_engine:
                return self._transcribe_with_vllm(audio, sample_rate, language, task, return_timestamps, temperature)
            else:
                return self._transcribe_with_transformers(audio, sample_rate, language, task, return_timestamps, temperature)

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return {"error": str(e), "text": "", "segments": []}

    def _transcribe_with_vllm(self, audio: np.ndarray, sample_rate: int, language: str, task: str,
                            return_timestamps: bool, temperature: float) -> Dict[str, Any]:
        """Transcribe using VLLM engine."""
        try:
            from vllm import SamplingParams

            # Prepare audio features
            if self.processor:
                input_features = self.processor(
                    audio,
                    sampling_rate=sample_rate,
                    return_tensors="pt"
                ).input_features
            else:
                # Use torchaudio for feature extraction if no processor
                import torchaudio
                import torchaudio.transforms as T

                if hasattr(torch.nn.functional, 'pad'):
                    # Pad audio to 30 seconds
                    max_length = 30 * sample_rate
                    if len(audio) < max_length:
                        audio = torch.nn.functional.pad(
                            torch.from_numpy(audio), (0, max_length - len(audio))
                        ).numpy()
                    else:
                        audio = audio[:max_length]

                # Use whisper feature extractor if available
                try:
                    from transformers import WhisperFeatureExtractor
                    feature_extractor = WhisperFeatureExtractor.from_pretrained(self.model_path)
                    input_features = feature_extractor(
                        audio, sampling_rate=sample_rate, return_tensors="pt"
                    ).input_features
                except:
                    # Fallback to simple mel spectrogram
                    transform = T.MelSpectrogram(
                        sample_rate=sample_rate,
                        n_fft=400,
                        hop_length=160,
                        n_mels=80
                    )
                    input_features = transform(torch.from_numpy(audio)).unsqueeze(0)

            # Move to device
            if torch.cuda.is_available():
                input_features = input_features.cuda()

            # Prepare prompt for VLLM
            if language == "zh":
                prompt = "<|startoftranscript|><|zh|><|transcribe|><|notimestamps|>"
            elif language == "en":
                prompt = "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
            else:
                prompt = f"<|startoftranscript|><|{language}|><|transcribe|><|notimestamps|>"

            # Create VLLM input
            vllm_input = {
                "prompt": prompt,
                "multi_modal_data": {"audio": input_features}
            }

            # Sampling parameters
            sampling_params = SamplingParams(
                temperature=temperature,
                max_tokens=448,
                stop_token_ids=[50257]  # Whisper end token
            )

            # Generate
            outputs = self.vllm_engine.generate([vllm_input], sampling_params)
            result_text = outputs[0].outputs[0].text.strip()

            # Clean up the output
            result_text = result_text.replace("<|endoftext|>", "").strip()

            return {
                "text": result_text,
                "language": language,
                "segments": [{"start": 0, "end": len(audio) / sample_rate, "text": result_text}],
                "model": self.model_name,
                "processing_method": "vllm"
            }

        except Exception as e:
            logger.error(f"VLLM transcription failed: {e}")
            # Fallback to transformers
            if self.processor and self.model:
                return self._transcribe_with_transformers(audio, sample_rate, language, task, return_timestamps, temperature)
            else:
                return {"error": str(e), "text": "", "segments": []}

    def _transcribe_with_transformers(self, audio: np.ndarray, sample_rate: int, language: str, task: str,
                                    return_timestamps: bool, temperature: float) -> Dict[str, Any]:
        """Transcribe using transformers."""
        try:
            # Process audio
            input_features = self.processor(
                audio,
                sampling_rate=sample_rate,
                return_tensors="pt"
            ).input_features

            # Move to device
            if torch.cuda.is_available():
                input_features = input_features.to(self.device)

            # Generate forced decoder ids
            forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                language=language, task=task
            )

            # Generate transcription
            with torch.no_grad():
                predicted_ids = self.model.generate(
                    input_features,
                    forced_decoder_ids=forced_decoder_ids,
                    return_timestamps=return_timestamps,
                    temperature=temperature if temperature > 0 else None,
                    do_sample=temperature > 0
                )

            # Decode
            transcription = self.processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0]

            # Process segments if timestamps are returned
            segments = []
            if return_timestamps and isinstance(predicted_ids, tuple) and len(predicted_ids) > 1:
                # Extract timestamp information
                timestamp_tokens = self.processor.tokenizer.timestamp_begin
                # This is simplified - full timestamp processing would be more complex
                segments.append({
                    "start": 0,
                    "end": len(audio) / sample_rate,
                    "text": transcription
                })
            else:
                segments.append({
                    "start": 0,
                    "end": len(audio) / sample_rate,
                    "text": transcription
                })

            return {
                "text": transcription,
                "language": language,
                "segments": segments,
                "model": self.model_name,
                "processing_method": "transformers"
            }

        except Exception as e:
            logger.error(f"Transformers transcription failed: {e}")
            return {"error": str(e), "text": "", "segments": []}

    def cleanup(self):
        """Cleanup model resources."""
        if self.model:
            del self.model
        if self.vllm_engine:
            del self.vllm_engine
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Whisper model resources cleaned up")

class SenseVoiceASRModel(BaseASRModel):
    """SenseVoice ASR model implementation."""

    def __init__(self, model_name: str, model_path: str, **kwargs):
        super().__init__(model_name, model_path, **kwargs)

    def load_model(self, **kwargs):
        """Load SenseVoice model."""
        try:
            # This is a simplified implementation
            # In practice, you would need to load the actual SenseVoice model
            # from ModelScope or other sources

            # For now, we'll use a placeholder implementation
            # that indicates the model would be loaded here

            # Load tokenizer if available
            try:
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            except:
                logger.warning("Could not load tokenizer for SenseVoice")

            self.is_loaded = True
            logger.info(f"SenseVoice model '{self.model_name}' loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load SenseVoice model: {e}")
            # For demonstration, we'll create a mock implementation
            self._create_mock_model()

    def _create_mock_model(self):
        """Create a mock model for demonstration purposes."""
        logger.warning("Creating mock SenseVoice model for demonstration")
        self.model = "mock_sensevoice_model"
        self.is_loaded = True

    def transcribe(self, audio: np.ndarray, sample_rate: int, **kwargs) -> Dict[str, Any]:
        """
        Transcribe audio using SenseVoice.

        Args:
            audio: Audio array
            sample_rate: Sample rate
            **kwargs: Additional parameters

        Returns:
            Dictionary with transcription results
        """
        try:
            language = kwargs.get("language", "zh")

            if not self.is_loaded:
                return {"error": "Model not loaded", "text": "", "segments": []}

            # Mock transcription for demonstration
            # In practice, this would call the actual SenseVoice model
            mock_text = "这是SenseVoice模型的模拟转录结果。"

            duration = len(audio) / sample_rate

            return {
                "text": mock_text,
                "language": language,
                "segments": [{
                    "start": 0,
                    "end": duration,
                    "text": mock_text
                }],
                "model": self.model_name,
                "processing_method": "sensevoice"
            }

        except Exception as e:
            logger.error(f"SenseVoice transcription failed: {e}")
            return {"error": str(e), "text": "", "segments": []}

    def cleanup(self):
        """Cleanup model resources."""
        if self.model:
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("SenseVoice model resources cleaned up")

class ASRModelFactory:
    """Factory class for creating ASR models."""

    @staticmethod
    def create_model(model_name: str, **kwargs) -> BaseASRModel:
        """
        Create an ASR model instance.

        Args:
            model_name: Name of the model to create
            **kwargs: Model-specific parameters

        Returns:
            ASR model instance
        """
        config = get_model_config(model_name)
        model_path = config["model_path"]

        if "whisper" in model_name.lower():
            return WhisperASRModel(model_name, model_path, **kwargs)
        elif "sensevoice" in model_name.lower():
            return SenseVoiceASRModel(model_name, model_path, **kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_name}")

# Model registry for managing loaded models
class ModelRegistry:
    """Registry for managing ASR models."""

    def __init__(self):
        self.models: Dict[str, BaseASRModel] = {}
        self.current_model: Optional[str] = None

    def load_model(self, model_name: str, **kwargs) -> BaseASRModel:
        """
        Load and register a model.

        Args:
            model_name: Name of the model
            **kwargs: Model loading parameters

        Returns:
            Loaded model instance
        """
        if model_name in self.models:
            logger.info(f"Model '{model_name}' already loaded")
            return self.models[model_name]

        model = ASRModelFactory.create_model(model_name, **kwargs)
        model.load_model(**kwargs)

        self.models[model_name] = model
        self.current_model = model_name

        logger.info(f"Model '{model_name}' loaded and registered")
        return model

    def get_model(self, model_name: Optional[str] = None) -> Optional[BaseASRModel]:
        """
        Get a loaded model.

        Args:
            model_name: Name of the model (uses current if None)

        Returns:
            Model instance or None
        """
        if model_name is None:
            model_name = self.current_model

        return self.models.get(model_name)

    def switch_model(self, model_name: str, **kwargs) -> BaseASRModel:
        """
        Switch to a different model.

        Args:
            model_name: Name of the target model
            **kwargs: Model loading parameters

        Returns:
            New model instance
        """
        if model_name not in self.models:
            self.load_model(model_name, **kwargs)

        self.current_model = model_name
        logger.info(f"Switched to model: {model_name}")
        return self.models[model_name]

    def cleanup_model(self, model_name: Optional[str] = None):
        """
        Cleanup model resources.

        Args:
            model_name: Name of the model to cleanup (uses current if None)
        """
        if model_name is None:
            model_name = self.current_model

        if model_name in self.models:
            self.models[model_name].cleanup()
            del self.models[model_name]

            if self.current_model == model_name:
                self.current_model = None

            logger.info(f"Model '{model_name}' cleaned up and removed")

    def cleanup_all(self):
        """Cleanup all loaded models."""
        for model_name in list(self.models.keys()):
            self.cleanup_model(model_name)

        logger.info("All models cleaned up")

# Global model registry instance
model_registry = ModelRegistry()