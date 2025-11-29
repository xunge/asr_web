import os
import logging
import io
import tempfile
from typing import Tuple, Optional, Union, List
import numpy as np
import torch
import librosa
import soundfile as sf
from pydub import AudioSegment
from scipy import signal
try:
    import ffmpeg
except ImportError:
    ffmpeg = None

logger = logging.getLogger(__name__)

class AudioProcessor:
    """Audio processing utilities for ASR models."""

    def __init__(self, target_sample_rate: int = 16000, max_audio_length: int = 1800):
        """
        Initialize audio processor.

        Args:
            target_sample_rate: Target sample rate for ASR models
            max_audio_length: Maximum audio length in seconds
        """
        self.target_sample_rate = target_sample_rate
        self.max_audio_length = max_audio_length

    def load_audio(self, audio_input: Union[str, bytes, np.ndarray]) -> Tuple[np.ndarray, int]:
        """
        Load audio from various input formats.

        Args:
            audio_input: Path to audio file, audio bytes, or numpy array

        Returns:
            Tuple of (audio_array, sample_rate)
        """
        try:
            if isinstance(audio_input, str):
                # Load from file path
                if not os.path.exists(audio_input):
                    raise FileNotFoundError(f"Audio file not found: {audio_input}")

                # Use librosa for better resampling support
                audio, sr = librosa.load(audio_input, sr=self.target_sample_rate, mono=True)

            elif isinstance(audio_input, bytes):
                # Load from bytes
                try:
                    # Try with soundfile first
                    audio, sr = sf.read(io.BytesIO(audio_input))
                    if len(audio.shape) > 1:
                        audio = np.mean(audio, axis=1)  # Convert to mono

                    # Resample if needed
                    if sr != self.target_sample_rate:
                        audio = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sample_rate)

                except Exception as e:
                    logger.warning(f"Failed to load audio bytes with soundfile, trying ffmpeg: {e}")
                    # Fallback to pydub
                    audio_segment = AudioSegment.from_file(io.BytesIO(audio_input))
                    audio_segment = audio_segment.set_frame_rate(self.target_sample_rate)
                    audio_segment = audio_segment.set_channels(1)  # Mono
                    audio = np.array(audio_segment.get_array_of_samples(), dtype=np.float32) / 32768.0
                    sr = self.target_sample_rate

            elif isinstance(audio_input, np.ndarray):
                # Direct numpy array input
                audio = audio_input.copy()
                sr = self.target_sample_rate

                # Convert to mono if needed
                if len(audio.shape) > 1:
                    audio = np.mean(audio, axis=1)

            else:
                raise ValueError(f"Unsupported audio input type: {type(audio_input)}")

            # Validate audio
            if len(audio) == 0:
                raise ValueError("Empty audio data")

            # Check length
            duration = len(audio) / sr
            if duration > self.max_audio_length:
                logger.warning(f"Audio duration {duration:.2f}s exceeds max length {self.max_audio_length}s")
                # Trim to max length
                max_samples = int(self.max_audio_length * sr)
                audio = audio[:max_samples]

            return audio.astype(np.float32), sr

        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            raise

    def preprocess_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Preprocess audio for ASR model.

        Args:
            audio: Audio array
            sr: Sample rate

        Returns:
            Preprocessed audio array
        """
        try:
            # Normalize audio
            if len(audio) > 0:
                # RMS normalization
                rms = np.sqrt(np.mean(audio ** 2))
                if rms > 0:
                    audio = audio / rms * 0.1  # Target RMS

                # Clip to prevent extreme values
                audio = np.clip(audio, -1.0, 1.0)

            # Apply high-pass filter to remove low-frequency noise
            if len(audio) > 1000:
                nyquist = sr // 2
                low_cutoff = 80  # Hz
                b, a = signal.butter(4, low_cutoff / nyquist, btype='high')
                audio = signal.filtfilt(b, a, audio)

            return audio

        except Exception as e:
            logger.error(f"Failed to preprocess audio: {e}")
            return audio  # Return original if preprocessing fails

    def chunk_audio(self, audio: np.ndarray, sr: int, chunk_duration: float = 30.0,
                   overlap: float = 0.5) -> List[Tuple[np.ndarray, float]]:
        """
        Chunk long audio into overlapping segments.

        Args:
            audio: Audio array
            sr: Sample rate
            chunk_duration: Duration of each chunk in seconds
            overlap: Overlap between chunks in seconds

        Returns:
            List of (audio_chunk, start_time) tuples
        """
        try:
            chunk_samples = int(chunk_duration * sr)
            overlap_samples = int(overlap * sr)
            step_samples = chunk_samples - overlap_samples

            chunks = []
            start_time = 0.0

            while start_time * sr < len(audio):
                start_sample = int(start_time * sr)
                end_sample = min(start_sample + chunk_samples, len(audio))

                if end_sample > start_sample:
                    chunk = audio[start_sample:end_sample]
                    chunks.append((chunk, start_time))

                start_time += step_samples

                if end_sample >= len(audio):
                    break

            return chunks

        except Exception as e:
            logger.error(f"Failed to chunk audio: {e}")
            return [(audio, 0.0)]  # Return single chunk if chunking fails

    def save_audio(self, audio: np.ndarray, sr: int, output_path: str, format: str = "wav"):
        """
        Save audio to file.

        Args:
            audio: Audio array
            sr: Sample rate
            output_path: Output file path
            format: Audio format
        """
        try:
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Save using soundfile
            sf.write(output_path, audio, sr, format=format)
            logger.info(f"Audio saved to: {output_path}")

        except Exception as e:
            logger.error(f"Failed to save audio: {e}")
            raise

    def convert_audio_format(self, input_path: str, output_path: str,
                           target_format: str = "wav", target_sr: int = 16000):
        """
        Convert audio to target format using librosa/soundfile.

        Args:
            input_path: Input audio file path
            output_path: Output audio file path
            target_format: Target audio format
            target_sr: Target sample rate
        """
        try:
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            if ffmpeg is not None:
                # Use ffmpeg if available
                try:
                    (
                        ffmpeg
                        .input(input_path)
                        .output(output_path, ac=1, ar=target_sr, format=target_format)
                        .overwrite_output()
                        .run(capture_stdout=True, capture_stderr=True)
                    )
                    logger.info(f"Audio converted (ffmpeg): {input_path} -> {output_path}")
                    return
                except Exception as e:
                    logger.warning(f"FFmpeg conversion failed, falling back to librosa: {e}")

            # Fallback to librosa
            audio, sr = librosa.load(input_path, sr=target_sr, mono=True)
            sf.write(output_path, audio, target_sr, format=target_format)
            logger.info(f"Audio converted (librosa): {input_path} -> {output_path}")

        except Exception as e:
            logger.error(f"Audio conversion failed: {e}")
            raise

    def detect_silence(self, audio: np.ndarray, sr: int,
                      silence_threshold: float = 0.01,
                      min_silence_duration: float = 0.5) -> List[Tuple[float, float]]:
        """
        Detect silence periods in audio.

        Args:
            audio: Audio array
            sr: Sample rate
            silence_threshold: RMS threshold for silence detection
            min_silence_duration: Minimum silence duration in seconds

        Returns:
            List of (start_time, end_time) tuples for silence periods
        """
        try:
            # Calculate RMS energy
            frame_length = int(0.025 * sr)  # 25ms frames
            hop_length = int(0.01 * sr)     # 10ms hop

            rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]

            # Detect silence
            silence_frames = rms < silence_threshold
            silence_frames = silence_frames.astype(int)

            # Find continuous silence regions
            silence_periods = []
            in_silence = False
            start_frame = 0

            for i, is_silent in enumerate(silence_frames):
                if is_silent and not in_silence:
                    start_frame = i
                    in_silence = True
                elif not is_silent and in_silence:
                    end_frame = i
                    duration = (end_frame - start_frame) * hop_length / sr

                    if duration >= min_silence_duration:
                        start_time = start_frame * hop_length / sr
                        end_time = end_frame * hop_length / sr
                        silence_periods.append((start_time, end_time))

                    in_silence = False

            return silence_periods

        except Exception as e:
            logger.error(f"Failed to detect silence: {e}")
            return []

class AudioValidator:
    """Audio file validation utilities."""

    @staticmethod
    def is_valid_audio_file(file_path: str) -> bool:
        """Check if file is a valid audio file."""
        try:
            # Check file extension
            valid_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.aac', '.webm']
            if not any(file_path.lower().endswith(ext) for ext in valid_extensions):
                return False

            # Try to read file header
            with open(file_path, 'rb') as f:
                header = f.read(1024)
                if len(header) < 4:
                    return False

            # Check for common audio file signatures
            audio_signatures = [
                b'RIFF',  # WAV
                b'ID3',   # MP3
                b'fLaC',  # FLAC
                b'OggS',  # OGG
                b'ftyp',  # M4A/MP4
            ]

            return any(sig in header[:1024] for sig in audio_signatures)

        except Exception:
            return False

    @staticmethod
    def get_audio_info(file_path: str) -> dict:
        """Get basic audio file information."""
        try:
            info = sf.info(file_path)
            return {
                'duration': info.duration,
                'sample_rate': info.samplerate,
                'channels': info.channels,
                'frames': info.frames,
                'format': info.format
            }
        except Exception as e:
            logger.error(f"Failed to get audio info: {e}")
            return {}