"""
Audio Generation and Processing Module
Supports text-to-speech, speech-to-text, and audio manipulation
"""

import io
import os
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
from pydub import AudioSegment
from pydub.playback import play
import openai
import requests
from config.config import settings

class AudioGenerator:
    """
    Audio generation and processing interface
    """
    
    def __init__(self, provider: str = "openai"):
        """
        Initialize audio generator
        
        Args:
            provider: AI provider for audio generation
        """
        self.provider = provider.lower()
        self.client = self._initialize_client()
        
        # Supported audio formats
        self.supported_formats = [".wav", ".mp3", ".flac", ".m4a", ".ogg"]
        
        # TTS voices
        self.tts_voices = {
            "openai": ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
        }
    
    def _initialize_client(self):
        """Initialize the appropriate client based on provider"""
        if self.provider == "openai":
            if not settings.OPENAI_API_KEY:
                raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
            return openai.OpenAI(api_key=settings.OPENAI_API_KEY)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def text_to_speech(
        self,
        text: str,
        voice: str = "alloy",
        model: str = "tts-1",
        output_format: str = "mp3",
        speed: float = 1.0,
        output_file: str = None
    ) -> Union[bytes, Path]:
        """
        Convert text to speech
        
        Args:
            text: Text to convert to speech
            voice: Voice to use
            model: TTS model (tts-1, tts-1-hd)
            output_format: Output audio format
            speed: Speech speed (0.25 to 4.0)
            output_file: Output file path (returns bytes if None)
            
        Returns:
            Audio bytes or path to saved file
        """
        if self.provider == "openai":
            return self._text_to_speech_openai(text, voice, model, output_format, speed, output_file)
        else:
            raise NotImplementedError(f"TTS not implemented for {self.provider}")
    
    def _text_to_speech_openai(
        self,
        text: str,
        voice: str,
        model: str,
        output_format: str,
        speed: float,
        output_file: str
    ) -> Union[bytes, Path]:
        """Generate speech using OpenAI TTS"""
        try:
            response = self.client.audio.speech.create(
                model=model,
                voice=voice,
                input=text,
                response_format=output_format,
                speed=speed
            )
            
            # Get audio bytes
            audio_bytes = response.content
            
            if output_file:
                # Save to file
                output_path = Path(output_file)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(output_path, 'wb') as f:
                    f.write(audio_bytes)
                
                return output_path
            else:
                return audio_bytes
                
        except Exception as e:
            raise Exception(f"OpenAI TTS failed: {str(e)}")
    
    def speech_to_text(
        self,
        audio_file: Union[str, Path, bytes],
        model: str = "whisper-1",
        language: str = None,
        prompt: str = None,
        response_format: str = "text",
        temperature: float = 0.0
    ) -> Union[str, Dict[str, Any]]:
        """
        Convert speech to text using Whisper
        
        Args:
            audio_file: Audio file path or bytes
            model: Whisper model to use
            language: Language code (auto-detect if None)
            prompt: Optional text prompt to guide transcription
            response_format: Response format (text, json, srt, verbose_json, vtt)
            temperature: Sampling temperature
            
        Returns:
            Transcribed text or detailed response
        """
        if self.provider == "openai":
            return self._speech_to_text_openai(
                audio_file, model, language, prompt, response_format, temperature
            )
        else:
            raise NotImplementedError(f"STT not implemented for {self.provider}")
    
    def _speech_to_text_openai(
        self,
        audio_file: Union[str, Path, bytes],
        model: str,
        language: str,
        prompt: str,
        response_format: str,
        temperature: float
    ) -> Union[str, Dict[str, Any]]:
        """Transcribe audio using OpenAI Whisper"""
        try:
            # Prepare audio file
            if isinstance(audio_file, (str, Path)):
                with open(audio_file, 'rb') as f:
                    audio_data = f.read()
                filename = Path(audio_file).name
            else:
                audio_data = audio_file
                filename = "audio.wav"
            
            # Create file-like object for API
            audio_file_obj = io.BytesIO(audio_data)
            audio_file_obj.name = filename
            
            # Prepare parameters
            params = {
                "model": model,
                "file": audio_file_obj,
                "response_format": response_format,
                "temperature": temperature
            }
            
            if language:
                params["language"] = language
            if prompt:
                params["prompt"] = prompt
            
            # Make API call
            response = self.client.audio.transcriptions.create(**params)
            
            if response_format == "text":
                return response
            else:
                return response.to_dict()
                
        except Exception as e:
            raise Exception(f"OpenAI STT failed: {str(e)}")
    
    def translate_audio(
        self,
        audio_file: Union[str, Path, bytes],
        model: str = "whisper-1",
        prompt: str = None,
        response_format: str = "text",
        temperature: float = 0.0
    ) -> Union[str, Dict[str, Any]]:
        """
        Translate audio to English
        
        Args:
            audio_file: Audio file path or bytes
            model: Whisper model to use
            prompt: Optional text prompt
            response_format: Response format
            temperature: Sampling temperature
            
        Returns:
            Translated text or detailed response
        """
        if self.provider == "openai":
            return self._translate_audio_openai(
                audio_file, model, prompt, response_format, temperature
            )
        else:
            raise NotImplementedError(f"Audio translation not implemented for {self.provider}")
    
    def _translate_audio_openai(
        self,
        audio_file: Union[str, Path, bytes],
        model: str,
        prompt: str,
        response_format: str,
        temperature: float
    ) -> Union[str, Dict[str, Any]]:
        """Translate audio using OpenAI Whisper"""
        try:
            # Prepare audio file
            if isinstance(audio_file, (str, Path)):
                with open(audio_file, 'rb') as f:
                    audio_data = f.read()
                filename = Path(audio_file).name
            else:
                audio_data = audio_file
                filename = "audio.wav"
            
            # Create file-like object for API
            audio_file_obj = io.BytesIO(audio_data)
            audio_file_obj.name = filename
            
            # Prepare parameters
            params = {
                "model": model,
                "file": audio_file_obj,
                "response_format": response_format,
                "temperature": temperature
            }
            
            if prompt:
                params["prompt"] = prompt
            
            # Make API call
            response = self.client.audio.translations.create(**params)
            
            if response_format == "text":
                return response
            else:
                return response.to_dict()
                
        except Exception as e:
            raise Exception(f"OpenAI audio translation failed: {str(e)}")
    
    def load_audio(self, file_path: Union[str, Path]) -> tuple:
        """
        Load audio file
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            audio_data, sample_rate = librosa.load(file_path, sr=None)
            return audio_data, sample_rate
        except Exception as e:
            raise Exception(f"Failed to load audio file: {str(e)}")
    
    def save_audio(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        output_path: Union[str, Path],
        format: str = None
    ) -> Path:
        """
        Save audio data to file
        
        Args:
            audio_data: Audio data array
            sample_rate: Sample rate
            output_path: Output file path
            format: Audio format (inferred from extension if None)
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            sf.write(output_path, audio_data, sample_rate, format=format)
            return output_path
        except Exception as e:
            raise Exception(f"Failed to save audio file: {str(e)}")
    
    def convert_format(
        self,
        input_file: Union[str, Path],
        output_file: Union[str, Path],
        output_format: str = "wav",
        bitrate: str = "192k"
    ) -> Path:
        """
        Convert audio to different format
        
        Args:
            input_file: Input audio file
            output_file: Output file path
            output_format: Target format
            bitrate: Audio bitrate
            
        Returns:
            Path to converted file
        """
        try:
            audio = AudioSegment.from_file(input_file)
            
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            audio.export(output_path, format=output_format, bitrate=bitrate)
            return output_path
            
        except Exception as e:
            raise Exception(f"Audio conversion failed: {str(e)}")
    
    def trim_audio(
        self,
        audio_file: Union[str, Path],
        start_time: float,
        end_time: float,
        output_file: Union[str, Path] = None
    ) -> Union[AudioSegment, Path]:
        """
        Trim audio to specified time range
        
        Args:
            audio_file: Input audio file
            start_time: Start time in seconds
            end_time: End time in seconds
            output_file: Output file path (returns AudioSegment if None)
            
        Returns:
            Trimmed audio or path to saved file
        """
        try:
            audio = AudioSegment.from_file(audio_file)
            
            # Convert seconds to milliseconds
            start_ms = int(start_time * 1000)
            end_ms = int(end_time * 1000)
            
            trimmed_audio = audio[start_ms:end_ms]
            
            if output_file:
                output_path = Path(output_file)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                trimmed_audio.export(output_path)
                return output_path
            else:
                return trimmed_audio
                
        except Exception as e:
            raise Exception(f"Audio trimming failed: {str(e)}")
    
    def concatenate_audio(
        self,
        audio_files: List[Union[str, Path]],
        output_file: Union[str, Path] = None
    ) -> Union[AudioSegment, Path]:
        """
        Concatenate multiple audio files
        
        Args:
            audio_files: List of audio file paths
            output_file: Output file path (returns AudioSegment if None)
            
        Returns:
            Concatenated audio or path to saved file
        """
        try:
            combined_audio = AudioSegment.empty()
            
            for audio_file in audio_files:
                audio = AudioSegment.from_file(audio_file)
                combined_audio += audio
            
            if output_file:
                output_path = Path(output_file)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                combined_audio.export(output_path)
                return output_path
            else:
                return combined_audio
                
        except Exception as e:
            raise Exception(f"Audio concatenation failed: {str(e)}")
    
    def adjust_volume(
        self,
        audio_file: Union[str, Path],
        volume_change_db: float,
        output_file: Union[str, Path] = None
    ) -> Union[AudioSegment, Path]:
        """
        Adjust audio volume
        
        Args:
            audio_file: Input audio file
            volume_change_db: Volume change in decibels (positive = louder, negative = quieter)
            output_file: Output file path (returns AudioSegment if None)
            
        Returns:
            Modified audio or path to saved file
        """
        try:
            audio = AudioSegment.from_file(audio_file)
            adjusted_audio = audio + volume_change_db
            
            if output_file:
                output_path = Path(output_file)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                adjusted_audio.export(output_path)
                return output_path
            else:
                return adjusted_audio
                
        except Exception as e:
            raise Exception(f"Volume adjustment failed: {str(e)}")
    
    def get_audio_info(self, audio_file: Union[str, Path]) -> Dict[str, Any]:
        """
        Get information about audio file
        
        Args:
            audio_file: Audio file path
            
        Returns:
            Audio information dictionary
        """
        try:
            audio = AudioSegment.from_file(audio_file)
            
            return {
                "duration_seconds": len(audio) / 1000.0,
                "duration_ms": len(audio),
                "sample_rate": audio.frame_rate,
                "channels": audio.channels,
                "sample_width": audio.sample_width,
                "frame_count": audio.frame_count(),
                "file_size": Path(audio_file).stat().st_size,
                "format": Path(audio_file).suffix.lower()
            }
            
        except Exception as e:
            raise Exception(f"Failed to get audio info: {str(e)}")
    
    def extract_features(self, audio_file: Union[str, Path]) -> Dict[str, Any]:
        """
        Extract audio features for analysis
        
        Args:
            audio_file: Audio file path
            
        Returns:
            Dictionary of extracted features
        """
        try:
            y, sr = librosa.load(audio_file)
            
            # Extract various features
            features = {
                "mfcc": librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).mean(axis=1).tolist(),
                "spectral_centroid": librosa.feature.spectral_centroid(y=y, sr=sr).mean(),
                "spectral_bandwidth": librosa.feature.spectral_bandwidth(y=y, sr=sr).mean(),
                "spectral_rolloff": librosa.feature.spectral_rolloff(y=y, sr=sr).mean(),
                "zero_crossing_rate": librosa.feature.zero_crossing_rate(y).mean(),
                "tempo": float(librosa.beat.tempo(y=y, sr=sr)[0]),
                "rms_energy": librosa.feature.rms(y=y).mean(),
                "duration": len(y) / sr
            }
            
            return features
            
        except Exception as e:
            raise Exception(f"Feature extraction failed: {str(e)}")
    
    def get_available_voices(self) -> List[str]:
        """Get available TTS voices for current provider"""
        return self.tts_voices.get(self.provider, [])


class AudioEffects:
    """
    Audio effects and processing utilities
    """
    
    @staticmethod
    def apply_fade(audio: AudioSegment, fade_in_ms: int = 0, fade_out_ms: int = 0) -> AudioSegment:
        """Apply fade in/out effects"""
        result = audio
        if fade_in_ms > 0:
            result = result.fade_in(fade_in_ms)
        if fade_out_ms > 0:
            result = result.fade_out(fade_out_ms)
        return result
    
    @staticmethod
    def normalize_audio(audio: AudioSegment, headroom: float = 0.1) -> AudioSegment:
        """Normalize audio to prevent clipping"""
        # Calculate the change needed to make the loudest part close to 0 dB
        change_in_dBFS = -audio.max_dBFS
        # Apply headroom
        change_in_dBFS -= headroom
        return audio.apply_gain(change_in_dBFS)
    
    @staticmethod
    def apply_reverb(audio: AudioSegment, reverb_amount: float = 0.3) -> AudioSegment:
        """Apply simple reverb effect (basic implementation)"""
        # This is a simplified reverb - for better reverb, use specialized audio libraries
        delayed = audio - 20  # Reduce volume of delayed signal
        return audio.overlay(delayed, position=int(50 * reverb_amount))
    
    @staticmethod
    def change_speed(audio: AudioSegment, speed: float = 1.0) -> AudioSegment:
        """Change audio playback speed"""
        # Changing frame rate effectively changes speed
        new_sample_rate = int(audio.frame_rate * speed)
        return audio._spawn(audio.raw_data, overrides={"frame_rate": new_sample_rate})
    
    @staticmethod
    def pitch_shift(audio_data: np.ndarray, sample_rate: int, n_steps: float) -> np.ndarray:
        """Shift pitch by n semitones"""
        return librosa.effects.pitch_shift(audio_data, sr=sample_rate, n_steps=n_steps)