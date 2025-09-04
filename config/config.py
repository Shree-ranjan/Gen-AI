"""
Configuration settings for GenAI Project
"""
import os
from pathlib import Path
from typing import Dict, Any
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """Application settings using Pydantic BaseSettings for environment variable handling"""
    
    # Project paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    MODELS_DIR: Path = PROJECT_ROOT / "models"
    OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
    
    # API Keys (loaded from environment variables)
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    GOOGLE_API_KEY: str = ""
    REPLICATE_API_TOKEN: str = ""
    HUGGINGFACE_TOKEN: str = ""
    
    # Model configurations
    DEFAULT_TEXT_MODEL: str = "gpt-3.5-turbo"
    DEFAULT_IMAGE_MODEL: str = "dall-e-3"
    DEFAULT_EMBEDDING_MODEL: str = "text-embedding-ada-002"
    
    # Generation parameters
    MAX_TOKENS: int = 2048
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    
    # Image generation settings
    IMAGE_WIDTH: int = 1024
    IMAGE_HEIGHT: int = 1024
    NUM_INFERENCE_STEPS: int = 50
    
    # Audio settings
    SAMPLE_RATE: int = 22050
    AUDIO_FORMAT: str = "wav"
    
    # API settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    DEBUG_MODE: bool = False
    
    # Database (if needed)
    DATABASE_URL: str = "sqlite:///./genai.db"
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Global settings instance
settings = Settings()

# Model configurations for different providers
MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "openai": {
        "text_models": ["gpt-4", "gpt-3.5-turbo", "gpt-4-turbo"],
        "image_models": ["dall-e-3", "dall-e-2"],
        "embedding_models": ["text-embedding-ada-002", "text-embedding-3-small"]
    },
    "anthropic": {
        "text_models": ["claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307"]
    },
    "huggingface": {
        "text_models": ["microsoft/DialoGPT-large", "facebook/blenderbot-400M-distill"],
        "image_models": ["runwayml/stable-diffusion-v1-5", "stabilityai/stable-diffusion-2-1"]
    }
}

# Supported file formats
SUPPORTED_IMAGE_FORMATS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
SUPPORTED_AUDIO_FORMATS = [".wav", ".mp3", ".flac", ".m4a"]
SUPPORTED_TEXT_FORMATS = [".txt", ".md", ".json", ".csv"]

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        settings.DATA_DIR,
        settings.MODELS_DIR,
        settings.OUTPUTS_DIR,
        settings.OUTPUTS_DIR / "images",
        settings.OUTPUTS_DIR / "audio",
        settings.OUTPUTS_DIR / "text"
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

def validate_api_keys():
    """Validate that required API keys are present"""
    required_keys = []
    missing_keys = []
    
    # Check for at least one text generation API key
    text_keys = [settings.OPENAI_API_KEY, settings.ANTHROPIC_API_KEY, settings.GOOGLE_API_KEY]
    if not any(text_keys):
        missing_keys.append("At least one text generation API key (OPENAI_API_KEY, ANTHROPIC_API_KEY, or GOOGLE_API_KEY)")
    
    if missing_keys:
        print("Warning: Missing API keys:")
        for key in missing_keys:
            print(f"  - {key}")
        print("Some features may not work without proper API keys.")
    
    return len(missing_keys) == 0

# Initialize directories on import
create_directories()