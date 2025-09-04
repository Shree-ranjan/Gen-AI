"""GenAI Project - A comprehensive generative AI toolkit"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .text_generation import TextGenerator, COMMON_TEMPLATES
from .image_generation import ImageGenerator, ImagePromptEnhancer
from .chat import ChatInterface, ChatBot
from .audio import AudioGenerator
from .utils import model_manager, file_manager

__all__ = [
    "TextGenerator",
    "COMMON_TEMPLATES",
    "ImageGenerator",
    "ImagePromptEnhancer", 
    "ChatInterface",
    "ChatBot",
    "AudioGenerator",
    "model_manager",
    "file_manager"
]