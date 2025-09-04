"""
API Module - FastAPI web application for serving GenAI models
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import asyncio
import json
import os
from typing import List, Dict, Any, Optional, Union
from datetime import datetime
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import logging

try:
    from src.text_generation import TextGenerator, COMMON_TEMPLATES
    from src.image_generation import ImageGenerator, ImagePromptEnhancer
    from src.chat import ChatInterface, ChatBot
    from src.audio import AudioGenerator
    from src.utils import model_manager, file_manager
    from config.config import settings
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure you're running from the project root directory")
    sys.exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="GenAI API",
    description="Comprehensive Generative AI API supporting text, image, audio, and chat",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response Models
class TextGenerationRequest(BaseModel):
    prompt: str = Field(..., description="Text prompt for generation")
    provider: str = Field("openai", description="AI provider")
    model: str = Field(None, description="Specific model to use")
    max_tokens: int = Field(500, description="Maximum tokens to generate")
    temperature: float = Field(0.7, description="Sampling temperature")
    top_p: float = Field(None, description="Top-p sampling parameter")

class TextGenerationResponse(BaseModel):
    text: str
    model_info: Dict[str, Any]
    metadata: Dict[str, Any]

class ImageGenerationRequest(BaseModel):
    prompt: str = Field(..., description="Image description prompt")
    provider: str = Field("openai", description="AI provider")
    model: str = Field(None, description="Specific model to use")
    negative_prompt: str = Field(None, description="Negative prompt")
    width: int = Field(1024, description="Image width")
    height: int = Field(1024, description="Image height")
    num_images: int = Field(1, description="Number of images to generate")
    guidance_scale: float = Field(7.5, description="Guidance scale")
    num_inference_steps: int = Field(None, description="Number of inference steps")
    seed: int = Field(None, description="Random seed for reproducibility")

class ImageGenerationResponse(BaseModel):
    image_urls: List[str]
    model_info: Dict[str, Any]
    metadata: Dict[str, Any]

class ChatRequest(BaseModel):
    message: str = Field(..., description="User message")
    session_id: str = Field(None, description="Chat session ID")
    provider: str = Field("openai", description="AI provider")
    model: str = Field(None, description="Specific model to use")
    system_prompt: str = Field(None, description="System prompt")
    temperature: float = Field(0.7, description="Sampling temperature")

class ChatResponse(BaseModel):
    response: str
    session_id: str
    model_info: Dict[str, Any]
    metadata: Dict[str, Any]

class AudioRequest(BaseModel):
    text: str = Field(..., description="Text for TTS")
    voice: str = Field("alloy", description="TTS voice")
    model: str = Field("tts-1", description="TTS model")
    speed: float = Field(1.0, description="Speech speed")

class ErrorResponse(BaseModel):
    error: str
    detail: str
    timestamp: str

# Global instances
text_generators = {}
image_generators = {}
chat_interfaces = {}
audio_generator = None

def get_text_generator(provider: str = "openai", model: str = None) -> TextGenerator:
    """Get or create text generator instance"""
    key = f"{provider}_{model or 'default'}"
    if key not in text_generators:
        try:
            text_generators[key] = TextGenerator(provider=provider, model=model)
        except Exception as e:
            logger.error(f"Failed to create text generator: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to initialize text generator: {str(e)}")
    return text_generators[key]

def get_image_generator(provider: str = "openai", model: str = None) -> ImageGenerator:
    """Get or create image generator instance"""
    key = f"{provider}_{model or 'default'}"
    if key not in image_generators:
        try:
            image_generators[key] = ImageGenerator(provider=provider, model=model)
        except Exception as e:
            logger.error(f"Failed to create image generator: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to initialize image generator: {str(e)}")
    return image_generators[key]

def get_chat_interface(session_id: str = None, provider: str = "openai", model: str = None) -> ChatInterface:
    """Get or create chat interface instance"""
    if session_id and session_id in chat_interfaces:
        return chat_interfaces[session_id]
    
    try:
        chat = ChatInterface(provider=provider, model=model)
        if session_id:
            if hasattr(chat, 'load_session') and chat.load_session(session_id):
                chat_interfaces[session_id] = chat
            else:
                # Create new session with provided ID
                new_session_id = chat.start_new_session()
                if hasattr(chat, 'current_session'):
                    chat.current_session.id = session_id
                chat_interfaces[session_id] = chat
        else:
            # Create new session
            session_id = chat.start_new_session()
            chat_interfaces[session_id] = chat
        
        return chat
    except Exception as e:
        logger.error(f"Failed to create chat interface: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to initialize chat interface: {str(e)}")

def get_audio_generator() -> AudioGenerator:
    """Get or create audio generator instance"""
    global audio_generator
    if audio_generator is None:
        try:
            audio_generator = AudioGenerator()
        except Exception as e:
            logger.error(f"Failed to create audio generator: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to initialize audio generator: {str(e)}")
    return audio_generator

# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            detail=str(exc),
            timestamp=datetime.now().isoformat()
        ).dict()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc),
            timestamp=datetime.now().isoformat()
        ).dict()
    )

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy", 
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "GenAI API is running!",
        "docs": "/docs",
        "health": "/health",
        "timestamp": datetime.now().isoformat()
    }

# Text Generation Endpoints
@app.post("/generate/text", response_model=TextGenerationResponse)
async def generate_text(request: TextGenerationRequest):
    """Generate text based on prompt"""
    try:
        generator = get_text_generator(request.provider, request.model)
        
        start_time = datetime.now()
        generated_text = generator.generate(
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p
        )
        end_time = datetime.now()
        
        # Log usage
        response_time = (end_time - start_time).total_seconds()
        model_manager.log_model_usage(
            model_id=f"{request.provider}_{generator.model}",
            response_time=response_time,
            tokens_used=len(generated_text.split()),  # Rough token estimate
            success=True
        )
        
        return TextGenerationResponse(
            text=generated_text,
            model_info={"provider": request.provider, "model": generator.model},
            metadata={
                "response_time": response_time,
                "timestamp": end_time.isoformat(),
                "prompt_length": len(request.prompt)
            }
        )
        
    except Exception as e:
        logger.error(f"Text generation failed: {str(e)}")
        model_manager.log_model_usage(
            model_id=f"{request.provider}_{request.model or 'default'}",
            response_time=0,
            tokens_used=0,
            success=False,
            error_message=str(e)
        )
        
        # Handle specific API errors
        if "quota" in str(e).lower() or "billing" in str(e).lower():
            raise HTTPException(
                status_code=402, 
                detail=f"API quota exceeded or billing issue: {str(e)}"
            )
        elif "unauthorized" in str(e).lower():
            raise HTTPException(
                status_code=401, 
                detail=f"Authentication failed: {str(e)}"
            )
        else:
            raise HTTPException(status_code=500, detail=str(e))

@app.get("/templates/text")
async def get_text_templates():
    """Get available text generation templates"""
    try:
        templates_info = {}
        for name, template in COMMON_TEMPLATES.items():
            templates_info[name] = {
                "template": template.template,
                "variables": template.variables,
                "description": getattr(template, 'description', f"Template for {name}")
            }
        return {"templates": templates_info}
    except Exception as e:
        logger.error(f"Failed to get templates: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Image Generation Endpoints
@app.post("/generate/image", response_model=ImageGenerationResponse)
async def generate_image(request: ImageGenerationRequest):
    """Generate images based on prompt"""
    try:
        generator = get_image_generator(request.provider, request.model)
        
        start_time = datetime.now()
        images = generator.generate(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            width=request.width,
            height=request.height,
            num_images=request.num_images,
            guidance_scale=request.guidance_scale,
            num_inference_steps=request.num_inference_steps,
            seed=request.seed
        )
        end_time = datetime.now()
        
        # Save images and get URLs
        output_dir = settings.OUTPUTS_DIR / "api_images"
        saved_paths = generator.save_images(
            images=images,
            output_dir=output_dir,
            prefix="api_gen"
        )
        
        # Convert to URLs (simplified - in production you'd serve these properly)
        image_urls = [f"/files/images/{path.name}" for path in saved_paths]
        
        # Log usage
        response_time = (end_time - start_time).total_seconds()
        model_manager.log_model_usage(
            model_id=f"{request.provider}_{generator.model}",
            response_time=response_time,
            tokens_used=0,  # Images don't use tokens
            success=True
        )
        
        return ImageGenerationResponse(
            image_urls=image_urls,
            model_info={"provider": request.provider, "model": generator.model},
            metadata={
                "response_time": response_time,
                "timestamp": end_time.isoformat(),
                "num_images": len(images),
                "prompt_length": len(request.prompt)
            }
        )
        
    except Exception as e:
        logger.error(f"Image generation failed: {str(e)}")
        model_manager.log_model_usage(
            model_id=f"{request.provider}_{request.model or 'default'}",
            response_time=0,
            tokens_used=0,
            success=False,
            error_message=str(e)
        )
        
        # Handle specific API errors
        if "quota" in str(e).lower() or "billing" in str(e).lower():
            raise HTTPException(
                status_code=402, 
                detail=f"API quota exceeded or billing issue: {str(e)}"
            )
        elif "unauthorized" in str(e).lower():
            raise HTTPException(
                status_code=401, 
                detail=f"Authentication failed: {str(e)}"
            )
        else:
            raise HTTPException(status_code=500, detail=str(e))

# Chat Endpoints
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send message to chat interface"""
    try:
        chat_interface = get_chat_interface(
            session_id=request.session_id,
            provider=request.provider,
            model=request.model
        )
        
        start_time = datetime.now()
        response = chat_interface.send_message(request.message)
        end_time = datetime.now()
        
        # Get session ID
        session_id = request.session_id or getattr(chat_interface, 'current_session', {}).get('id', 'unknown')
        
        # Log usage
        response_time = (end_time - start_time).total_seconds()
        model_manager.log_model_usage(
            model_id=f"{request.provider}_{request.model or 'default'}",
            response_time=response_time,
            tokens_used=len(response.split()),
            success=True
        )
        
        return ChatResponse(
            response=response,
            session_id=session_id,
            model_info={"provider": request.provider, "model": request.model},
            metadata={
                "response_time": response_time,
                "timestamp": end_time.isoformat(),
                "message_length": len(request.message)
            }
        )
        
    except Exception as e:
        logger.error(f"Chat failed: {str(e)}")
        
        # Handle specific API errors
        if "quota" in str(e).lower() or "billing" in str(e).lower():
            raise HTTPException(
                status_code=402, 
                detail=f"API quota exceeded or billing issue: {str(e)}"
            )
        elif "unauthorized" in str(e).lower():
            raise HTTPException(
                status_code=401, 
                detail=f"Authentication failed: {str(e)}"
            )
        else:
            raise HTTPException(status_code=500, detail=str(e))

# Audio Endpoints
@app.post("/audio/tts")
async def text_to_speech(request: AudioRequest):
    """Convert text to speech"""
    try:
        generator = get_audio_generator()
        
        audio_bytes = generator.text_to_speech(
            text=request.text,
            voice=request.voice,
            model=request.model,
            speed=request.speed,
            output_format="mp3"
        )
        
        return StreamingResponse(
            iter([audio_bytes]),
            media_type="audio/mpeg",
            headers={"Content-Disposition": "attachment; filename=generated_speech.mp3"}
        )
        
    except Exception as e:
        logger.error(f"TTS failed: {str(e)}")
        
        if "quota" in str(e).lower() or "billing" in str(e).lower():
            raise HTTPException(
                status_code=402, 
                detail=f"API quota exceeded or billing issue: {str(e)}"
            )
        else:
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/audio/stt")
async def speech_to_text(file: UploadFile = File(...)):
    """Convert speech to text"""
    try:
        generator = get_audio_generator()
        
        # Read uploaded file
        audio_bytes = await file.read()
        
        transcription = generator.speech_to_text(
            audio_file=audio_bytes,
            model="whisper-1"
        )
        
        return {"transcription": transcription}
        
    except Exception as e:
        logger.error(f"STT failed: {str(e)}")
        
        if "quota" in str(e).lower() or "billing" in str(e).lower():
            raise HTTPException(
                status_code=402, 
                detail=f"API quota exceeded or billing issue: {str(e)}"
            )
        else:
            raise HTTPException(status_code=500, detail=str(e))

# Model Management Endpoints
@app.get("/models")
async def get_models():
    """Get available models"""
    try:
        return {
            "registered_models": model_manager.model_registry,
            "text_models": model_manager.get_models_by_capability("text"),
            "image_models": model_manager.get_models_by_capability("image"),
            "audio_models": model_manager.get_models_by_capability("audio")
        }
    except Exception as e:
        logger.error(f"Failed to get models: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models/stats")
async def get_model_stats():
    """Get model performance statistics"""
    try:
        return model_manager.get_performance_stats()
    except Exception as e:
        logger.error(f"Failed to get model stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# File serving (for generated images)
if settings.OUTPUTS_DIR.exists():
    app.mount("/files", StaticFiles(directory=str(settings.OUTPUTS_DIR)), name="files")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)