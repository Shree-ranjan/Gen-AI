"""
API Module - FastAPI web application for serving GenAI models
"""

import asyncio
import json
import os
from typing import List, Dict, Any, Optional, Union
from datetime import datetime
from pathlib import Path
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import logging

from ..text_generation import TextGenerator, COMMON_TEMPLATES
from ..image_generation import ImageGenerator, ImagePromptEnhancer
from ..chat import ChatInterface, ChatBot
from ..audio import AudioGenerator
from ..utils import model_manager, file_manager
from config.config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="GenAI API",
    description="Comprehensive Generative AI API supporting text, image, audio, and chat",
    version="1.0.0"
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
    max_tokens: int = Field(None, description="Maximum tokens to generate")
    temperature: float = Field(None, description="Sampling temperature")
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
    width: int = Field(None, description="Image width")
    height: int = Field(None, description="Image height")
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
    temperature: float = Field(None, description="Sampling temperature")

class ChatResponse(BaseModel):
    response: str
    session_id: str
    model_info: Dict[str, Any]
    metadata: Dict[str, Any]

class AudioRequest(BaseModel):
    text: str = Field(None, description="Text for TTS")
    voice: str = Field("alloy", description="TTS voice")
    model: str = Field("tts-1", description="TTS model")
    speed: float = Field(1.0, description="Speech speed")

# Global instances
text_generators = {}
image_generators = {}
chat_interfaces = {}
audio_generator = None

def get_text_generator(provider: str = "openai", model: str = None) -> TextGenerator:
    """Get or create text generator instance"""
    key = f"{provider}_{model or 'default'}"
    if key not in text_generators:
        text_generators[key] = TextGenerator(provider=provider, model=model)
    return text_generators[key]

def get_image_generator(provider: str = "openai", model: str = None) -> ImageGenerator:
    """Get or create image generator instance"""
    key = f"{provider}_{model or 'default'}"
    if key not in image_generators:
        image_generators[key] = ImageGenerator(provider=provider, model=model)
    return image_generators[key]

def get_chat_interface(session_id: str = None, provider: str = "openai", model: str = None) -> ChatInterface:
    """Get or create chat interface instance"""
    if session_id and session_id in chat_interfaces:
        return chat_interfaces[session_id]
    
    chat = ChatInterface(provider=provider, model=model)
    if session_id:
        if chat.load_session(session_id):
            chat_interfaces[session_id] = chat
        else:
            # Create new session with provided ID
            chat.start_new_session()
            chat.current_session.id = session_id
            chat_interfaces[session_id] = chat
    else:
        # Create new session
        session_id = chat.start_new_session()
        chat_interfaces[session_id] = chat
    
    return chat

def get_audio_generator() -> AudioGenerator:
    """Get or create audio generator instance"""
    global audio_generator
    if audio_generator is None:
        audio_generator = AudioGenerator()
    return audio_generator

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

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
            model_info=generator.get_model_info(),
            metadata={
                "response_time": response_time,
                "timestamp": end_time.isoformat(),
                "prompt_length": len(request.prompt)
            }
        )
        
    except Exception as e:
        logger.error(f"Text generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/generate/text/stream")
async def generate_text_stream(request: TextGenerationRequest):
    """Generate text with streaming response"""
    try:
        generator = get_text_generator(request.provider, request.model)
        
        async def stream_generator():
            async for chunk in generator.generate_stream(
                prompt=request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature
            ):
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
        
        return StreamingResponse(
            stream_generator(),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )
        
    except Exception as e:
        logger.error(f"Text streaming failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/templates/text")
async def get_text_templates():
    """Get available text generation templates"""
    return {
        "templates": {
            name: {
                "template": template.template,
                "variables": template.variables
            }
            for name, template in COMMON_TEMPLATES.items()
        }
    }

@app.post("/generate/text/template/{template_name}")
async def generate_text_from_template(
    template_name: str,
    variables: Dict[str, Any],
    provider: str = "openai",
    model: str = None
):
    """Generate text using a predefined template"""
    if template_name not in COMMON_TEMPLATES:
        raise HTTPException(status_code=404, detail="Template not found")
    
    try:
        template = COMMON_TEMPLATES[template_name]
        prompt = template.format(**variables)
        
        generator = get_text_generator(provider, model)
        generated_text = generator.generate(prompt=prompt)
        
        return {
            "text": generated_text,
            "template_used": template_name,
            "formatted_prompt": prompt
        }
        
    except Exception as e:
        logger.error(f"Template generation failed: {str(e)}")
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
        image_urls = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        for i, image in enumerate(images):
            filename = f"generated_image_{timestamp}_{i+1}.png"
            file_path = file_manager.save_file(
                content=image.tobytes(),
                filename=filename,
                subdir="generated_images"
            )
            # Convert to URL (adjust based on your serving setup)
            image_urls.append(f"/files/generated_images/{filename}")
        
        # Log usage
        response_time = (end_time - start_time).total_seconds()
        model_manager.log_model_usage(
            model_id=f"{request.provider}_{generator.model}",
            response_time=response_time,
            success=True
        )
        
        return ImageGenerationResponse(
            image_urls=image_urls,
            model_info=generator.get_model_info(),
            metadata={
                "response_time": response_time,
                "timestamp": end_time.isoformat(),
                "num_images": len(images),
                "seed": request.seed
            }
        )
        
    except Exception as e:
        logger.error(f"Image generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/enhance/prompt")
async def enhance_image_prompt(
    prompt: str,
    style: str = None,
    quality_boost: bool = True,
    custom_modifiers: List[str] = None
):
    """Enhance image generation prompt"""
    try:
        enhancer = ImagePromptEnhancer()
        enhanced_prompt = enhancer.enhance_prompt(
            base_prompt=prompt,
            style=style,
            quality_boost=quality_boost,
            custom_modifiers=custom_modifiers
        )
        
        negative_prompt = enhancer.get_negative_prompt(style)
        
        return {
            "original_prompt": prompt,
            "enhanced_prompt": enhanced_prompt,
            "negative_prompt": negative_prompt,
            "style": style
        }
        
    except Exception as e:
        logger.error(f"Prompt enhancement failed: {str(e)}")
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
        
        if request.system_prompt and chat_interface.current_session:
            chat_interface.system_prompt = request.system_prompt
        
        start_time = datetime.now()
        response = chat_interface.send_message(
            message=request.message,
            temperature=request.temperature
        )
        end_time = datetime.now()
        
        return ChatResponse(
            response=response,
            session_id=chat_interface.current_session.id,
            model_info=chat_interface.generator.get_model_info(),
            metadata={
                "response_time": (end_time - start_time).total_seconds(),
                "timestamp": end_time.isoformat(),
                "message_count": len(chat_interface.current_session.messages)
            }
        )
        
    except Exception as e:
        logger.error(f"Chat failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Send message with streaming response"""
    try:
        chat_interface = get_chat_interface(
            session_id=request.session_id,
            provider=request.provider,
            model=request.model
        )
        
        async def stream_generator():
            async for chunk in chat_interface.send_message_stream(
                message=request.message,
                temperature=request.temperature
            ):
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
        
        return StreamingResponse(
            stream_generator(),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )
        
    except Exception as e:
        logger.error(f"Chat streaming failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chat/sessions")
async def list_chat_sessions():
    """List all chat sessions"""
    try:
        # Get sessions from any chat interface (they all access the same storage)
        dummy_chat = ChatInterface()
        sessions = dummy_chat.list_sessions()
        return {"sessions": sessions}
        
    except Exception as e:
        logger.error(f"Failed to list sessions: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chat/sessions/{session_id}")
async def get_chat_session(session_id: str):
    """Get specific chat session"""
    try:
        chat_interface = get_chat_interface(session_id=session_id)
        if not chat_interface.current_session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        return chat_interface.get_session_info()
        
    except Exception as e:
        logger.error(f"Failed to get session: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/chat/sessions/{session_id}")
async def delete_chat_session(session_id: str):
    """Delete chat session"""
    try:
        chat_interface = ChatInterface()
        success = chat_interface.delete_session(session_id)
        
        if success:
            # Remove from memory if present
            if session_id in chat_interfaces:
                del chat_interfaces[session_id]
            return {"message": "Session deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail="Session not found")
        
    except Exception as e:
        logger.error(f"Failed to delete session: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Audio Endpoints
@app.post("/generate/audio/tts")
async def text_to_speech(request: AudioRequest):
    """Convert text to speech"""
    try:
        generator = get_audio_generator()
        
        start_time = datetime.now()
        audio_bytes = generator.text_to_speech(
            text=request.text,
            voice=request.voice,
            model=request.model,
            speed=request.speed,
            output_format="mp3"
        )
        end_time = datetime.now()
        
        # Save audio file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"tts_audio_{timestamp}.mp3"
        file_path = file_manager.save_file(
            content=audio_bytes,
            filename=filename,
            subdir="generated_audio"
        )
        
        return {
            "audio_url": f"/files/generated_audio/{filename}",
            "duration": "unknown",  # Would need to analyze audio to get duration
            "voice": request.voice,
            "model": request.model,
            "metadata": {
                "response_time": (end_time - start_time).total_seconds(),
                "timestamp": end_time.isoformat(),
                "text_length": len(request.text)
            }
        }
        
    except Exception as e:
        logger.error(f"TTS failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/process/audio/stt")
async def speech_to_text(
    audio_file: UploadFile = File(...),
    language: str = Form(None),
    model: str = Form("whisper-1")
):
    """Convert speech to text"""
    try:
        generator = get_audio_generator()
        
        # Read uploaded file
        audio_content = await audio_file.read()
        
        start_time = datetime.now()
        transcription = generator.speech_to_text(
            audio_file=audio_content,
            model=model,
            language=language
        )
        end_time = datetime.now()
        
        return {
            "transcription": transcription,
            "language": language,
            "model": model,
            "metadata": {
                "response_time": (end_time - start_time).total_seconds(),
                "timestamp": end_time.isoformat(),
                "file_size": len(audio_content)
            }
        }
        
    except Exception as e:
        logger.error(f"STT failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/voices")
async def get_available_voices():
    """Get available TTS voices"""
    try:
        generator = get_audio_generator()
        voices = generator.get_available_voices()
        return {"voices": voices}
        
    except Exception as e:
        logger.error(f"Failed to get voices: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Model Management Endpoints
@app.get("/models")
async def list_models():
    """List available models"""
    return {
        "models": model_manager.model_registry,
        "providers": ["openai", "anthropic", "google", "huggingface", "replicate"]
    }

@app.get("/models/capabilities/{capability}")
async def get_models_by_capability(capability: str):
    """Get models by capability"""
    models = model_manager.get_models_by_capability(capability)
    return {"capability": capability, "models": models}

@app.get("/stats/performance")
async def get_performance_stats(model_id: str = None):
    """Get performance statistics"""
    stats = model_manager.get_performance_stats(model_id)
    return {"stats": stats}

# File serving endpoints
@app.get("/files/{file_type}/{filename}")
async def serve_file(file_type: str, filename: str):
    """Serve generated files"""
    file_path = file_manager.base_path / file_type / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(file_path)

# Utility endpoints
@app.post("/utils/validate-keys")
async def validate_api_keys():
    """Validate API keys"""
    from config.config import validate_api_keys
    is_valid = validate_api_keys()
    return {"valid": is_valid}

@app.get("/utils/config")
async def get_config():
    """Get current configuration"""
    return {
        "max_tokens": settings.MAX_TOKENS,
        "temperature": settings.TEMPERATURE,
        "image_size": f"{settings.IMAGE_WIDTH}x{settings.IMAGE_HEIGHT}",
        "debug_mode": settings.DEBUG_MODE
    }

# Background task for cleanup
async def cleanup_old_files():
    """Background task to clean up old files"""
    try:
        deleted_count = file_manager.cleanup_old_files(max_age_days=7)
        logger.info(f"Cleaned up {deleted_count} old files")
    except Exception as e:
        logger.error(f"Cleanup failed: {str(e)}")

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("Starting GenAI API server...")
    
    # Create necessary directories
    from config.config import create_directories
    create_directories()
    
    # Load model registry
    model_manager.load_registry()
    
    # Schedule cleanup task
    from ..utils import task_scheduler
    task_scheduler.schedule_task(
        "file_cleanup",
        cleanup_old_files,
        interval_seconds=86400  # Daily cleanup
    )
    
    logger.info("GenAI API server started successfully")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down GenAI API server...")
    
    # Save model registry
    model_manager.save_registry()
    
    # Stop task scheduler
    from ..utils import task_scheduler
    task_scheduler.stop()
    
    logger.info("GenAI API server shutdown complete")

# Development server function
def run_server(host: str = None, port: int = None, reload: bool = False):
    """Run the development server"""
    host = host or settings.API_HOST
    port = port or settings.API_PORT
    
    uvicorn.run(
        "src.api:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )

if __name__ == "__main__":
    run_server(reload=True)