"""
Image Generation Module
Supports DALL-E, Stable Diffusion, and other image generation models
"""

import asyncio
import base64
import io
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import requests
from PIL import Image
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
import openai
import replicate
from config.config import settings, SUPPORTED_IMAGE_FORMATS

class ImageGenerator:
    """Unified image generation interface supporting multiple AI providers"""
    
    def __init__(self, provider: str = "openai", model: str = None):
        """
        Initialize image generator
        
        Args:
            provider: AI provider ("openai", "replicate", "huggingface")
            model: Specific model name (uses default if None)
        """
        self.provider = provider.lower()
        self.model = model or self._get_default_model()
        self.client = self._initialize_client()
        
    def _get_default_model(self) -> str:
        """Get default model for the provider"""
        defaults = {
            "openai": "dall-e-3",
            "replicate": "stability-ai/stable-diffusion:db21e45d3f7023abc2a46ee38a23973f6dce16bb082a930b0c49861f96d1e5bf",
            "huggingface": "runwayml/stable-diffusion-v1-5"
        }
        return defaults.get(self.provider, "dall-e-3")
    
    def _initialize_client(self):
        """Initialize the appropriate client based on provider"""
        if self.provider == "openai":
            if not settings.OPENAI_API_KEY:
                raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
            return openai.OpenAI(api_key=settings.OPENAI_API_KEY)
            
        elif self.provider == "replicate":
            if not settings.REPLICATE_API_TOKEN:
                raise ValueError("Replicate API token not found. Please set REPLICATE_API_TOKEN environment variable.")
            return replicate.Client(api_token=settings.REPLICATE_API_TOKEN)
            
        elif self.provider == "huggingface":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            pipe = StableDiffusionPipeline.from_pretrained(
                self.model,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                use_auth_token=settings.HUGGINGFACE_TOKEN
            )
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            pipe = pipe.to(device)
            
            # Enable memory efficient attention if available
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()
            if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                except Exception:
                    pass  # xformers not available
                    
            return pipe
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def generate(
        self,
        prompt: str,
        negative_prompt: str = None,
        width: int = None,
        height: int = None,
        num_images: int = 1,
        num_inference_steps: int = None,
        guidance_scale: float = 7.5,
        seed: int = None,
        **kwargs
    ) -> List[Image.Image]:
        """
        Generate images based on text prompt
        
        Args:
            prompt: Text description of desired image
            negative_prompt: What to avoid in the image
            width: Image width in pixels
            height: Image height in pixels
            num_images: Number of images to generate
            num_inference_steps: Number of denoising steps
            guidance_scale: How closely to follow the prompt
            seed: Random seed for reproducibility
            **kwargs: Additional provider-specific parameters
            
        Returns:
            List of PIL Image objects
        """
        width = width or settings.IMAGE_WIDTH
        height = height or settings.IMAGE_HEIGHT
        num_inference_steps = num_inference_steps or settings.NUM_INFERENCE_STEPS
        
        if self.provider == "openai":
            return self._generate_openai(prompt, width, height, num_images, **kwargs)
        elif self.provider == "replicate":
            return self._generate_replicate(prompt, negative_prompt, width, height, 
                                          num_images, num_inference_steps, guidance_scale, seed, **kwargs)
        elif self.provider == "huggingface":
            return self._generate_huggingface(prompt, negative_prompt, width, height,
                                            num_images, num_inference_steps, guidance_scale, seed, **kwargs)
    
    def _generate_openai(self, prompt: str, width: int, height: int, num_images: int, **kwargs) -> List[Image.Image]:
        """Generate images using OpenAI DALL-E"""
        try:
            # DALL-E 3 only supports 1024x1024, 1024x1792, or 1792x1024
            size = self._get_dalle_size(width, height)
            
            response = self.client.images.generate(
                model=self.model,
                prompt=prompt,
                size=size,
                quality="standard",
                n=num_images,
                **kwargs
            )
            
            images = []
            for image_data in response.data:
                if hasattr(image_data, 'url') and image_data.url:
                    # Download image from URL
                    img_response = requests.get(image_data.url)
                    img_response.raise_for_status()
                    image = Image.open(io.BytesIO(img_response.content))
                    images.append(image)
                elif hasattr(image_data, 'b64_json') and image_data.b64_json:
                    # Decode base64 image
                    image_bytes = base64.b64decode(image_data.b64_json)
                    image = Image.open(io.BytesIO(image_bytes))
                    images.append(image)
            
            return images
        except Exception as e:
            raise Exception(f"OpenAI image generation failed: {str(e)}")
    
    def _get_dalle_size(self, width: int, height: int) -> str:
        """Convert dimensions to DALL-E supported size"""
        if width == height:
            return "1024x1024"
        elif width > height:
            return "1792x1024"
        else:
            return "1024x1792"
    
    def _generate_replicate(self, prompt: str, negative_prompt: str, width: int, height: int,
                          num_images: int, num_inference_steps: int, guidance_scale: float, 
                          seed: int, **kwargs) -> List[Image.Image]:
        """Generate images using Replicate API"""
        try:
            input_data = {
                "prompt": prompt,
                "width": width,
                "height": height,
                "num_outputs": num_images,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
            }
            
            if negative_prompt:
                input_data["negative_prompt"] = negative_prompt
            if seed:
                input_data["seed"] = seed
                
            input_data.update(kwargs)
            
            output = self.client.run(self.model, input=input_data)
            
            images = []
            for url in output:
                img_response = requests.get(url)
                img_response.raise_for_status()
                image = Image.open(io.BytesIO(img_response.content))
                images.append(image)
            
            return images
        except Exception as e:
            raise Exception(f"Replicate image generation failed: {str(e)}")
    
    def _generate_huggingface(self, prompt: str, negative_prompt: str, width: int, height: int,
                            num_images: int, num_inference_steps: int, guidance_scale: float,
                            seed: int, **kwargs) -> List[Image.Image]:
        """Generate images using Hugging Face Diffusers"""
        try:
            # Set seed for reproducibility
            if seed is not None:
                torch.manual_seed(seed)
            
            images = self.client(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_images_per_prompt=num_images,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                **kwargs
            ).images
            
            return images
        except Exception as e:
            raise Exception(f"Hugging Face image generation failed: {str(e)}")
    
    def generate_variations(
        self,
        image: Union[Image.Image, str, Path],
        prompt: str = None,
        num_variations: int = 4,
        **kwargs
    ) -> List[Image.Image]:
        """
        Generate variations of an existing image
        
        Args:
            image: Input image (PIL Image, file path, or base64 string)
            prompt: Optional text prompt for guided variations
            num_variations: Number of variations to generate
            **kwargs: Additional parameters
            
        Returns:
            List of variation images
        """
        if self.provider == "openai":
            return self._generate_variations_openai(image, num_variations, **kwargs)
        else:
            raise NotImplementedError(f"Image variations not supported for {self.provider}")
    
    def _generate_variations_openai(self, image: Union[Image.Image, str, Path], 
                                  num_variations: int, **kwargs) -> List[Image.Image]:
        """Generate variations using OpenAI"""
        try:
            # Convert image to bytes if needed
            if isinstance(image, (str, Path)):
                with open(image, 'rb') as f:
                    image_bytes = f.read()
            elif isinstance(image, Image.Image):
                img_byte_arr = io.BytesIO()
                image.save(img_byte_arr, format='PNG')
                image_bytes = img_byte_arr.getvalue()
            else:
                raise ValueError("Unsupported image format")
            
            response = self.client.images.create_variation(
                image=image_bytes,
                n=num_variations,
                size="1024x1024",
                **kwargs
            )
            
            images = []
            for image_data in response.data:
                img_response = requests.get(image_data.url)
                img_response.raise_for_status()
                image = Image.open(io.BytesIO(img_response.content))
                images.append(image)
            
            return images
        except Exception as e:
            raise Exception(f"OpenAI variation generation failed: {str(e)}")
    
    def upscale_image(
        self,
        image: Union[Image.Image, str, Path],
        scale_factor: int = 2,
        **kwargs
    ) -> Image.Image:
        """
        Upscale an image using AI
        
        Args:
            image: Input image
            scale_factor: Upscaling factor (2x, 4x, etc.)
            **kwargs: Additional parameters
            
        Returns:
            Upscaled image
        """
        # This would require additional models like Real-ESRGAN
        # For now, just return a simple PIL resize
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        
        new_size = (image.width * scale_factor, image.height * scale_factor)
        return image.resize(new_size, Image.Resampling.LANCZOS)
    
    def save_images(
        self,
        images: List[Image.Image],
        output_dir: Union[str, Path],
        prefix: str = "generated",
        format: str = "PNG"
    ) -> List[Path]:
        """
        Save generated images to disk
        
        Args:
            images: List of PIL images to save
            output_dir: Directory to save images
            prefix: Filename prefix
            format: Image format (PNG, JPEG, etc.)
            
        Returns:
            List of saved file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        saved_paths = []
        for i, image in enumerate(images):
            filename = f"{prefix}_{i+1:03d}.{format.lower()}"
            file_path = output_dir / filename
            image.save(file_path, format=format)
            saved_paths.append(file_path)
        
        return saved_paths
    
    def get_available_models(self) -> List[str]:
        """Get list of available models for the current provider"""
        models = {
            "openai": ["dall-e-3", "dall-e-2"],
            "replicate": [
                "stability-ai/stable-diffusion",
                "stability-ai/stable-diffusion-xl-base-1.0",
                "prompthero/openjourney"
            ],
            "huggingface": [
                "runwayml/stable-diffusion-v1-5",
                "stabilityai/stable-diffusion-2-1",
                "stabilityai/stable-diffusion-xl-base-1.0"
            ]
        }
        return models.get(self.provider, [])
    
    def set_model(self, model: str):
        """Change the current model"""
        self.model = model
        self.client = self._initialize_client()
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model"""
        return {
            "provider": self.provider,
            "model": self.model,
            "default_size": f"{settings.IMAGE_WIDTH}x{settings.IMAGE_HEIGHT}",
            "inference_steps": settings.NUM_INFERENCE_STEPS
        }


class ImagePromptEnhancer:
    """Utility class for enhancing image generation prompts"""
    
    def __init__(self):
        self.style_modifiers = {
            "photorealistic": "hyperrealistic, photorealistic, high resolution, detailed",
            "artistic": "artistic, painterly, creative, expressive",
            "anime": "anime style, manga, cel shading, vibrant colors",
            "oil_painting": "oil painting, classical art style, textured brushstrokes",
            "watercolor": "watercolor painting, soft edges, flowing colors",
            "digital_art": "digital art, concept art, detailed, professional",
            "vintage": "vintage style, retro, aged, nostalgic",
            "minimalist": "minimalist, clean, simple, geometric"
        }
        
        self.quality_enhancers = [
            "high quality", "detailed", "sharp focus", "professional",
            "masterpiece", "trending on artstation", "award winning"
        ]
    
    def enhance_prompt(
        self,
        base_prompt: str,
        style: str = None,
        quality_boost: bool = True,
        custom_modifiers: List[str] = None
    ) -> str:
        """
        Enhance a basic prompt with style and quality modifiers
        
        Args:
            base_prompt: Original prompt
            style: Style modifier to apply
            quality_boost: Whether to add quality enhancers
            custom_modifiers: Additional custom modifiers
            
        Returns:
            Enhanced prompt
        """
        enhanced_parts = [base_prompt]
        
        if style and style in self.style_modifiers:
            enhanced_parts.append(self.style_modifiers[style])
        
        if quality_boost:
            enhanced_parts.extend(self.quality_enhancers[:3])  # Add top 3 quality enhancers
        
        if custom_modifiers:
            enhanced_parts.extend(custom_modifiers)
        
        return ", ".join(enhanced_parts)
    
    def get_negative_prompt(self, style: str = None) -> str:
        """Get appropriate negative prompt for the style"""
        base_negative = "blurry, low quality, distorted, deformed, ugly, bad anatomy"
        
        style_negatives = {
            "photorealistic": "cartoon, anime, painting, drawing, sketch",
            "artistic": "photograph, realistic, photorealistic",
            "anime": "realistic, photorealistic, western cartoon style"
        }
        
        if style and style in style_negatives:
            return f"{base_negative}, {style_negatives[style]}"
        
        return base_negative