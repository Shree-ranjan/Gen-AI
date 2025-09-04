"""
Text Generation Module
Supports multiple providers: OpenAI, Anthropic, Google, Hugging Face
"""

import asyncio
from typing import List, Dict, Any, Optional, Union, AsyncGenerator
import openai
from anthropic import Anthropic
import google.generativeai as genai
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from config.config import settings, MODEL_CONFIGS

class TextGenerator:
    """Unified text generation interface supporting multiple AI providers"""
    
    def __init__(self, provider: str = "openai", model: str = None):
        """
        Initialize text generator
        
        Args:
            provider: AI provider ("openai", "anthropic", "google", "huggingface")
            model: Specific model name (uses default if None)
        """
        self.provider = provider.lower()
        self.model = model or self._get_default_model()
        self.client = self._initialize_client()
        
    def _get_default_model(self) -> str:
        """Get default model for the provider"""
        defaults = {
            "openai": "gpt-3.5-turbo",
            "anthropic": "claude-3-haiku-20240307",
            "google": "gemini-pro",
            "huggingface": "microsoft/DialoGPT-medium"
        }
        return defaults.get(self.provider, "gpt-3.5-turbo")
    
    def _initialize_client(self):
        """Initialize the appropriate client based on provider"""
        if self.provider == "openai":
            if not settings.OPENAI_API_KEY:
                raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
            return openai.OpenAI(api_key=settings.OPENAI_API_KEY)
            
        elif self.provider == "anthropic":
            if not settings.ANTHROPIC_API_KEY:
                raise ValueError("Anthropic API key not found. Please set ANTHROPIC_API_KEY environment variable.")
            return Anthropic(api_key=settings.ANTHROPIC_API_KEY)
            
        elif self.provider == "google":
            if not settings.GOOGLE_API_KEY:
                raise ValueError("Google API key not found. Please set GOOGLE_API_KEY environment variable.")
            genai.configure(api_key=settings.GOOGLE_API_KEY)
            return genai.GenerativeModel(self.model)
            
        elif self.provider == "huggingface":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            return pipeline(
                "text-generation",
                model=self.model,
                device=device,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            )
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = None,
        temperature: float = None,
        top_p: float = None,
        **kwargs
    ) -> str:
        """
        Generate text based on prompt
        
        Args:
            prompt: Input text prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 to 2.0)
            top_p: Top-p sampling parameter
            **kwargs: Additional provider-specific parameters
            
        Returns:
            Generated text
        """
        max_tokens = max_tokens or settings.MAX_TOKENS
        temperature = temperature or settings.TEMPERATURE
        top_p = top_p or settings.TOP_P
        
        if self.provider == "openai":
            return self._generate_openai(prompt, max_tokens, temperature, top_p, **kwargs)
        elif self.provider == "anthropic":
            return self._generate_anthropic(prompt, max_tokens, temperature, top_p, **kwargs)
        elif self.provider == "google":
            return self._generate_google(prompt, max_tokens, temperature, top_p, **kwargs)
        elif self.provider == "huggingface":
            return self._generate_huggingface(prompt, max_tokens, temperature, top_p, **kwargs)
    
    def _generate_openai(self, prompt: str, max_tokens: int, temperature: float, top_p: float, **kwargs) -> str:
        """Generate text using OpenAI API"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                **kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"OpenAI generation failed: {str(e)}")
    
    def _generate_anthropic(self, prompt: str, max_tokens: int, temperature: float, top_p: float, **kwargs) -> str:
        """Generate text using Anthropic API"""
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                messages=[{"role": "user", "content": prompt}],
                **kwargs
            )
            return response.content[0].text
        except Exception as e:
            raise Exception(f"Anthropic generation failed: {str(e)}")
    
    def _generate_google(self, prompt: str, max_tokens: int, temperature: float, top_p: float, **kwargs) -> str:
        """Generate text using Google Gemini API"""
        try:
            generation_config = genai.types.GenerationConfig(
                max_output_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                **kwargs
            )
            response = self.client.generate_content(
                prompt,
                generation_config=generation_config
            )
            return response.text
        except Exception as e:
            raise Exception(f"Google generation failed: {str(e)}")
    
    def _generate_huggingface(self, prompt: str, max_tokens: int, temperature: float, top_p: float, **kwargs) -> str:
        """Generate text using Hugging Face transformers"""
        try:
            response = self.client(
                prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.client.tokenizer.eos_token_id,
                **kwargs
            )
            generated_text = response[0]['generated_text']
            # Remove the input prompt from the response
            return generated_text[len(prompt):].strip()
        except Exception as e:
            raise Exception(f"Hugging Face generation failed: {str(e)}")
    
    async def generate_stream(
        self,
        prompt: str,
        max_tokens: int = None,
        temperature: float = None,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """
        Generate text with streaming response
        
        Args:
            prompt: Input text prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional parameters
            
        Yields:
            Text chunks as they are generated
        """
        max_tokens = max_tokens or settings.MAX_TOKENS
        temperature = temperature or settings.TEMPERATURE
        
        if self.provider == "openai":
            async for chunk in self._generate_openai_stream(prompt, max_tokens, temperature, **kwargs):
                yield chunk
        else:
            # For non-streaming providers, yield the complete response
            result = self.generate(prompt, max_tokens, temperature, **kwargs)
            yield result
    
    async def _generate_openai_stream(self, prompt: str, max_tokens: int, temperature: float, **kwargs):
        """Stream generation from OpenAI"""
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
                **kwargs
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise Exception(f"OpenAI streaming failed: {str(e)}")
    
    def generate_batch(
        self,
        prompts: List[str],
        max_tokens: int = None,
        temperature: float = None,
        **kwargs
    ) -> List[str]:
        """
        Generate text for multiple prompts
        
        Args:
            prompts: List of input prompts
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional parameters
            
        Returns:
            List of generated texts
        """
        return [
            self.generate(prompt, max_tokens, temperature, **kwargs)
            for prompt in prompts
        ]
    
    def get_available_models(self) -> List[str]:
        """Get list of available models for the current provider"""
        return MODEL_CONFIGS.get(self.provider, {}).get("text_models", [self.model])
    
    def set_model(self, model: str):
        """Change the current model"""
        self.model = model
        self.client = self._initialize_client()
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model"""
        return {
            "provider": self.provider,
            "model": self.model,
            "max_tokens": settings.MAX_TOKENS,
            "temperature": settings.TEMPERATURE,
            "top_p": settings.TOP_P
        }


class PromptTemplate:
    """Template class for managing and formatting prompts"""
    
    def __init__(self, template: str, variables: List[str] = None):
        """
        Initialize prompt template
        
        Args:
            template: Template string with {variable} placeholders
            variables: List of variable names expected in template
        """
        self.template = template
        self.variables = variables or []
    
    def format(self, **kwargs) -> str:
        """
        Format template with provided variables
        
        Args:
            **kwargs: Variable values to substitute
            
        Returns:
            Formatted prompt string
        """
        try:
            return self.template.format(**kwargs)
        except KeyError as e:
            missing_var = str(e).strip("'")
            raise ValueError(f"Missing required variable: {missing_var}")
    
    def validate_variables(self, **kwargs) -> bool:
        """Check if all required variables are provided"""
        provided_vars = set(kwargs.keys())
        required_vars = set(self.variables)
        return required_vars.issubset(provided_vars)


# Common prompt templates
COMMON_TEMPLATES = {
    "summarization": PromptTemplate(
        "Please summarize the following text in {length} words or less:\n\n{text}",
        ["text", "length"]
    ),
    "translation": PromptTemplate(
        "Translate the following text from {source_lang} to {target_lang}:\n\n{text}",
        ["text", "source_lang", "target_lang"]
    ),
    "code_explanation": PromptTemplate(
        "Explain the following {language} code:\n\n```{language}\n{code}\n```",
        ["code", "language"]
    ),
    "creative_writing": PromptTemplate(
        "Write a {genre} story about {topic} in {style} style. Length: {length} words.",
        ["genre", "topic", "style", "length"]
    ),
    "question_answering": PromptTemplate(
        "Context: {context}\n\nQuestion: {question}\n\nAnswer:",
        ["context", "question"]
    )
}