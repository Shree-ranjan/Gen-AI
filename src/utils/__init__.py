"""
Utilities Module
Common utilities for model management, API clients, and helper functions
"""

import asyncio
import json
import time
import hashlib
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
from datetime import datetime, timedelta
import requests
import aiohttp
from config.config import settings

class ModelManager:
    """
    Manages AI models, caching, and performance monitoring
    """
    
    def __init__(self):
        self.models_dir = settings.MODELS_DIR
        self.cache_dir = self.models_dir / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.performance_log = []
        self.model_registry = {}
        
    def register_model(
        self,
        model_id: str,
        provider: str,
        model_name: str,
        capabilities: List[str],
        metadata: Dict[str, Any] = None
    ):
        """
        Register a model in the model registry
        
        Args:
            model_id: Unique identifier for the model
            provider: AI provider (openai, anthropic, etc.)
            model_name: Official model name
            capabilities: List of capabilities (text, image, audio, etc.)
            metadata: Additional model metadata
        """
        self.model_registry[model_id] = {
            "provider": provider,
            "model_name": model_name,
            "capabilities": capabilities,
            "metadata": metadata or {},
            "registered_at": datetime.now().isoformat(),
            "usage_count": 0,
            "total_tokens": 0,
            "average_response_time": 0.0
        }
    
    def get_models_by_capability(self, capability: str) -> List[Dict[str, Any]]:
        """
        Get all models that support a specific capability
        
        Args:
            capability: Capability to filter by (text, image, audio, etc.)
            
        Returns:
            List of matching models
        """
        return [
            {**model_info, "model_id": model_id}
            for model_id, model_info in self.model_registry.items()
            if capability in model_info["capabilities"]
        ]
    
    def get_best_model(
        self,
        capability: str,
        criteria: str = "performance"
    ) -> Optional[str]:
        """
        Get the best model for a specific capability based on criteria
        
        Args:
            capability: Required capability
            criteria: Selection criteria (performance, cost, speed)
            
        Returns:
            Best model ID or None if no suitable model found
        """
        suitable_models = self.get_models_by_capability(capability)
        
        if not suitable_models:
            return None
        
        if criteria == "performance":
            # Sort by usage count and average response time
            return max(
                suitable_models,
                key=lambda m: m["usage_count"] / (m["average_response_time"] + 1)
            )["model_id"]
        elif criteria == "speed":
            # Sort by average response time (lower is better)
            return min(
                suitable_models,
                key=lambda m: m["average_response_time"] or float('inf')
            )["model_id"]
        else:
            # Default to first available
            return suitable_models[0]["model_id"]
    
    def log_model_usage(
        self,
        model_id: str,
        response_time: float,
        tokens_used: int = 0,
        success: bool = True,
        error_message: str = None
    ):
        """
        Log model usage for performance tracking
        
        Args:
            model_id: Model identifier
            response_time: Response time in seconds
            tokens_used: Number of tokens consumed
            success: Whether the request was successful
            error_message: Error message if request failed
        """
        # Update model registry
        if model_id in self.model_registry:
            model_info = self.model_registry[model_id]
            model_info["usage_count"] += 1
            model_info["total_tokens"] += tokens_used
            
            # Update average response time
            prev_avg = model_info["average_response_time"]
            usage_count = model_info["usage_count"]
            model_info["average_response_time"] = (
                (prev_avg * (usage_count - 1) + response_time) / usage_count
            )
        
        # Add to performance log
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "model_id": model_id,
            "response_time": response_time,
            "tokens_used": tokens_used,
            "success": success,
            "error_message": error_message
        }
        self.performance_log.append(log_entry)
        
        # Keep only recent entries (last 1000)
        if len(self.performance_log) > 1000:
            self.performance_log = self.performance_log[-1000:]
    
    def get_performance_stats(self, model_id: str = None) -> Dict[str, Any]:
        """
        Get performance statistics for a model or all models
        
        Args:
            model_id: Specific model ID (all models if None)
            
        Returns:
            Performance statistics
        """
        if model_id:
            model_logs = [log for log in self.performance_log if log["model_id"] == model_id]
        else:
            model_logs = self.performance_log
        
        if not model_logs:
            return {"error": "No usage data found"}
        
        successful_logs = [log for log in model_logs if log["success"]]
        failed_logs = [log for log in model_logs if not log["success"]]
        
        stats = {
            "total_requests": len(model_logs),
            "successful_requests": len(successful_logs),
            "failed_requests": len(failed_logs),
            "success_rate": len(successful_logs) / len(model_logs) * 100,
            "total_tokens": sum(log["tokens_used"] for log in successful_logs),
            "average_response_time": sum(log["response_time"] for log in successful_logs) / len(successful_logs) if successful_logs else 0,
            "min_response_time": min((log["response_time"] for log in successful_logs), default=0),
            "max_response_time": max((log["response_time"] for log in successful_logs), default=0)
        }
        
        return stats
    
    def save_registry(self):
        """Save model registry to disk"""
        registry_file = self.models_dir / "model_registry.json"
        with open(registry_file, 'w') as f:
            json.dump(self.model_registry, f, indent=2)
    
    def load_registry(self):
        """Load model registry from disk"""
        registry_file = self.models_dir / "model_registry.json"
        if registry_file.exists():
            with open(registry_file, 'r') as f:
                self.model_registry = json.load(f)


class APIClient:
    """
    Generic API client with rate limiting, caching, and error handling
    """
    
    def __init__(self, base_url: str = None, api_key: str = None, rate_limit: int = 60):
        """
        Initialize API client
        
        Args:
            base_url: Base URL for API requests
            api_key: API key for authentication
            rate_limit: Requests per minute limit
        """
        self.base_url = base_url
        self.api_key = api_key
        self.rate_limit = rate_limit
        self.request_times = []
        
        # Response cache
        self.cache = {}
        self.cache_duration = timedelta(hours=1)  # Default cache duration
        
    def _check_rate_limit(self):
        """Check if we're within rate limits"""
        now = datetime.now()
        # Remove requests older than 1 minute
        self.request_times = [
            req_time for req_time in self.request_times
            if now - req_time < timedelta(minutes=1)
        ]
        
        if len(self.request_times) >= self.rate_limit:
            # Calculate wait time
            oldest_request = min(self.request_times)
            wait_time = 60 - (now - oldest_request).total_seconds()
            if wait_time > 0:
                time.sleep(wait_time)
    
    def _get_cache_key(self, url: str, params: Dict = None, data: Dict = None) -> str:
        """Generate cache key for request"""
        cache_data = {
            "url": url,
            "params": params or {},
            "data": data or {}
        }
        cache_string = json.dumps(cache_data, sort_keys=True)
        return hashlib.md5(cache_string.encode()).hexdigest()
    
    def _is_cache_valid(self, cache_entry: Dict) -> bool:
        """Check if cache entry is still valid"""
        cached_time = datetime.fromisoformat(cache_entry["timestamp"])
        return datetime.now() - cached_time < self.cache_duration
    
    def request(
        self,
        method: str,
        url: str,
        params: Dict = None,
        data: Dict = None,
        headers: Dict = None,
        use_cache: bool = True,
        timeout: int = 30
    ) -> Dict[str, Any]:
        """
        Make API request with rate limiting and caching
        
        Args:
            method: HTTP method (GET, POST, etc.)
            url: Request URL
            params: URL parameters
            data: Request data
            headers: Request headers
            use_cache: Whether to use response caching
            timeout: Request timeout in seconds
            
        Returns:
            Response data
        """
        # Check cache for GET requests
        if method.upper() == "GET" and use_cache:
            cache_key = self._get_cache_key(url, params)
            if cache_key in self.cache and self._is_cache_valid(self.cache[cache_key]):
                return self.cache[cache_key]["data"]
        
        # Check rate limit
        self._check_rate_limit()
        
        # Prepare headers
        request_headers = headers or {}
        if self.api_key:
            request_headers["Authorization"] = f"Bearer {self.api_key}"
        
        # Build full URL
        full_url = url if url.startswith("http") else f"{self.base_url}/{url.lstrip('/')}"
        
        try:
            # Make request
            response = requests.request(
                method=method,
                url=full_url,
                params=params,
                json=data,
                headers=request_headers,
                timeout=timeout
            )
            response.raise_for_status()
            
            # Record request time
            self.request_times.append(datetime.now())
            
            # Parse response
            try:
                response_data = response.json()
            except ValueError:
                response_data = {"text": response.text, "status_code": response.status_code}
            
            # Cache GET responses
            if method.upper() == "GET" and use_cache:
                cache_key = self._get_cache_key(url, params)
                self.cache[cache_key] = {
                    "data": response_data,
                    "timestamp": datetime.now().isoformat()
                }
            
            return response_data
            
        except requests.RequestException as e:
            raise Exception(f"API request failed: {str(e)}")
    
    async def async_request(
        self,
        method: str,
        url: str,
        params: Dict = None,
        data: Dict = None,
        headers: Dict = None,
        timeout: int = 30
    ) -> Dict[str, Any]:
        """
        Make async API request
        
        Args:
            method: HTTP method
            url: Request URL
            params: URL parameters
            data: Request data
            headers: Request headers
            timeout: Request timeout
            
        Returns:
            Response data
        """
        # Prepare headers
        request_headers = headers or {}
        if self.api_key:
            request_headers["Authorization"] = f"Bearer {self.api_key}"
        
        # Build full URL
        full_url = url if url.startswith("http") else f"{self.base_url}/{url.lstrip('/')}"
        
        timeout_config = aiohttp.ClientTimeout(total=timeout)
        
        try:
            async with aiohttp.ClientSession(timeout=timeout_config) as session:
                async with session.request(
                    method=method,
                    url=full_url,
                    params=params,
                    json=data,
                    headers=request_headers
                ) as response:
                    response.raise_for_status()
                    
                    try:
                        response_data = await response.json()
                    except ValueError:
                        text = await response.text()
                        response_data = {"text": text, "status_code": response.status}
                    
                    return response_data
                    
        except aiohttp.ClientError as e:
            raise Exception(f"Async API request failed: {str(e)}")
    
    def clear_cache(self):
        """Clear response cache"""
        self.cache = {}


class FileManager:
    """
    Utility for managing files, uploads, and downloads
    """
    
    def __init__(self, base_path: Path = None):
        """
        Initialize file manager
        
        Args:
            base_path: Base directory for file operations
        """
        self.base_path = base_path or settings.DATA_DIR
        self.base_path.mkdir(parents=True, exist_ok=True)
        
        self.allowed_extensions = {
            "image": [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"],
            "audio": [".wav", ".mp3", ".flac", ".m4a", ".ogg"],
            "text": [".txt", ".md", ".json", ".csv", ".tsv"],
            "document": [".pdf", ".docx", ".doc", ".rtf"]
        }
    
    def save_file(
        self,
        content: Union[str, bytes],
        filename: str,
        subdir: str = None
    ) -> Path:
        """
        Save content to file
        
        Args:
            content: File content (string or bytes)
            filename: Target filename
            subdir: Subdirectory to save in
            
        Returns:
            Path to saved file
        """
        # Create target directory
        target_dir = self.base_path
        if subdir:
            target_dir = target_dir / subdir
            target_dir.mkdir(parents=True, exist_ok=True)
        
        # Save file
        file_path = target_dir / filename
        
        if isinstance(content, str):
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
        else:
            with open(file_path, 'wb') as f:
                f.write(content)
        
        return file_path
    
    def load_file(self, file_path: Union[str, Path]) -> Union[str, bytes]:
        """
        Load file content
        
        Args:
            file_path: Path to file
            
        Returns:
            File content
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Try to read as text first
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Read as binary
            with open(file_path, 'rb') as f:
                return f.read()
    
    def get_file_info(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Get file information
        
        Args:
            file_path: Path to file
            
        Returns:
            File information dictionary
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        stat = file_path.stat()
        
        return {
            "name": file_path.name,
            "path": str(file_path),
            "size": stat.st_size,
            "size_human": self._format_file_size(stat.st_size),
            "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "extension": file_path.suffix.lower(),
            "type": self._get_file_type(file_path.suffix.lower())
        }
    
    def _format_file_size(self, size_bytes: int) -> str:
        """Format file size in human readable format"""
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size_bytes < 1024:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024
        return f"{size_bytes:.1f} PB"
    
    def _get_file_type(self, extension: str) -> str:
        """Get file type based on extension"""
        for file_type, extensions in self.allowed_extensions.items():
            if extension in extensions:
                return file_type
        return "other"
    
    def list_files(
        self,
        directory: Union[str, Path] = None,
        file_type: str = None,
        recursive: bool = False
    ) -> List[Dict[str, Any]]:
        """
        List files in directory
        
        Args:
            directory: Directory to list (base_path if None)
            file_type: Filter by file type
            recursive: Include subdirectories
            
        Returns:
            List of file information dictionaries
        """
        directory = Path(directory) if directory else self.base_path
        
        if not directory.exists():
            return []
        
        files = []
        pattern = "**/*" if recursive else "*"
        
        for file_path in directory.glob(pattern):
            if file_path.is_file():
                try:
                    file_info = self.get_file_info(file_path)
                    
                    # Filter by file type if specified
                    if file_type is None or file_info["type"] == file_type:
                        files.append(file_info)
                        
                except Exception:
                    continue  # Skip files we can't access
        
        return sorted(files, key=lambda f: f["modified"], reverse=True)
    
    def cleanup_old_files(
        self,
        directory: Union[str, Path] = None,
        max_age_days: int = 30,
        file_type: str = None
    ) -> int:
        """
        Clean up old files
        
        Args:
            directory: Directory to clean (base_path if None)
            max_age_days: Maximum age in days
            file_type: Only clean files of this type
            
        Returns:
            Number of files deleted
        """
        directory = Path(directory) if directory else self.base_path
        cutoff_time = datetime.now() - timedelta(days=max_age_days)
        
        deleted_count = 0
        
        for file_path in directory.rglob("*"):
            if file_path.is_file():
                try:
                    stat = file_path.stat()
                    file_time = datetime.fromtimestamp(stat.st_mtime)
                    
                    if file_time < cutoff_time:
                        # Check file type filter
                        if file_type is None or self._get_file_type(file_path.suffix.lower()) == file_type:
                            file_path.unlink()
                            deleted_count += 1
                            
                except Exception:
                    continue  # Skip files we can't access
        
        return deleted_count


class TaskScheduler:
    """
    Simple task scheduler for background operations
    """
    
    def __init__(self):
        self.tasks = {}
        self.running = False
    
    def schedule_task(
        self,
        task_id: str,
        func: callable,
        interval_seconds: int,
        args: tuple = (),
        kwargs: dict = None
    ):
        """
        Schedule a recurring task
        
        Args:
            task_id: Unique task identifier
            func: Function to execute
            interval_seconds: Execution interval in seconds
            args: Function arguments
            kwargs: Function keyword arguments
        """
        self.tasks[task_id] = {
            "func": func,
            "interval": interval_seconds,
            "args": args or (),
            "kwargs": kwargs or {},
            "last_run": None,
            "next_run": datetime.now()
        }
    
    def remove_task(self, task_id: str):
        """Remove a scheduled task"""
        if task_id in self.tasks:
            del self.tasks[task_id]
    
    async def start(self):
        """Start the task scheduler"""
        self.running = True
        
        while self.running:
            now = datetime.now()
            
            for task_id, task_info in self.tasks.items():
                if now >= task_info["next_run"]:
                    try:
                        # Execute task
                        result = task_info["func"](*task_info["args"], **task_info["kwargs"])
                        
                        # Handle async functions
                        if asyncio.iscoroutine(result):
                            await result
                        
                        # Schedule next run
                        task_info["last_run"] = now
                        task_info["next_run"] = now + timedelta(seconds=task_info["interval"])
                        
                    except Exception as e:
                        print(f"Task {task_id} failed: {e}")
                        # Still schedule next run
                        task_info["next_run"] = now + timedelta(seconds=task_info["interval"])
            
            # Sleep for a short time before checking again
            await asyncio.sleep(1)
    
    def stop(self):
        """Stop the task scheduler"""
        self.running = False


# Initialize global instances
model_manager = ModelManager()
file_manager = FileManager()
task_scheduler = TaskScheduler()

# Register common models
model_manager.register_model("gpt-4", "openai", "gpt-4", ["text", "chat"])
model_manager.register_model("gpt-3.5-turbo", "openai", "gpt-3.5-turbo", ["text", "chat"])
model_manager.register_model("dall-e-3", "openai", "dall-e-3", ["image"])
model_manager.register_model("claude-3-opus", "anthropic", "claude-3-opus-20240229", ["text", "chat"])
model_manager.register_model("claude-3-sonnet", "anthropic", "claude-3-sonnet-20240229", ["text", "chat"])
model_manager.register_model("stable-diffusion", "huggingface", "runwayml/stable-diffusion-v1-5", ["image"])