"""
API Server Startup Script
Convenience script to start the FastAPI server with various options
"""

import argparse
import sys
import uvicorn
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

def main():
    """Main function to start the API server"""
    parser = argparse.ArgumentParser(description="Start GenAI Project API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    parser.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"], help="Log level")
    
    args = parser.parse_args()
    
    print("🚀 Starting GenAI Project API Server")
    print(f"📡 Server will be available at: http://{args.host}:{args.port}")
    print(f"📚 API Documentation: http://{args.host}:{args.port}/docs")
    print("=" * 60)
    
    # Change to project directory
    import os
    os.chdir(project_root)
    
    # Server configuration
    config = {
        "app": "src.api.app:app",
        "host": args.host,
        "port": args.port,
        "log_level": args.log_level,
        "access_log": True,
    }
    
    if args.reload:
        print("🔄 Development mode: Auto-reload enabled")
        config["reload"] = True
        config["reload_dirs"] = [str(project_root / "src")]
    else:
        print("🏭 Production mode")
        config["workers"] = args.workers
    
    try:
        uvicorn.run(**config)
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Server failed to start: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()