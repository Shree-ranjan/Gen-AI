"""
Screenshot Capture Guide for GenAI Project
==========================================

This script helps you capture screenshots for the README documentation.

Instructions:
1. Make sure Streamlit is running: python -m streamlit run examples/streamlit_app.py
2. Make sure API server is running: python -m uvicorn src.api.app:app --host localhost --port 8000
3. Use this guide to navigate and capture screenshots
"""

import webbrowser
import time
from pathlib import Path

# URLs for different interfaces
INTERFACES = {
    "home": {
        "url": "http://localhost:8501",
        "name": "Home Dashboard",
        "filename": "home_dashboard.png",
        "instructions": "Main page with project overview"
    },
    "text": {
        "url": "http://localhost:8501",
        "name": "Text Generation",
        "filename": "text_generation.png", 
        "instructions": "Click '📝 Text Generation' in sidebar"
    },
    "image": {
        "url": "http://localhost:8501",
        "name": "Image Generation",
        "filename": "image_generation.png",
        "instructions": "Click '🎨 Image Generation' in sidebar"
    },
    "chat": {
        "url": "http://localhost:8501",
        "name": "Chat Interface", 
        "filename": "chat_interface.png",
        "instructions": "Click '💬 Chat Interface' in sidebar"
    },
    "audio": {
        "url": "http://localhost:8501",
        "name": "Audio Processing",
        "filename": "audio_processing.png",
        "instructions": "Click '🔊 Audio Processing' in sidebar"
    },
    "models": {
        "url": "http://localhost:8501",
        "name": "Model Management",
        "filename": "model_management.png",
        "instructions": "Click '🔧 Model Management' in sidebar"
    },
    "api": {
        "url": "http://localhost:8000/docs",
        "name": "API Documentation",
        "filename": "api_docs.png",
        "instructions": "API documentation page"
    }
}

def print_instructions():
    """Print step-by-step screenshot instructions"""
    print("📸 GenAI Project Screenshot Capture Guide")
    print("=" * 50)
    print()
    
    print("🔧 Prerequisites:")
    print("1. Start Streamlit: python -m streamlit run examples/streamlit_app.py")
    print("2. Start API server: python -m uvicorn src.api.app:app --host localhost --port 8000")
    print()
    
    print("📷 Screenshots to capture:")
    print()
    
    for i, (key, interface) in enumerate(INTERFACES.items(), 1):
        print(f"{i}. {interface['name']}")
        print(f"   URL: {interface['url']}")
        print(f"   Instructions: {interface['instructions']}")
        print(f"   Save as: images/ui/{interface['filename']}")
        print()
    
    print("💡 Tips:")
    print("- Use full browser window for best results")
    print("- Include sidebar navigation for context")
    print("- Save as PNG format with high quality")
    print("- Recommended resolution: 1920x1080 or similar")
    print("- Remove any personal/sensitive information")
    print()
    
    print("📁 Save all screenshots in: images/ui/")
    print("Once saved, the images will automatically appear in README.md!")

def open_interface(interface_key):
    """Open a specific interface in the browser"""
    if interface_key in INTERFACES:
        interface = INTERFACES[interface_key]
        print(f"Opening {interface['name']}...")
        print(f"Instructions: {interface['instructions']}")
        print(f"Save as: images/ui/{interface['filename']}")
        webbrowser.open(interface['url'])
        return True
    else:
        print(f"Interface '{interface_key}' not found.")
        print(f"Available interfaces: {', '.join(INTERFACES.keys())}")
        return False

def check_screenshots():
    """Check which screenshots have been captured"""
    ui_dir = Path("images/ui")
    print("📊 Screenshot Status:")
    print("-" * 30)
    
    for interface in INTERFACES.values():
        filename = interface['filename']
        filepath = ui_dir / filename
        status = "✅ Captured" if filepath.exists() else "❌ Missing"
        print(f"{interface['name']:<20} {status}")
    print()

if __name__ == "__main__":
    print_instructions()
    print()
    check_screenshots()
    
    print("🚀 Quick Actions:")
    print("- To open all interfaces: python screenshots.py open_all")
    print("- To open specific interface: python screenshots.py open <interface_key>")
    print("- To check status: python screenshots.py check")
    print()
    print("Available interface keys:", ", ".join(INTERFACES.keys()))