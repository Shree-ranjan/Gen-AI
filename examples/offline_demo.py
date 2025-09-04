"""
Offline GenAI Demo Script
Demonstrates the GenAI Project structure and capabilities without requiring API keys
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path('.').resolve()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.text_generation import COMMON_TEMPLATES
from src.image_generation import ImagePromptEnhancer
from src.utils import model_manager
from config.config import settings

def print_banner():
    """Print welcome banner"""
    banner = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║                    GenAI Project Offline Demo                 ║
    ║              Explore Features Without API Keys                ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def demo_project_structure():
    """Show project structure and capabilities"""
    print("\n" + "="*60)
    print("📁 PROJECT STRUCTURE")
    print("="*60)
    
    structure = {
        "📂 src/": {
            "text_generation/": "GPT, Claude, Gemini text generation",
            "image_generation/": "DALL-E, Stable Diffusion image creation",
            "chat/": "Conversational AI with memory",
            "audio/": "Text-to-speech, speech-to-text",
            "utils/": "Model management, caching, utilities",
            "api/": "FastAPI web service"
        },
        "📂 examples/": {
            "simple_demo.py": "Basic functionality demonstration",
            "streamlit_app.py": "Web UI application",
            "jupyter_notebooks/": "Interactive notebooks"
        },
        "📂 config/": {
            "config.py": "Centralized configuration management"
        },
        "📂 scripts/": {
            "start_api.py": "API server launcher",
            "check_config.py": "Setup validation"
        }
    }
    
    for main_dir, contents in structure.items():
        print(f"\n{main_dir}")
        if isinstance(contents, dict):
            for subdir, description in contents.items():
                print(f"  ├── {subdir:<20} {description}")
        else:
            print(f"  └── {contents}")

def demo_templates():
    """Show available text generation templates"""
    print("\n" + "="*60)
    print("📝 TEXT GENERATION TEMPLATES")
    print("="*60)
    
    print(f"Available templates: {len(COMMON_TEMPLATES)}")
    
    for i, (name, template) in enumerate(COMMON_TEMPLATES.items(), 1):
        print(f"\n{i}. 📋 {name.title().replace('_', ' ')}")
        print(f"   Template: {template.template[:100]}...")
        print(f"   Variables: {', '.join(template.variables)}")
        
        # Show example usage
        if name == "code_explanation":
            example_vars = {
                "code": "def hello(): return 'Hello, World!'",
                "language": "Python"
            }
            example_prompt = template.format(**example_vars)
            print(f"   Example: {example_prompt[:80]}...")

def demo_prompt_enhancement():
    """Show prompt enhancement capabilities"""
    print("\n" + "="*60)
    print("✨ PROMPT ENHANCEMENT")
    print("="*60)
    
    enhancer = ImagePromptEnhancer()
    
    base_prompts = [
        "A cat sitting on a windowsill",
        "A futuristic city at sunset",
        "A peaceful forest scene"
    ]
    
    styles = ["photorealistic", "artistic", "anime", "oil_painting", "digital_art"]
    
    print("🎨 Style Enhancement Examples:")
    
    for prompt in base_prompts:
        print(f"\n📝 Base prompt: {prompt}")
        
        for style in styles[:3]:  # Show first 3 styles
            enhanced = enhancer.enhance_prompt(
                base_prompt=prompt,
                style=style,
                quality_boost=True
            )
            print(f"   {style:>12}: {enhanced}")

def demo_model_registry():
    """Show registered models and capabilities"""
    print("\n" + "="*60)
    print("🔧 MODEL REGISTRY")
    print("="*60)
    
    print("📊 Registered Models:")
    for model_id, info in model_manager.model_registry.items():
        capabilities = ", ".join(info["capabilities"])
        print(f"   🔹 {model_id:<20} {info['provider']:<12} ({capabilities})")
    
    print("\n📝 Text Generation Models:")
    text_models = model_manager.get_models_by_capability("text")
    for model in text_models:
        print(f"   📄 {model['model_id']}")
    
    print("\n🖼️ Image Generation Models:")
    image_models = model_manager.get_models_by_capability("image")
    for model in image_models:
        print(f"   🎨 {model['model_id']}")

def demo_configuration():
    """Show configuration capabilities"""
    print("\n" + "="*60)
    print("⚙️ CONFIGURATION MANAGEMENT")
    print("="*60)
    
    print(f"📂 Project directory: {project_root}")
    print(f"💾 Data directory: {settings.DATA_DIR}")
    print(f"📁 Outputs directory: {settings.OUTPUTS_DIR}")
    print(f"🗂️ Models directory: {settings.MODELS_DIR}")
    
    print("\n🔑 API Configuration:")
    api_keys = [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY", 
        "GOOGLE_API_KEY",
        "HUGGINGFACE_TOKEN",
        "REPLICATE_API_TOKEN"
    ]
    
    for key in api_keys:
        value = getattr(settings, key, None)
        status = "✅ Set" if value else "❌ Not set"
        print(f"   {key:<20} {status}")

def demo_features():
    """Showcase main features"""
    print("\n" + "="*60)
    print("🌟 MAIN FEATURES")
    print("="*60)
    
    features = {
        "📝 Text Generation": [
            "Multi-provider support (OpenAI, Anthropic, Google)",
            "Template-based generation with variables",
            "Streaming and batch generation",
            "Custom prompts and fine-tuning support"
        ],
        "🎨 Image Generation": [
            "DALL-E, Stable Diffusion, and more",
            "Prompt enhancement and optimization", 
            "Multiple image sizes and styles",
            "Negative prompts and advanced controls"
        ],
        "💬 Chat Interface": [
            "Conversational AI with memory",
            "Session management and persistence",
            "Multiple personality templates",
            "Context-aware responses"
        ],
        "🔊 Audio Processing": [
            "Text-to-speech with multiple voices",
            "Speech-to-text transcription",
            "Audio format conversion",
            "Audio effects and manipulation"
        ],
        "🌐 Web Interface": [
            "FastAPI REST API",
            "Streamlit web application",
            "Jupyter notebook examples",
            "Interactive documentation"
        ],
        "🔧 Utilities": [
            "Model performance tracking",
            "Automatic caching and optimization",
            "File management and organization",
            "Background task scheduling"
        ]
    }
    
    for category, items in features.items():
        print(f"\n{category}")
        for item in items:
            print(f"  ✨ {item}")

def demo_usage_examples():
    """Show code usage examples"""
    print("\n" + "="*60)
    print("💻 USAGE EXAMPLES")
    print("="*60)
    
    examples = [
        {
            "title": "Text Generation",
            "code": '''from src.text_generation import TextGenerator

generator = TextGenerator(provider="openai")
response = generator.generate(
    prompt="Write a haiku about AI",
    max_tokens=100,
    temperature=0.7
)'''
        },
        {
            "title": "Image Generation",
            "code": '''from src.image_generation import ImageGenerator

generator = ImageGenerator(provider="openai")
images = generator.generate(
    prompt="A futuristic robot in a garden",
    width=1024,
    height=1024
)'''
        },
        {
            "title": "Chat Interface",
            "code": '''from src.chat import ChatBot

bot = ChatBot(personality="helpful")
response = bot.ask("What is machine learning?")'''
        },
        {
            "title": "Audio Processing",
            "code": '''from src.audio import AudioGenerator

generator = AudioGenerator()
audio = generator.text_to_speech(
    text="Hello, world!",
    voice="alloy"
)'''
        }
    ]
    
    for example in examples:
        print(f"\n📝 {example['title']}:")
        print("```python")
        print(example['code'])
        print("```")

def main():
    """Main demo function"""
    print_banner()
    
    # Run offline demos
    demo_project_structure()
    demo_templates()
    demo_prompt_enhancement()
    demo_model_registry()
    demo_configuration()
    demo_features()
    demo_usage_examples()
    
    # Final instructions
    print("\n" + "="*60)
    print("🚀 GETTING STARTED")
    print("="*60)
    print("\n📋 Next Steps:")
    print("   1. 🔑 Configure API keys in .env file")
    print("   2. 🏃 Run: python examples/simple_demo.py")
    print("   3. 🌐 Start API: python scripts/start_api.py")
    print("   4. 🎨 Launch Web UI: streamlit run examples/streamlit_app.py")
    print("   5. 📓 Explore Jupyter notebooks")
    
    print("\n📖 Documentation:")
    print("   • API docs: http://localhost:8000/docs (when API is running)")
    print("   • Example notebooks in /notebooks directory")
    print("   • Configuration guide in README.md")
    
    print("\n🆘 Troubleshooting:")
    print("   • Run: python scripts/check_config.py")
    print("   • Check API key configuration")
    print("   • Verify dependencies are installed")
    
    print(f"\n📂 Project files are saved in: {settings.OUTPUTS_DIR}")
    print("🎉 Happy coding with GenAI!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Demo interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        print("Please check your setup and try again.")