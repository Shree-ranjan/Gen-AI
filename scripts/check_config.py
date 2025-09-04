"""
Configuration Checker Script
Validates project configuration and API keys
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import settings, validate_api_keys, MODEL_CONFIGS

def check_environment():
    """Check environment setup"""
    print("🔍 Checking Environment Setup...")
    
    # Python version
    python_version = sys.version_info
    print(f"🐍 Python Version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version < (3, 8):
        print("⚠️  Warning: Python 3.8+ recommended")
    else:
        print("✅ Python version OK")
    
    # Project structure
    required_dirs = [
        settings.DATA_DIR,
        settings.MODELS_DIR,
        settings.OUTPUTS_DIR
    ]
    
    print("\n📁 Checking Directory Structure...")
    for directory in required_dirs:
        if directory.exists():
            print(f"✅ {directory.name}: {directory}")
        else:
            print(f"📁 Creating {directory.name}: {directory}")
            directory.mkdir(parents=True, exist_ok=True)

def check_api_keys():
    """Check API key configuration"""
    print("\n🔑 Checking API Keys...")
    
    api_keys = {
        "OpenAI": settings.OPENAI_API_KEY,
        "Anthropic": settings.ANTHROPIC_API_KEY,
        "Google": settings.GOOGLE_API_KEY,
        "Replicate": settings.REPLICATE_API_TOKEN,
        "Hugging Face": settings.HUGGINGFACE_TOKEN
    }
    
    configured_keys = 0
    for provider, key in api_keys.items():
        if key and key != "":
            print(f"✅ {provider}: Configured")
            configured_keys += 1
        else:
            print(f"❌ {provider}: Not configured")
    
    print(f"\n📊 API Keys Summary: {configured_keys}/{len(api_keys)} configured")
    
    if configured_keys == 0:
        print("⚠️  No API keys configured - functionality will be limited")
        print("💡 Configure keys in .env file for full functionality")
    elif configured_keys < len(api_keys):
        print("ℹ️  Some providers not configured - features may be limited")
    else:
        print("🎉 All API keys configured!")
    
    return configured_keys > 0

def check_dependencies():
    """Check required dependencies"""
    print("\n📦 Checking Dependencies...")
    
    required_packages = [
        "openai",
        "anthropic", 
        "google-generativeai",
        "transformers",
        "torch",
        "diffusers",
        "fastapi",
        "streamlit",
        "PIL",
        "numpy",
        "requests"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            # Handle special cases for package imports
            if package == "google-generativeai":
                import google.generativeai
            else:
                __import__(package.replace("-", "_"))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("💡 Install with: pip install -r requirements.txt")
        return False
    else:
        print("\n🎉 All dependencies installed!")
        return True

def check_models():
    """Check model configuration"""
    print("\n🤖 Checking Model Configuration...")
    
    total_models = 0
    for provider, config in MODEL_CONFIGS.items():
        provider_models = 0
        for model_type, models in config.items():
            provider_models += len(models)
        
        print(f"📋 {provider.title()}: {provider_models} models")
        total_models += provider_models
    
    print(f"\n📊 Total configured models: {total_models}")

def check_settings():
    """Check application settings"""
    print("\n⚙️  Checking Application Settings...")
    
    settings_to_check = [
        ("Max Tokens", settings.MAX_TOKENS),
        ("Temperature", settings.TEMPERATURE),
        ("Top P", settings.TOP_P),
        ("Image Width", settings.IMAGE_WIDTH),
        ("Image Height", settings.IMAGE_HEIGHT),
        ("Debug Mode", settings.DEBUG_MODE),
        ("API Host", settings.API_HOST),
        ("API Port", settings.API_PORT)
    ]
    
    for setting_name, value in settings_to_check:
        print(f"🔧 {setting_name}: {value}")

def run_quick_test():
    """Run a quick functionality test"""
    print("\n🧪 Running Quick Functionality Test...")
    
    try:
        # Test configuration import
        from config.config import settings
        print("✅ Configuration module")
        
        # Test text generation import
        from src.text_generation import TextGenerator
        print("✅ Text generation module")
        
        # Test image generation import
        from src.image_generation import ImageGenerator
        print("✅ Image generation module")
        
        # Test chat import
        from src.chat import ChatInterface
        print("✅ Chat interface module")
        
        # Test utils import
        from src.utils import model_manager
        print("✅ Utilities module")
        
        print("\n🎉 All modules imported successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Module import failed: {e}")
        return False

def main():
    """Main configuration check function"""
    print("🔍 GenAI Project Configuration Checker")
    print("=" * 50)
    
    # Run all checks
    checks = [
        ("Environment", check_environment),
        ("Dependencies", check_dependencies),
        ("API Keys", check_api_keys),
        ("Models", check_models),
        ("Settings", check_settings),
        ("Quick Test", run_quick_test)
    ]
    
    passed_checks = 0
    total_checks = len(checks)
    
    for check_name, check_func in checks:
        try:
            result = check_func()
            if result is not False:  # None or True counts as pass
                passed_checks += 1
        except Exception as e:
            print(f"❌ {check_name} check failed: {e}")
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 CONFIGURATION SUMMARY")
    print("=" * 50)
    print(f"✅ Passed: {passed_checks}/{total_checks} checks")
    
    if passed_checks == total_checks:
        print("🎉 Configuration is complete and ready!")
        print("\n🚀 Next steps:")
        print("   1. Run demo: python examples/simple_demo.py")
        print("   2. Start API: python scripts/start_api.py")
        print("   3. Launch web UI: streamlit run examples/streamlit_app.py")
    elif passed_checks >= total_checks - 1:
        print("⚠️  Configuration mostly complete with minor issues")
        print("💡 Review warnings above and install missing components")
    else:
        print("❌ Configuration needs attention")
        print("💡 Please address the issues above before proceeding")
    
    return passed_checks == total_checks

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)