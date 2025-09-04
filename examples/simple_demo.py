"""
Simple GenAI Demo Script
A command-line demonstration of the GenAI Project capabilities
"""

import sys
import asyncio
from pathlib import Path

# Add project root to path
project_root = Path('.').resolve()  # Current directory when run from project root
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.text_generation import TextGenerator, COMMON_TEMPLATES
from src.image_generation import ImageGenerator, ImagePromptEnhancer
from src.chat import ChatBot
from src.utils import model_manager
from config.config import settings, validate_api_keys

def print_banner():
    """Print welcome banner"""
    banner = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║                        GenAI Project Demo                     ║
    ║              Comprehensive Generative AI Toolkit             ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def check_setup():
    """Check if the setup is complete"""
    print("\n🔍 Checking Setup...")
    
    # Check API keys
    if validate_api_keys():
        print("✅ API keys configured")
    else:
        print("⚠️  Some API keys missing - some features may not work")
    
    # Check directories
    if settings.DATA_DIR.exists():
        print("✅ Data directory exists")
    else:
        print("📁 Creating data directory...")
        settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"📂 Project directory: {project_root}")
    print(f"💾 Data directory: {settings.DATA_DIR}")

def demo_text_generation():
    """Demonstrate text generation capabilities"""
    print("\n" + "="*60)
    print("📝 TEXT GENERATION DEMO")
    print("="*60)
    
    try:
        # Initialize generator
        print("Initializing text generator...")
        generator = TextGenerator(provider="openai")
        
        # Simple generation
        prompt = "Write a creative short story about an AI that discovers art"
        print(f"\n💡 Prompt: {prompt}")
        print("\n🤖 Generating...")
        
        response = generator.generate(
            prompt=prompt,
            max_tokens=200,
            temperature=0.8
        )
        
        print(f"\n📖 Generated Story:\n{response}")
        
        # Template example
        print("\n" + "-"*40)
        print("📋 Template Example")
        print("-"*40)
        
        # Code explanation template
        code = "def quicksort(arr): return arr if len(arr) <= 1 else quicksort([x for x in arr[1:] if x < arr[0]]) + [arr[0]] + quicksort([x for x in arr[1:] if x >= arr[0]])"
        
        template = COMMON_TEMPLATES["code_explanation"]
        explanation_prompt = template.format(code=code, language="Python")
        
        explanation = generator.generate(
            prompt=explanation_prompt,
            max_tokens=150
        )
        
        print(f"🐍 Code: {code}")
        print(f"\n📚 Explanation: {explanation}")
        
    except Exception as e:
        error_msg = str(e)
        if "quota" in error_msg.lower() or "billing" in error_msg.lower():
            print("❌ Text generation failed: OpenAI API quota exceeded")
            print("💡 Suggestion: Either add billing to your OpenAI account or try a different provider")
            print("   You can use 'anthropic' or 'google' providers if you have API keys for them")
            print("   Example: generator = TextGenerator(provider='anthropic')")
        else:
            print(f"❌ Text generation failed: {e}")

def demo_image_generation():
    """Demonstrate image generation capabilities"""
    print("\n" + "="*60)
    print("🎨 IMAGE GENERATION DEMO")
    print("="*60)
    
    try:
        # Initialize generator and enhancer
        print("Initializing image generator...")
        generator = ImageGenerator(provider="openai")
        enhancer = ImagePromptEnhancer()
        
        # Create enhanced prompt
        base_prompt = "A majestic dragon flying over a crystal castle"
        enhanced_prompt = enhancer.enhance_prompt(
            base_prompt=base_prompt,
            style="digital_art",
            quality_boost=True
        )
        
        print(f"🎭 Original prompt: {base_prompt}")
        print(f"✨ Enhanced prompt: {enhanced_prompt}")
        print("\n🖼️ Generating image...")
        
        # Generate image
        images = generator.generate(
            prompt=enhanced_prompt,
            num_images=1,
            width=1024,
            height=1024
        )
        
        # Save images
        output_dir = settings.OUTPUTS_DIR / "images"
        saved_paths = generator.save_images(
            images=images,
            output_dir=output_dir,
            prefix="demo_dragon"
        )
        
        print(f"🎉 Generated {len(images)} image(s)")
        for path in saved_paths:
            print(f"   💾 Saved: {path}")
        
    except Exception as e:
        error_msg = str(e)
        if "quota" in error_msg.lower() or "billing" in error_msg.lower():
            print("❌ Image generation failed: OpenAI API quota exceeded or billing limit reached")
            print("💡 Suggestions:")
            print("   1. Add billing/credits to your OpenAI account")
            print("   2. Try alternative providers like 'huggingface' or 'replicate'")
            print("   3. Use free/local models with Hugging Face Diffusers")
            print("   Example: generator = ImageGenerator(provider='huggingface')")
        else:
            print(f"❌ Image generation failed: {e}")
            print("This might be due to missing OpenAI API key or credits")

def demo_chat_interface():
    """Demonstrate chat capabilities"""
    print("\n" + "="*60)
    print("💬 CHAT INTERFACE DEMO")
    print("="*60)
    
    try:
        # Create a friendly chatbot
        print("Creating chatbot...")
        bot = ChatBot(personality="creative", provider="openai")
        
        # Simulate conversation
        conversation = [
            "Hello! Can you help me brainstorm ideas for a sci-fi novel?",
            "I want it to be about AI and humanity. What's a unique angle?",
            "That's interesting! What about the main character?",
            "Great ideas! Can you suggest a compelling opening scene?"
        ]
        
        print("\n🎭 Starting conversation with creative AI assistant...")
        
        for i, message in enumerate(conversation, 1):
            print(f"\n👤 User: {message}")
            
            try:
                response = bot.ask(message)
                print(f"🤖 Bot: {response}")
                
                if i < len(conversation):
                    print("   " + "-"*50)
                    
            except Exception as e:
                print(f"❌ Chat response failed: {e}")
                break
        
        print("\n✅ Conversation completed!")
        
    except Exception as e:
        print(f"❌ Chat demo failed: {e}")

def demo_model_management():
    """Demonstrate model management features"""
    print("\n" + "="*60)
    print("🔧 MODEL MANAGEMENT DEMO")
    print("="*60)
    
    # Show registered models
    print("📊 Registered Models:")
    for model_id, info in model_manager.model_registry.items():
        capabilities = ", ".join(info["capabilities"])
        print(f"   🔹 {model_id}: {info['provider']} ({capabilities})")
    
    # Show models by capability
    print("\n📝 Text Generation Models:")
    text_models = model_manager.get_models_by_capability("text")
    for model in text_models:
        print(f"   📄 {model['model_id']}")
    
    print("\n🖼️ Image Generation Models:")
    image_models = model_manager.get_models_by_capability("image")
    for model in image_models:
        print(f"   🎨 {model['model_id']}")
    
    # Performance stats
    print("\n📈 Performance Statistics:")
    stats = model_manager.get_performance_stats()
    if "error" not in stats:
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"   📊 {key}: {value:.2f}")
            else:
                print(f"   📊 {key}: {value}")
    else:
        print("   ℹ️ No usage data available yet")

def demo_advanced_features():
    """Demonstrate advanced features"""
    print("\n" + "="*60)
    print("🚀 ADVANCED FEATURES DEMO")
    print("="*60)
    
    try:
        generator = TextGenerator(provider="openai")
        
        # Batch generation
        print("📚 Batch Generation Example:")
        prompts = [
            "Write a haiku about technology",
            "Create a tagline for an eco-friendly startup",
            "Suggest a name for a space exploration company"
        ]
        
        print(f"   Processing {len(prompts)} prompts in batch...")
        results = generator.generate_batch(
            prompts=prompts,
            max_tokens=50,
            temperature=0.7
        )
        
        for prompt, result in zip(prompts, results):
            print(f"\n   💡 {prompt}")
            print(f"   🎯 {result.strip()}")
        
        # Model switching
        print(f"\n🔄 Model Switching:")
        current_model = generator.model
        print(f"   Current model: {current_model}")
        
        available_models = generator.get_available_models()
        print(f"   Available models: {', '.join(available_models[:3])}...")
        
    except Exception as e:
        print(f"❌ Advanced features demo failed: {e}")

async def main():
    """Main demo function"""
    print_banner()
    
    # Setup check
    check_setup()
    
    # Run demos
    demo_text_generation()
    demo_image_generation()
    demo_chat_interface()
    demo_model_management()
    demo_advanced_features()
    
    # Final summary
    print("\n" + "="*60)
    print("🎉 DEMO COMPLETED!")
    print("="*60)
    print("\n📖 What's Next?")
    print("   1. 🔑 Set up your API keys in .env file")
    print("   2. 📓 Explore Jupyter notebooks in /notebooks")
    print("   3. 🌐 Try the web API: python -m src.api")
    print("   4. 📚 Check out /examples for more code samples")
    print("   5. 📖 Read the documentation for detailed guides")
    
    print(f"\n📂 Generated files are saved in: {settings.OUTPUTS_DIR}")
    print("🚀 Happy coding with GenAI!")

if __name__ == "__main__":
    # Handle both sync and async execution
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n👋 Demo interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        print("Please check your configuration and try again.")