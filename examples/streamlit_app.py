"""
Streamlit Web Interface for GenAI Project
A user-friendly web interface for interacting with various AI capabilities
"""

import streamlit as st
import asyncio
import sys
from pathlib import Path
import time
from datetime import datetime
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.text_generation import TextGenerator, COMMON_TEMPLATES
from src.image_generation import ImageGenerator, ImagePromptEnhancer
from src.chat import ChatInterface
from src.audio import AudioGenerator
from config.config import settings, validate_api_keys

# Page configuration
st.set_page_config(
    page_title="GenAI Project",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2E7D32;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #E3F2FD;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1E88E5;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #E8F5E8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2E7D32;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #FFEBEE;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #C62828;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'generators' not in st.session_state:
    st.session_state.generators = {}
if 'chat_sessions' not in st.session_state:
    st.session_state.chat_sessions = {}
if 'api_keys_valid' not in st.session_state:
    st.session_state.api_keys_valid = None

def check_api_keys():
    """Check if API keys are configured"""
    if st.session_state.api_keys_valid is None:
        st.session_state.api_keys_valid = validate_api_keys()
    return st.session_state.api_keys_valid

def get_generator(gen_type, provider, model=None):
    """Get or create generator instance"""
    key = f"{gen_type}_{provider}_{model or 'default'}"
    
    if key not in st.session_state.generators:
        try:
            if gen_type == "text":
                st.session_state.generators[key] = TextGenerator(provider=provider, model=model)
            elif gen_type == "image":
                st.session_state.generators[key] = ImageGenerator(provider=provider, model=model)
            elif gen_type == "audio":
                st.session_state.generators[key] = AudioGenerator(provider=provider)
        except Exception as e:
            st.error(f"Failed to initialize {gen_type} generator: {e}")
            return None
    
    return st.session_state.generators[key]

def main():
    """Main application function"""
    # Header
    st.markdown('<div class="main-header">🤖 GenAI Project</div>', unsafe_allow_html=True)
    st.markdown('<div style="text-align: center; color: #666; margin-bottom: 2rem;">Comprehensive Generative AI Toolkit</div>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🚀 GenAI Control Panel")
    
    # API Key status
    st.sidebar.markdown("### 🔑 API Status")
    if check_api_keys():
        st.sidebar.markdown('<div class="success-box">✅ API keys configured</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="error-box">⚠️ Some API keys missing</div>', unsafe_allow_html=True)
        st.sidebar.markdown("Please configure your API keys in the `.env` file")
    
    # Navigation
    st.sidebar.markdown("### 📋 Navigation")
    page = st.sidebar.selectbox(
        "Choose a feature:",
        ["🏠 Home", "📝 Text Generation", "🎨 Image Generation", "💬 Chat Interface", "🔊 Audio Processing", "🔧 Model Management"]
    )
    
    # Main content based on selection
    if page == "🏠 Home":
        show_home_page()
    elif page == "📝 Text Generation":
        show_text_generation()
    elif page == "🎨 Image Generation":
        show_image_generation()
    elif page == "💬 Chat Interface":
        show_chat_interface()
    elif page == "🔊 Audio Processing":
        show_audio_processing()
    elif page == "🔧 Model Management":
        show_model_management()

def show_home_page():
    """Show home page with overview"""
    st.markdown("## Welcome to GenAI Project!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🌟 Features")
        st.markdown("""
        - **Text Generation**: Create stories, articles, and more
        - **Image Generation**: AI-powered image creation
        - **Chat Interface**: Conversational AI assistant
        - **Audio Processing**: Text-to-speech and speech-to-text
        - **Model Management**: Track performance and usage
        """)
        
        st.markdown("### 🛠️ Supported Providers")
        st.markdown("""
        - **OpenAI**: GPT models, DALL-E, Whisper
        - **Anthropic**: Claude models
        - **Google**: Gemini models
        - **Hugging Face**: Open-source models
        - **Replicate**: Various AI models
        """)
    
    with col2:
        st.markdown("### 📊 Quick Stats")
        
        # Get some basic stats
        total_files = len(list(settings.OUTPUTS_DIR.rglob("*"))) if settings.OUTPUTS_DIR.exists() else 0
        
        metrics = [
            ("📁 Generated Files", total_files),
            ("🔧 Available Models", len(["GPT-4", "GPT-3.5", "DALL-E 3", "Claude 3"])),
            ("🌐 API Endpoints", 15),
            ("📚 Templates", len(COMMON_TEMPLATES))
        ]
        
        for label, value in metrics:
            st.metric(label, value)
    
    # Quick start guide
    st.markdown("### 🚀 Quick Start")
    st.markdown("""
    1. **Configure API Keys**: Set up your API keys in the `.env` file
    2. **Choose a Feature**: Use the sidebar to navigate to different capabilities
    3. **Experiment**: Try different models and parameters
    4. **Explore**: Check out the examples and notebooks for advanced usage
    """)
    
    # Recent activity (if any)
    if settings.OUTPUTS_DIR.exists():
        recent_files = sorted(
            settings.OUTPUTS_DIR.rglob("*"),
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )[:5]
        
        if recent_files:
            st.markdown("### 📋 Recent Activity")
            for file_path in recent_files:
                if file_path.is_file():
                    mod_time = datetime.fromtimestamp(file_path.stat().st_mtime)
                    st.text(f"📄 {file_path.name} - {mod_time.strftime('%Y-%m-%d %H:%M')}")

def show_text_generation():
    """Show text generation interface"""
    st.markdown("## 📝 Text Generation")
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.markdown("### ⚙️ Settings")
        provider = st.selectbox("Provider", ["openai", "anthropic", "google"], key="text_provider")
        
        models = {
            "openai": ["gpt-4", "gpt-3.5-turbo"],
            "anthropic": ["claude-3-opus-20240229", "claude-3-sonnet-20240229"],
            "google": ["gemini-pro"]
        }
        
        model = st.selectbox("Model", models.get(provider, ["default"]), key="text_model")
        max_tokens = st.slider("Max Tokens", 50, 2000, 500, key="text_max_tokens")
        temperature = st.slider("Temperature", 0.0, 2.0, 0.7, key="text_temperature")
    
    with col1:
        st.markdown("### 💡 Input")
        
        # Template selection
        use_template = st.checkbox("Use Template")
        
        if use_template:
            template_name = st.selectbox("Template", list(COMMON_TEMPLATES.keys()))
            template = COMMON_TEMPLATES[template_name]
            
            st.markdown(f"**Template**: {template.template}")
            st.markdown(f"**Variables needed**: {', '.join(template.variables)}")
            
            # Variable inputs
            variables = {}
            for var in template.variables:
                variables[var] = st.text_input(f"{var.title()}:", key=f"var_{var}")
            
            if st.button("Generate from Template", key="gen_template"):
                if all(variables.values()):
                    try:
                        prompt = template.format(**variables)
                        st.markdown(f"**Generated Prompt**: {prompt}")
                        
                        generator = get_generator("text", provider, model)
                        if generator:
                            with st.spinner("Generating..."):
                                result = generator.generate(
                                    prompt=prompt,
                                    max_tokens=max_tokens,
                                    temperature=temperature
                                )
                            st.markdown("### 🎯 Result")
                            st.markdown(result)
                    except Exception as e:
                        st.error(f"Generation failed: {e}")
                else:
                    st.warning("Please fill all template variables")
        else:
            # Direct prompt input
            prompt = st.text_area("Enter your prompt:", height=150, key="text_prompt")
            
            if st.button("Generate", key="gen_direct") and prompt:
                generator = get_generator("text", provider, model)
                if generator:
                    try:
                        with st.spinner("Generating..."):
                            start_time = time.time()
                            result = generator.generate(
                                prompt=prompt,
                                max_tokens=max_tokens,
                                temperature=temperature
                            )
                            generation_time = time.time() - start_time
                        
                        st.markdown("### 🎯 Result")
                        st.markdown(result)
                        
                        st.markdown(f"*Generated in {generation_time:.2f} seconds*")
                        
                    except Exception as e:
                        st.error(f"Generation failed: {e}")

def show_image_generation():
    """Show image generation interface"""
    st.markdown("## 🎨 Image Generation")
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.markdown("### ⚙️ Settings")
        provider = st.selectbox("Provider", ["openai", "replicate", "huggingface"], key="img_provider")
        
        if provider == "openai":
            model = st.selectbox("Model", ["dall-e-3", "dall-e-2"], key="img_model")
            size = st.selectbox("Size", ["1024x1024", "1024x1792", "1792x1024"], key="img_size")
        else:
            model = "default"
            width = st.slider("Width", 512, 1024, 768, key="img_width")
            height = st.slider("Height", 512, 1024, 768, key="img_height")
            num_inference_steps = st.slider("Inference Steps", 20, 100, 50, key="img_steps")
        
        num_images = st.slider("Number of Images", 1, 4, 1, key="img_count")
    
    with col1:
        st.markdown("### 🎭 Prompt")
        
        # Prompt enhancement
        base_prompt = st.text_area("Describe your image:", height=100, key="img_prompt")
        
        col1a, col1b = st.columns(2)
        with col1a:
            enhance_prompt = st.checkbox("Enhance Prompt")
            if enhance_prompt:
                style = st.selectbox("Style", [
                    "photorealistic", "artistic", "anime", "oil_painting", 
                    "watercolor", "digital_art", "vintage", "minimalist"
                ], key="img_style")
        
        with col1b:
            negative_prompt = st.text_area("Negative Prompt (what to avoid):", height=60, key="img_negative")
        
        if st.button("Generate Images", key="gen_images") and base_prompt:
            generator = get_generator("image", provider, model)
            if generator:
                try:
                    # Enhance prompt if requested
                    if enhance_prompt:
                        enhancer = ImagePromptEnhancer()
                        enhanced_prompt = enhancer.enhance_prompt(
                            base_prompt=base_prompt,
                            style=style,
                            quality_boost=True
                        )
                        st.markdown(f"**Enhanced Prompt**: {enhanced_prompt}")
                        final_prompt = enhanced_prompt
                    else:
                        final_prompt = base_prompt
                    
                    with st.spinner("Generating images..."):
                        start_time = time.time()
                        
                        if provider == "openai":
                            width, height = map(int, size.split('x'))
                        
                        images = generator.generate(
                            prompt=final_prompt,
                            negative_prompt=negative_prompt or None,
                            width=width,
                            height=height,
                            num_images=num_images
                        )
                        generation_time = time.time() - start_time
                    
                    st.markdown("### 🖼️ Generated Images")
                    
                    # Display images
                    if len(images) == 1:
                        st.image(images[0], caption=f"Generated in {generation_time:.2f}s")
                    else:
                        cols = st.columns(min(len(images), 2))
                        for i, img in enumerate(images):
                            with cols[i % 2]:
                                st.image(img, caption=f"Image {i+1}")
                    
                    # Save images
                    output_dir = settings.OUTPUTS_DIR / "images"
                    saved_paths = generator.save_images(
                        images=images,
                        output_dir=output_dir,
                        prefix="streamlit_gen"
                    )
                    
                    st.success(f"✅ Images saved to: {output_dir}")
                    
                except Exception as e:
                    st.error(f"Image generation failed: {e}")

def show_chat_interface():
    """Show chat interface"""
    st.markdown("## 💬 Chat Interface")
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        st.markdown("### ⚙️ Chat Settings")
        provider = st.selectbox("Provider", ["openai", "anthropic"], key="chat_provider")
        
        models = {
            "openai": ["gpt-4", "gpt-3.5-turbo"],
            "anthropic": ["claude-3-opus-20240229", "claude-3-sonnet-20240229"]
        }
        
        model = st.selectbox("Model", models.get(provider, ["default"]), key="chat_model")
        
        # Personality templates
        personality = st.selectbox("Personality", [
            "helpful", "creative", "technical", "friendly"
        ], key="chat_personality")
        
        # Session management
        st.markdown("### 📋 Session")
        if st.button("New Session", key="new_session"):
            if 'current_chat' in st.session_state:
                del st.session_state.current_chat
            st.experimental_rerun()
        
        # Chat history
        if 'chat_history' in st.session_state and st.session_state.chat_history:
            st.markdown("### 📚 History")
            st.text(f"{len(st.session_state.chat_history)} messages")
            if st.button("Clear History", key="clear_history"):
                st.session_state.chat_history = []
                st.experimental_rerun()
    
    with col1:
        st.markdown("### 💭 Conversation")
        
        # Initialize chat if needed
        if 'current_chat' not in st.session_state:
            try:
                st.session_state.current_chat = ChatInterface(
                    provider=provider,
                    model=model
                )
                session_id = st.session_state.current_chat.start_new_session(
                    title=f"Streamlit Chat - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                    template=personality
                )
                st.session_state.chat_history = []
            except Exception as e:
                st.error(f"Failed to initialize chat: {e}")
                return
        
        # Display chat history
        chat_container = st.container()
        
        with chat_container:
            if 'chat_history' in st.session_state:
                for message in st.session_state.chat_history:
                    if message['role'] == 'user':
                        st.markdown(f"**👤 You**: {message['content']}")
                    else:
                        st.markdown(f"**🤖 Assistant**: {message['content']}")
                    st.markdown("---")
        
        # Chat input
        user_input = st.text_input("Type your message:", key="chat_input")
        
        if st.button("Send", key="send_message") and user_input:
            try:
                # Add user message to history
                st.session_state.chat_history.append({
                    'role': 'user',
                    'content': user_input
                })
                
                # Get AI response
                with st.spinner("Thinking..."):
                    response = st.session_state.current_chat.send_message(user_input)
                
                # Add AI response to history
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': response
                })
                
                st.experimental_rerun()
                
            except Exception as e:
                st.error(f"Chat failed: {e}")

def show_audio_processing():
    """Show audio processing interface"""
    st.markdown("## 🔊 Audio Processing")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🗣️ Text-to-Speech")
        
        tts_text = st.text_area("Enter text to convert to speech:", height=100, key="tts_text")
        
        voice = st.selectbox("Voice", [
            "alloy", "echo", "fable", "onyx", "nova", "shimmer"
        ], key="tts_voice")
        
        speed = st.slider("Speed", 0.25, 4.0, 1.0, key="tts_speed")
        
        if st.button("Generate Speech", key="gen_speech") and tts_text:
            try:
                generator = get_generator("audio", "openai")
                if generator:
                    with st.spinner("Generating speech..."):
                        audio_bytes = generator.text_to_speech(
                            text=tts_text,
                            voice=voice,
                            speed=speed,
                            output_format="mp3"
                        )
                    
                    st.audio(audio_bytes, format="audio/mp3")
                    st.success("✅ Speech generated successfully!")
                    
            except Exception as e:
                st.error(f"TTS failed: {e}")
    
    with col2:
        st.markdown("### 👂 Speech-to-Text")
        
        uploaded_file = st.file_uploader(
            "Upload audio file",
            type=['wav', 'mp3', 'flac', 'm4a'],
            key="stt_upload"
        )
        
        language = st.selectbox("Language (optional)", [
            "auto", "en", "es", "fr", "de", "it", "pt", "zh"
        ], key="stt_language")
        
        if uploaded_file is not None:
            st.audio(uploaded_file)
            
            if st.button("Transcribe", key="transcribe"):
                try:
                    generator = get_generator("audio", "openai")
                    if generator:
                        with st.spinner("Transcribing..."):
                            audio_bytes = uploaded_file.read()
                            
                            transcription = generator.speech_to_text(
                                audio_file=audio_bytes,
                                language=language if language != "auto" else None
                            )
                        
                        st.markdown("### 📝 Transcription")
                        st.markdown(transcription)
                        
                except Exception as e:
                    st.error(f"STT failed: {e}")

def show_model_management():
    """Show model management interface"""
    st.markdown("## 🔧 Model Management")
    
    # Import model manager
    from src.utils import model_manager
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Registered Models")
        
        for model_id, info in model_manager.model_registry.items():
            with st.expander(f"{model_id} ({info['provider']})"):
                st.markdown(f"**Capabilities**: {', '.join(info['capabilities'])}")
                st.markdown(f"**Usage Count**: {info['usage_count']}")
                st.markdown(f"**Average Response Time**: {info['average_response_time']:.2f}s")
                st.markdown(f"**Total Tokens**: {info['total_tokens']}")
    
    with col2:
        st.markdown("### 📈 Performance Statistics")
        
        stats = model_manager.get_performance_stats()
        if "error" not in stats:
            metrics = [
                ("Total Requests", stats.get("total_requests", 0)),
                ("Success Rate", f"{stats.get('success_rate', 0):.1f}%"),
                ("Avg Response Time", f"{stats.get('average_response_time', 0):.2f}s"),
                ("Total Tokens", stats.get("total_tokens", 0))
            ]
            
            for label, value in metrics:
                st.metric(label, value)
        else:
            st.info("No usage data available yet")
        
        # Model recommendations
        st.markdown("### 🎯 Recommendations")
        
        text_models = model_manager.get_models_by_capability("text")
        if text_models:
            best_text = model_manager.get_best_model("text", "performance")
            st.markdown(f"**Best Text Model**: {best_text}")
        
        image_models = model_manager.get_models_by_capability("image")
        if image_models:
            best_image = model_manager.get_best_model("image", "performance")
            st.markdown(f"**Best Image Model**: {best_image}")

if __name__ == "__main__":
    main()