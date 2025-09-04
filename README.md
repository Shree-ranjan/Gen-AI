# GenAI Project

A comprehensive Generative AI toolkit supporting text, image, audio generation, and chat interfaces with multiple AI providers.

![GenAI Project](https://img.shields.io/badge/GenAI-v1.0.0-blue)
![Python](https://img.shields.io/badge/Python-3.8+-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-orange)

## 📸 User Interface Screenshots

> **🚧 Screenshots Coming Soon**: The images below are placeholders. To see the actual interfaces, start the applications and visit the URLs provided.

### 🏠 Main Dashboard
The home page provides an overview of all available features and quick access to different AI capabilities.

**Live Demo**: [http://localhost:8501](http://localhost:8501) (when Streamlit is running)  
![Home Dashboard](https://via.placeholder.com/800x400/2196F3/FFFFFF?text=GenAI+Home+Dashboard)  
*Main dashboard showing project overview, features, and quick stats*

### 📝 Text Generation Interface
Generate text using multiple AI providers with customizable parameters and templates.

**Live Demo**: Navigate to "📝 Text Generation" in the sidebar  
![Text Generation](https://via.placeholder.com/800x400/4CAF50/FFFFFF?text=Text+Generation+Interface)  
*Text generation interface with provider selection and template options*

### 🎨 Image Generation Studio
Create images using DALL-E, Stable Diffusion, and other AI models with prompt enhancement.

**Live Demo**: Navigate to "🎨 Image Generation" in the sidebar  
![Image Generation](https://via.placeholder.com/800x400/FF9800/FFFFFF?text=Image+Generation+Studio)  
*Image generation interface with style controls and prompt enhancement*

### 💬 Chat Interface
Interactive chat with AI assistants featuring session management and personality templates.

**Live Demo**: Navigate to "💬 Chat Interface" in the sidebar  
![Chat Interface](https://via.placeholder.com/800x400/9C27B0/FFFFFF?text=Chat+Interface)  
*Chat interface with conversation history and model selection*

### 🔊 Audio Processing Tools
Text-to-speech and speech-to-text capabilities with multiple voice options.

**Live Demo**: Navigate to "🔊 Audio Processing" in the sidebar  
![Audio Processing](https://via.placeholder.com/800x400/F44336/FFFFFF?text=Audio+Processing+Tools)  
*Audio processing interface for TTS and STT operations*

### 🔧 Model Management Dashboard
Monitor model performance, usage statistics, and system health.

**Live Demo**: Navigate to "🔧 Model Management" in the sidebar  
![Model Management](https://via.placeholder.com/800x400/607D8B/FFFFFF?text=Model+Management+Dashboard)  
*Model management dashboard with performance metrics and statistics*

### 🌐 API Documentation
Comprehensive API documentation with interactive testing capabilities.

**Live Demo**: [http://localhost:8000/docs](http://localhost:8000/docs) (when API server is running)  
![API Documentation](https://via.placeholder.com/800x400/795548/FFFFFF?text=API+Documentation)  
*FastAPI auto-generated documentation interface*

## 🌟 Features

### 📝 Text Generation
- **Multi-provider support**: OpenAI GPT, Anthropic Claude, Google Gemini
- **Template system**: Pre-built templates for common tasks
- **Streaming & batch generation**: Real-time streaming and bulk processing
- **Custom prompts**: Flexible prompt engineering capabilities

### 🎨 Image Generation
- **Multiple models**: DALL-E, Stable Diffusion, and more
- **Prompt enhancement**: Automatic prompt optimization
- **Style controls**: Various artistic styles and quality settings
- **Batch processing**: Generate multiple images simultaneously

### 💬 Chat Interface
- **Conversational AI**: Context-aware chat with memory
- **Session management**: Persistent conversation history
- **Personality templates**: Pre-configured assistant personalities
- **Multi-turn conversations**: Natural dialogue flow

### 🔊 Audio Processing
- **Text-to-Speech**: Multiple voices and languages
- **Speech-to-Text**: Transcription with Whisper
- **Audio manipulation**: Format conversion, effects, editing
- **Real-time processing**: Live audio streaming support

### 🌐 Web Interfaces
- **FastAPI REST API**: Production-ready API server
- **Streamlit Web App**: Interactive web interface
- **Jupyter Notebooks**: Example tutorials and experiments
- **API Documentation**: Auto-generated OpenAPI docs

### 🔧 Advanced Features
- **Model management**: Performance tracking and optimization
- **Caching system**: Intelligent response caching
- **File management**: Organized output and asset management
- **Background tasks**: Scheduled operations and monitoring

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- Git (for cloning)
- API keys for desired providers (OpenAI, Anthropic, etc.)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Shree-ranjan/Gen-AI.git
   cd Gen-AI
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API keys**
   Create a `.env` file in the project root:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ANTHROPIC_API_KEY=your_anthropic_key_here
   GOOGLE_API_KEY=your_google_key_here
   HUGGINGFACE_TOKEN=your_huggingface_token_here
   REPLICATE_API_TOKEN=your_replicate_token_here
   ```

4. **Verify setup**
   ```bash
   python scripts/check_config.py
   ```

### First Run

1. **Explore without API keys**
   ```bash
   python examples/offline_demo.py
   ```

2. **Run the basic demo**
   ```bash
   python examples/simple_demo.py
   ```

3. **Start the API server**
   ```bash
   python -m uvicorn src.api.app:app --host localhost --port 8000
   ```
   Then visit: http://localhost:8000/docs

4. **Launch the web interface**
   ```bash
   python -m streamlit run examples/streamlit_app.py
   ```
   Visit: http://localhost:8501

   > **📸 UI Screenshots**: To add your own screenshots, capture images of each interface and save them in the `images/ui/` directory with the filenames referenced in this README.

## 📖 Usage Examples

### Text Generation
```python
from src.text_generation import TextGenerator

# Initialize generator
generator = TextGenerator(provider="openai")

# Generate text
response = generator.generate(
    prompt="Write a creative story about AI and art",
    max_tokens=500,
    temperature=0.8
)

print(response)
```

### Image Generation
```python
from src.image_generation import ImageGenerator

# Initialize generator
generator = ImageGenerator(provider="openai")

# Generate images
images = generator.generate(
    prompt="A futuristic cityscape at sunset",
    width=1024,
    height=1024,
    num_images=2
)

# Save images
saved_paths = generator.save_images(images, "outputs/images")
```

### Chat Interface
```python
from src.chat import ChatBot

# Create chatbot
bot = ChatBot(personality="helpful", provider="openai")

# Have a conversation
response1 = bot.ask("What is machine learning?")
response2 = bot.ask("Can you give me an example?")

print(response1)
print(response2)
```

### Audio Processing
```python
from src.audio import AudioGenerator

# Initialize generator
generator = AudioGenerator()

# Text to speech
audio_bytes = generator.text_to_speech(
    text="Hello, welcome to GenAI Project!",
    voice="alloy",
    speed=1.0
)

# Save audio file
with open("welcome.mp3", "wb") as f:
    f.write(audio_bytes)
```

## 🏗️ Project Structure

```
GenAI Project/
├── src/                          # Source code
│   ├── text_generation/          # Text generation modules
│   ├── image_generation/         # Image generation modules
│   ├── chat/                     # Chat interface modules
│   ├── audio/                    # Audio processing modules
│   ├── utils/                    # Utilities and helpers
│   └── api/                      # FastAPI application
├── examples/                     # Example scripts and demos
│   ├── simple_demo.py           # Basic functionality demo
│   ├── offline_demo.py          # Offline exploration
│   └── streamlit_app.py         # Web interface
├── scripts/                      # Utility scripts
│   ├── start_api.py             # API server launcher
│   └── check_config.py          # Configuration validator
├── config/                       # Configuration files
│   └── config.py                # Settings management
├── images/                       # UI screenshots and documentation images
│   └── ui/                      # Streamlit interface screenshots
├── data/                        # Data storage
├── outputs/                     # Generated files
├── models/                      # Model cache
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## 🔧 Configuration

### Environment Variables
Set these in your `.env` file:

```env
# OpenAI (required for GPT, DALL-E, Whisper)
OPENAI_API_KEY=sk-...

# Anthropic (required for Claude)
ANTHROPIC_API_KEY=sk-ant-...

# Google (required for Gemini)
GOOGLE_API_KEY=AI...

# Hugging Face (optional, for open-source models)
HUGGINGFACE_TOKEN=hf_...

# Replicate (optional, for additional models)
REPLICATE_API_TOKEN=r8_...
```

### Directories
The following directories will be created automatically:
- `data/`: Input data and assets
- `outputs/`: Generated content (images, audio, text)
- `models/`: Model cache and performance data

## 🌐 API Endpoints

When the API server is running, these endpoints are available:

### Health & Info
- `GET /health` - Health check
- `GET /` - API information
- `GET /models` - Available models
- `GET /models/stats` - Performance statistics

### Text Generation
- `POST /generate/text` - Generate text
- `GET /templates/text` - Available templates

### Image Generation
- `POST /generate/image` - Generate images

### Chat
- `POST /chat` - Send chat message

### Audio
- `POST /audio/tts` - Text-to-speech
- `POST /audio/stt` - Speech-to-text

### Documentation
- `/docs` - Interactive API documentation
- `/redoc` - Alternative documentation format

## 🛠️ Troubleshooting

### Common Issues

1. **API Quota Exceeded**
   ```
   Error: You exceeded your current quota
   ```
   **Solution**: Add billing to your OpenAI account or try alternative providers

2. **Import Errors**
   ```
   ModuleNotFoundError: No module named 'src'
   ```
   **Solution**: Run scripts from the project root directory

3. **FFmpeg Warning**
   ```
   RuntimeWarning: Couldn't find ffmpeg
   ```
   **Solution**: Install FFmpeg for full audio support (optional)

4. **Missing Dependencies**
   ```
   ModuleNotFoundError: No module named 'fastapi'
   ```
   **Solution**: Install requirements: `pip install -r requirements.txt`

### Debugging Steps

1. **Check configuration**
   ```bash
   python scripts/check_config.py
   ```

2. **Verify API keys**
   ```bash
   python -c "from config.config import validate_api_keys; print(validate_api_keys())"
   ```

3. **Test individual modules**
   ```bash
   python -c "from src.text_generation import TextGenerator; print('Text generation OK')"
   ```

4. **Run in debug mode**
   ```bash
   python examples/simple_demo.py
   ```

### Getting Help

- Check the API documentation at `/docs` when the server is running
- Run the offline demo to explore features without API calls
- Verify your setup with the configuration checker

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

### Development Setup
```bash
# Clone your fork
git clone https://github.com/Shree-ranjan/Gen-AI.git
cd Gen-AI

# Install development dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt  # if available

# Run tests
python -m pytest tests/  # if tests exist
```

### Adding UI Screenshots
To update the UI screenshots in this README:

1. **Start the applications**:
   ```bash
   # Start Streamlit app
   python -m streamlit run examples/streamlit_app.py
   
   # Start API server (for API docs)
   python -m uvicorn src.api.app:app --host localhost --port 8000
   ```

2. **Capture screenshots**:
   - Visit each interface section in Streamlit
   - Take screenshots of the main content areas
   - Save as PNG files in `images/ui/` directory
   - Use the exact filenames referenced in the README

3. **See the guide**: Check `images/ui/README_SCREENSHOTS.txt` for detailed instructions

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- OpenAI for GPT, DALL-E, and Whisper APIs
- Anthropic for Claude API
- Google for Gemini API
- Hugging Face for open-source model infrastructure
- FastAPI and Streamlit communities

## 📚 Additional Resources

- [OpenAI API Documentation](https://platform.openai.com/docs)
- [Anthropic Claude API](https://docs.anthropic.com/)
- [Google AI API](https://ai.google.dev/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

**Happy coding with GenAI! 🚀**