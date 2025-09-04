📸 UI Screenshots Guide
======================

This directory contains screenshots of the GenAI Project Streamlit interface.

Required Screenshots:
--------------------

1. home_dashboard.png
   - Navigate to: http://localhost:8501 (Home page)
   - Shows: Main dashboard with project overview and features

2. text_generation.png  
   - Navigate to: Sidebar → "📝 Text Generation"
   - Shows: Text generation interface with provider selection and templates

3. image_generation.png
   - Navigate to: Sidebar → "🎨 Image Generation" 
   - Shows: Image generation interface with style controls

4. chat_interface.png
   - Navigate to: Sidebar → "💬 Chat Interface"
   - Shows: Chat interface with conversation history

5. audio_processing.png
   - Navigate to: Sidebar → "🔊 Audio Processing"
   - Shows: Audio processing tools for TTS and STT

6. model_management.png
   - Navigate to: Sidebar → "🔧 Model Management"
   - Shows: Model management dashboard with statistics

7. api_docs.png
   - Navigate to: http://localhost:8000/docs (when API server is running)
   - Shows: FastAPI auto-generated documentation

How to Capture Screenshots:
--------------------------

1. Start the Streamlit app:
   python -m streamlit run examples/streamlit_app.py

2. Start the API server (for API docs screenshot):
   python -m uvicorn src.api.app:app --host localhost --port 8000

3. Navigate to each section and take screenshots
4. Save them in this directory with the exact filenames listed above
5. Recommended resolution: 1920x1080 or similar
6. Format: PNG (preferred) or JPG

Screenshot Tips:
---------------
- Use full browser window for best visibility
- Include the sidebar navigation for context
- Capture the main content area clearly
- Consider using browser developer tools to set consistent viewport size
- Remove personal information or API keys if visible

Once you have captured all screenshots, they will automatically appear in the README.md file!