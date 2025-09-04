"""
Test Configuration and Utilities
"""

import pytest
import os
import sys
from pathlib import Path
import tempfile
import shutil
from unittest.mock import Mock, patch

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Test configuration
TEST_DATA_DIR = Path(__file__).parent / "test_data"
TEST_OUTPUT_DIR = Path(__file__).parent / "test_outputs"

@pytest.fixture(scope="session")
def test_data_dir():
    """Fixture to provide test data directory"""
    TEST_DATA_DIR.mkdir(exist_ok=True)
    return TEST_DATA_DIR

@pytest.fixture(scope="session")
def test_output_dir():
    """Fixture to provide test output directory"""
    TEST_OUTPUT_DIR.mkdir(exist_ok=True)
    yield TEST_OUTPUT_DIR
    # Cleanup after tests
    if TEST_OUTPUT_DIR.exists():
        shutil.rmtree(TEST_OUTPUT_DIR)

@pytest.fixture
def temp_dir():
    """Fixture to provide temporary directory for each test"""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    # Cleanup
    if temp_path.exists():
        shutil.rmtree(temp_path)

@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for testing"""
    with patch('openai.OpenAI') as mock_client:
        # Mock text generation response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Mock generated text response"
        
        mock_client.return_value.chat.completions.create.return_value = mock_response
        
        # Mock image generation response
        mock_image_response = Mock()
        mock_image_response.data = [Mock()]
        mock_image_response.data[0].url = "https://example.com/mock_image.png"
        
        mock_client.return_value.images.generate.return_value = mock_image_response
        
        # Mock audio generation response
        mock_audio_response = Mock()
        mock_audio_response.content = b"mock_audio_data"
        
        mock_client.return_value.audio.speech.create.return_value = mock_audio_response
        
        # Mock transcription response
        mock_client.return_value.audio.transcriptions.create.return_value = "Mock transcription"
        
        yield mock_client.return_value

@pytest.fixture
def mock_anthropic_client():
    """Mock Anthropic client for testing"""
    with patch('anthropic.Anthropic') as mock_client:
        mock_response = Mock()
        mock_response.content = [Mock()]
        mock_response.content[0].text = "Mock Anthropic response"
        
        mock_client.return_value.messages.create.return_value = mock_response
        yield mock_client.return_value

@pytest.fixture
def mock_settings():
    """Mock settings for testing"""
    with patch('config.config.settings') as mock_settings:
        mock_settings.OPENAI_API_KEY = "test_key"
        mock_settings.ANTHROPIC_API_KEY = "test_key"
        mock_settings.MAX_TOKENS = 100
        mock_settings.TEMPERATURE = 0.7
        mock_settings.IMAGE_WIDTH = 512
        mock_settings.IMAGE_HEIGHT = 512
        mock_settings.DATA_DIR = TEST_OUTPUT_DIR / "data"
        mock_settings.OUTPUTS_DIR = TEST_OUTPUT_DIR / "outputs"
        
        # Create directories
        mock_settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
        mock_settings.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        
        yield mock_settings

@pytest.fixture
def sample_text():
    """Sample text for testing"""
    return "This is a sample text for testing purposes. It contains multiple sentences and should be suitable for various text processing tasks."

@pytest.fixture
def sample_image_prompt():
    """Sample image prompt for testing"""
    return "A beautiful sunset over a mountain range with clouds in the sky"

@pytest.fixture
def sample_chat_messages():
    """Sample chat messages for testing"""
    return [
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I'm doing well, thank you! How can I help you today?"},
        {"role": "user", "content": "Can you explain what AI is?"}
    ]

# Test utilities
def create_mock_image():
    """Create a mock PIL Image for testing"""
    from PIL import Image
    import numpy as np
    
    # Create a simple test image
    img_array = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    return Image.fromarray(img_array)

def create_mock_audio():
    """Create mock audio data for testing"""
    import numpy as np
    
    # Create simple sine wave audio
    duration = 1.0  # seconds
    sample_rate = 22050
    frequency = 440  # A4 note
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio_data = np.sin(2 * np.pi * frequency * t)
    
    return audio_data, sample_rate

# Skip tests if API keys are not available
def pytest_configure(config):
    """Configure pytest with custom markers"""
    config.addinivalue_line(
        "markers", "requires_api_key: mark test as requiring real API keys"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )

def pytest_collection_modifyitems(config, items):
    """Modify test collection to skip tests based on conditions"""
    skip_api_tests = pytest.mark.skip(reason="API keys not configured")
    
    # Check if real API keys are available
    has_openai_key = bool(os.getenv('OPENAI_API_KEY'))
    has_anthropic_key = bool(os.getenv('ANTHROPIC_API_KEY'))
    
    for item in items:
        if "requires_api_key" in item.keywords:
            if not (has_openai_key or has_anthropic_key):
                item.add_marker(skip_api_tests)