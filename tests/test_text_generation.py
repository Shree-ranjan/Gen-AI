"""
Tests for Text Generation Module
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import Mock, patch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.text_generation import TextGenerator, PromptTemplate, COMMON_TEMPLATES

class TestTextGenerator:
    """Test cases for TextGenerator class"""
    
    def test_init_openai_provider(self, mock_settings):
        """Test TextGenerator initialization with OpenAI provider"""
        with patch('src.text_generation.openai.OpenAI') as mock_openai:
            generator = TextGenerator(provider="openai", model="gpt-3.5-turbo")
            
            assert generator.provider == "openai"
            assert generator.model == "gpt-3.5-turbo"
            mock_openai.assert_called_once()
    
    def test_init_anthropic_provider(self, mock_settings):
        """Test TextGenerator initialization with Anthropic provider"""
        with patch('src.text_generation.Anthropic') as mock_anthropic:
            generator = TextGenerator(provider="anthropic", model="claude-3-haiku-20240307")
            
            assert generator.provider == "anthropic"
            assert generator.model == "claude-3-haiku-20240307"
            mock_anthropic.assert_called_once()
    
    def test_init_invalid_provider(self, mock_settings):
        """Test TextGenerator initialization with invalid provider"""
        with pytest.raises(ValueError, match="Unsupported provider"):
            TextGenerator(provider="invalid_provider")
    
    def test_get_default_model(self, mock_settings):
        """Test getting default model for each provider"""
        with patch('src.text_generation.openai.OpenAI'):
            generator = TextGenerator(provider="openai")
            assert "gpt" in generator.model.lower()
    
    @patch('src.text_generation.openai.OpenAI')
    def test_generate_openai(self, mock_openai, mock_settings):
        """Test text generation with OpenAI"""
        # Setup mock response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Generated text response"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        generator = TextGenerator(provider="openai")
        result = generator.generate("Test prompt")
        
        assert result == "Generated text response"
        mock_client.chat.completions.create.assert_called_once()
    
    @patch('src.text_generation.Anthropic')
    def test_generate_anthropic(self, mock_anthropic, mock_settings):
        """Test text generation with Anthropic"""
        # Setup mock response
        mock_response = Mock()
        mock_response.content = [Mock()]
        mock_response.content[0].text = "Anthropic generated text"
        
        mock_client = Mock()
        mock_client.messages.create.return_value = mock_response
        mock_anthropic.return_value = mock_client
        
        generator = TextGenerator(provider="anthropic")
        result = generator.generate("Test prompt")
        
        assert result == "Anthropic generated text"
        mock_client.messages.create.assert_called_once()
    
    @patch('src.text_generation.openai.OpenAI')
    def test_generate_with_parameters(self, mock_openai, mock_settings):
        """Test text generation with custom parameters"""
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test response"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        generator = TextGenerator(provider="openai")
        result = generator.generate(
            prompt="Test prompt",
            max_tokens=200,
            temperature=0.5,
            top_p=0.8
        )
        
        # Verify parameters were passed correctly
        call_args = mock_client.chat.completions.create.call_args
        assert call_args[1]['max_tokens'] == 200
        assert call_args[1]['temperature'] == 0.5
        assert call_args[1]['top_p'] == 0.8
    
    @patch('src.text_generation.openai.OpenAI')
    def test_generate_batch(self, mock_openai, mock_settings):
        """Test batch text generation"""
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Batch response"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        generator = TextGenerator(provider="openai")
        prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]
        results = generator.generate_batch(prompts)
        
        assert len(results) == 3
        assert all(result == "Batch response" for result in results)
        assert mock_client.chat.completions.create.call_count == 3
    
    @patch('src.text_generation.openai.OpenAI')
    def test_generate_error_handling(self, mock_openai, mock_settings):
        """Test error handling in text generation"""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        mock_openai.return_value = mock_client
        
        generator = TextGenerator(provider="openai")
        
        with pytest.raises(Exception, match="OpenAI generation failed"):
            generator.generate("Test prompt")
    
    def test_get_available_models(self, mock_settings):
        """Test getting available models"""
        with patch('src.text_generation.openai.OpenAI'):
            generator = TextGenerator(provider="openai")
            models = generator.get_available_models()
            
            assert isinstance(models, list)
            assert len(models) > 0
    
    def test_set_model(self, mock_settings):
        """Test setting a new model"""
        with patch('src.text_generation.openai.OpenAI'):
            generator = TextGenerator(provider="openai")
            original_model = generator.model
            
            generator.set_model("gpt-4")
            assert generator.model == "gpt-4"
            assert generator.model != original_model
    
    def test_get_model_info(self, mock_settings):
        """Test getting model information"""
        with patch('src.text_generation.openai.OpenAI'):
            generator = TextGenerator(provider="openai")
            info = generator.get_model_info()
            
            assert isinstance(info, dict)
            assert "provider" in info
            assert "model" in info
            assert info["provider"] == "openai"


class TestPromptTemplate:
    """Test cases for PromptTemplate class"""
    
    def test_init(self):
        """Test PromptTemplate initialization"""
        template = PromptTemplate(
            template="Hello {name}, you are {age} years old",
            variables=["name", "age"]
        )
        
        assert template.template == "Hello {name}, you are {age} years old"
        assert template.variables == ["name", "age"]
    
    def test_init_without_variables(self):
        """Test PromptTemplate initialization without variables list"""
        template = PromptTemplate(template="Hello {name}")
        assert template.variables == []
    
    def test_format_success(self):
        """Test successful template formatting"""
        template = PromptTemplate(
            template="Hello {name}, you are {age} years old",
            variables=["name", "age"]
        )
        
        result = template.format(name="Alice", age=25)
        assert result == "Hello Alice, you are 25 years old"
    
    def test_format_missing_variable(self):
        """Test template formatting with missing variable"""
        template = PromptTemplate(
            template="Hello {name}, you are {age} years old",
            variables=["name", "age"]
        )
        
        with pytest.raises(ValueError, match="Missing required variable"):
            template.format(name="Alice")
    
    def test_validate_variables_success(self):
        """Test successful variable validation"""
        template = PromptTemplate(
            template="Hello {name}",
            variables=["name"]
        )
        
        assert template.validate_variables(name="Alice") is True
    
    def test_validate_variables_failure(self):
        """Test failed variable validation"""
        template = PromptTemplate(
            template="Hello {name}, you are {age} years old",
            variables=["name", "age"]
        )
        
        assert template.validate_variables(name="Alice") is False


class TestCommonTemplates:
    """Test cases for common templates"""
    
    def test_common_templates_exist(self):
        """Test that common templates are defined"""
        assert len(COMMON_TEMPLATES) > 0
        
        expected_templates = [
            "summarization",
            "translation", 
            "code_explanation",
            "creative_writing",
            "question_answering"
        ]
        
        for template_name in expected_templates:
            assert template_name in COMMON_TEMPLATES
            assert isinstance(COMMON_TEMPLATES[template_name], PromptTemplate)
    
    def test_summarization_template(self):
        """Test summarization template"""
        template = COMMON_TEMPLATES["summarization"]
        
        result = template.format(
            text="This is a long text that needs to be summarized.",
            length="50"
        )
        
        assert "This is a long text that needs to be summarized." in result
        assert "50" in result
    
    def test_translation_template(self):
        """Test translation template"""
        template = COMMON_TEMPLATES["translation"]
        
        result = template.format(
            text="Hello world",
            source_lang="English",
            target_lang="Spanish"
        )
        
        assert "Hello world" in result
        assert "English" in result
        assert "Spanish" in result
    
    def test_code_explanation_template(self):
        """Test code explanation template"""
        template = COMMON_TEMPLATES["code_explanation"]
        
        result = template.format(
            code="print('Hello, World!')",
            language="Python"
        )
        
        assert "print('Hello, World!')" in result
        assert "Python" in result
    
    def test_creative_writing_template(self):
        """Test creative writing template"""
        template = COMMON_TEMPLATES["creative_writing"]
        
        result = template.format(
            genre="science fiction",
            topic="robots",
            style="humorous",
            length="500"
        )
        
        assert "science fiction" in result
        assert "robots" in result
        assert "humorous" in result
        assert "500" in result
    
    def test_question_answering_template(self):
        """Test question answering template"""
        template = COMMON_TEMPLATES["question_answering"]
        
        result = template.format(
            context="AI is artificial intelligence.",
            question="What is AI?"
        )
        
        assert "AI is artificial intelligence." in result
        assert "What is AI?" in result


@pytest.mark.requires_api_key
@pytest.mark.integration
class TestTextGeneratorIntegration:
    """Integration tests for TextGenerator (requires real API keys)"""
    
    def test_real_openai_generation(self):
        """Test actual OpenAI text generation"""
        generator = TextGenerator(provider="openai", model="gpt-3.5-turbo")
        
        result = generator.generate(
            prompt="Write a haiku about testing",
            max_tokens=50,
            temperature=0.7
        )
        
        assert isinstance(result, str)
        assert len(result) > 0
    
    @pytest.mark.slow
    def test_real_batch_generation(self):
        """Test actual batch generation"""
        generator = TextGenerator(provider="openai")
        
        prompts = [
            "Write one word: 'Hello'",
            "Write one word: 'World'",
            "Write one word: 'Test'"
        ]
        
        results = generator.generate_batch(prompts, max_tokens=10)
        
        assert len(results) == 3
        assert all(isinstance(result, str) for result in results)
        assert all(len(result) > 0 for result in results)