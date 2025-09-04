"""
Tests for Chat Interface Module
"""

import pytest
import sys
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, mock_open
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.chat import ChatInterface, ChatMessage, ChatSession, ChatBot

class TestChatMessage:
    """Test cases for ChatMessage class"""
    
    def test_init(self):
        """Test ChatMessage initialization"""
        timestamp = datetime.now()
        message = ChatMessage(
            id="test_id",
            role="user",
            content="Hello world",
            timestamp=timestamp
        )
        
        assert message.id == "test_id"
        assert message.role == "user"
        assert message.content == "Hello world"
        assert message.timestamp == timestamp
        assert message.metadata == {}
    
    def test_init_with_metadata(self):
        """Test ChatMessage initialization with metadata"""
        metadata = {"test_key": "test_value"}
        message = ChatMessage(
            id="test_id",
            role="assistant",
            content="Hello",
            timestamp=datetime.now(),
            metadata=metadata
        )
        
        assert message.metadata == metadata
    
    def test_to_dict(self):
        """Test ChatMessage to_dict method"""
        timestamp = datetime.now()
        message = ChatMessage(
            id="test_id",
            role="user",
            content="Test message",
            timestamp=timestamp,
            metadata={"key": "value"}
        )
        
        result = message.to_dict()
        
        assert isinstance(result, dict)
        assert result["id"] == "test_id"
        assert result["role"] == "user"
        assert result["content"] == "Test message"
        assert result["timestamp"] == timestamp.isoformat()
        assert result["metadata"] == {"key": "value"}
    
    def test_from_dict(self):
        """Test ChatMessage from_dict method"""
        timestamp = datetime.now()
        data = {
            "id": "test_id",
            "role": "assistant",
            "content": "Test response",
            "timestamp": timestamp.isoformat(),
            "metadata": {"source": "test"}
        }
        
        message = ChatMessage.from_dict(data)
        
        assert message.id == "test_id"
        assert message.role == "assistant"
        assert message.content == "Test response"
        assert message.timestamp == timestamp
        assert message.metadata == {"source": "test"}


class TestChatInterface:
    """Test cases for ChatInterface class"""
    
    @patch('src.chat.TextGenerator')
    def test_init(self, mock_text_gen, mock_settings):
        """Test ChatInterface initialization"""
        chat = ChatInterface(
            provider="openai",
            model="gpt-3.5-turbo",
            system_prompt="Test system prompt"
        )
        
        assert chat.system_prompt == "Test system prompt"
        assert chat.max_context_length == 8000
        assert chat.conversation_memory == 20
        assert chat.current_session is None
        mock_text_gen.assert_called_once_with(provider="openai", model="gpt-3.5-turbo")
    
    @patch('src.chat.TextGenerator')
    def test_start_new_session(self, mock_text_gen, mock_settings):
        """Test starting a new chat session"""
        chat = ChatInterface()
        session_id = chat.start_new_session(title="Test Session")
        
        assert session_id is not None
        assert chat.current_session is not None
        assert chat.current_session.title == "Test Session"
        assert len(chat.current_session.messages) == 1  # System message
        assert chat.current_session.messages[0].role == "system"
    
    @patch('src.chat.TextGenerator')
    def test_start_new_session_with_template(self, mock_text_gen, mock_settings):
        """Test starting session with template"""
        chat = ChatInterface()
        session_id = chat.start_new_session(template="code_mentor")
        
        assert "software developer" in chat.system_prompt.lower()
    
    @patch('src.chat.TextGenerator')
    @patch('builtins.open', new_callable=mock_open)
    @patch('json.load')
    @patch('pathlib.Path.exists')
    def test_load_session_success(self, mock_exists, mock_json_load, mock_file, mock_text_gen, mock_settings):
        """Test successful session loading"""
        # Mock file exists
        mock_exists.return_value = True
        
        # Mock session data
        timestamp = datetime.now()
        session_data = {
            "id": "test_session",
            "title": "Test Session",
            "created_at": timestamp.isoformat(),
            "updated_at": timestamp.isoformat(),
            "messages": [
                {
                    "id": "msg1",
                    "role": "system",
                    "content": "System message",
                    "timestamp": timestamp.isoformat(),
                    "metadata": {}
                }
            ],
            "metadata": {}
        }
        mock_json_load.return_value = session_data
        
        chat = ChatInterface()
        result = chat.load_session("test_session")
        
        assert result is True
        assert chat.current_session.id == "test_session"
        assert chat.current_session.title == "Test Session"
        assert len(chat.current_session.messages) == 1
    
    @patch('src.chat.TextGenerator')
    @patch('pathlib.Path.exists')
    def test_load_session_not_found(self, mock_exists, mock_text_gen, mock_settings):
        """Test loading non-existent session"""
        mock_exists.return_value = False
        
        chat = ChatInterface()
        result = chat.load_session("nonexistent_session")
        
        assert result is False
    
    @patch('src.chat.TextGenerator')
    @patch('builtins.open', new_callable=mock_open)
    @patch('json.dump')
    def test_save_session(self, mock_json_dump, mock_file, mock_text_gen, mock_settings):
        """Test session saving"""
        chat = ChatInterface()
        chat.start_new_session(title="Test Save Session")
        
        result = chat.save_session()
        
        assert result is True
        mock_json_dump.assert_called_once()
    
    @patch('src.chat.TextGenerator')
    def test_save_session_no_session(self, mock_text_gen, mock_settings):
        """Test saving when no session exists"""
        chat = ChatInterface()
        result = chat.save_session()
        
        assert result is False
    
    @patch('src.chat.TextGenerator')
    def test_send_message(self, mock_text_gen, mock_settings):
        """Test sending a message"""
        # Mock the text generator response
        mock_generator = Mock()
        mock_generator.generate.return_value = "Mock AI response"
        mock_text_gen.return_value = mock_generator
        
        chat = ChatInterface()
        chat.start_new_session()
        
        response = chat.send_message("Hello, AI!")
        
        assert response == "Mock AI response"
        assert len(chat.current_session.messages) == 3  # system + user + assistant
        assert chat.current_session.messages[1].role == "user"
        assert chat.current_session.messages[1].content == "Hello, AI!"
        assert chat.current_session.messages[2].role == "assistant"
        assert chat.current_session.messages[2].content == "Mock AI response"
    
    @patch('src.chat.TextGenerator')
    def test_send_message_auto_start_session(self, mock_text_gen, mock_settings):
        """Test that session starts automatically when sending message"""
        mock_generator = Mock()
        mock_generator.generate.return_value = "Auto response"
        mock_text_gen.return_value = mock_generator
        
        chat = ChatInterface()
        response = chat.send_message("Auto start test")
        
        assert chat.current_session is not None
        assert response == "Auto response"
    
    @patch('src.chat.TextGenerator')
    def test_prepare_context(self, mock_text_gen, mock_settings):
        """Test context preparation"""
        chat = ChatInterface(conversation_memory=3)
        chat.start_new_session()
        
        # Add multiple messages
        for i in range(5):
            chat.current_session.messages.append(ChatMessage(
                id=f"msg_{i}",
                role="user" if i % 2 == 0 else "assistant",
                content=f"Message {i}",
                timestamp=datetime.now()
            ))
        
        context = chat._prepare_context()
        
        # Should include system message + last 3 conversation messages
        assert len(context) <= 4  # 1 system + 3 recent
        assert context[0].role == "system"
    
    @patch('src.chat.TextGenerator')
    def test_format_messages_for_generation(self, mock_text_gen, mock_settings):
        """Test message formatting for generation"""
        chat = ChatInterface()
        
        messages = [
            ChatMessage("1", "system", "You are helpful", datetime.now()),
            ChatMessage("2", "user", "Hello", datetime.now()),
            ChatMessage("3", "assistant", "Hi there", datetime.now()),
        ]
        
        formatted = chat._format_messages_for_generation(messages)
        
        assert "System: You are helpful" in formatted
        assert "Human: Hello" in formatted
        assert "Assistant: Hi there" in formatted
        assert formatted.endswith("Assistant:")
    
    @patch('src.chat.TextGenerator')
    def test_get_conversation_summary(self, mock_text_gen, mock_settings):
        """Test conversation summary generation"""
        mock_generator = Mock()
        mock_generator.generate.return_value = "This is a summary of the conversation."
        mock_text_gen.return_value = mock_generator
        
        chat = ChatInterface()
        chat.start_new_session()
        
        # Add some conversation messages
        chat.current_session.messages.extend([
            ChatMessage("1", "user", "Hello", datetime.now()),
            ChatMessage("2", "assistant", "Hi there", datetime.now()),
        ])
        
        summary = chat.get_conversation_summary()
        
        assert summary == "This is a summary of the conversation."
        mock_generator.generate.assert_called_once()
    
    @patch('src.chat.TextGenerator')
    def test_get_conversation_summary_no_messages(self, mock_text_gen, mock_settings):
        """Test summary when no conversation exists"""
        chat = ChatInterface()
        chat.start_new_session()
        
        summary = chat.get_conversation_summary()
        
        assert "No conversation to summarize" in summary
    
    @patch('src.chat.TextGenerator')
    @patch('pathlib.Path.glob')
    @patch('builtins.open', new_callable=mock_open)
    @patch('json.load')
    def test_list_sessions(self, mock_json_load, mock_file, mock_glob, mock_text_gen, mock_settings):
        """Test listing chat sessions"""
        # Mock session files
        mock_files = [Mock(), Mock()]
        mock_files[0].name = "session1.json"
        mock_files[1].name = "session2.json"
        mock_glob.return_value = mock_files
        
        # Mock session data
        session_data = {
            "id": "test_session",
            "title": "Test Session",
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "messages": [],
            "metadata": {}
        }
        mock_json_load.return_value = session_data
        
        chat = ChatInterface()
        sessions = chat.list_sessions()
        
        assert len(sessions) == 2
        assert all("id" in session for session in sessions)
        assert all("title" in session for session in sessions)
    
    @patch('src.chat.TextGenerator')
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.unlink')
    def test_delete_session(self, mock_unlink, mock_exists, mock_text_gen, mock_settings):
        """Test session deletion"""
        mock_exists.return_value = True
        
        chat = ChatInterface()
        chat.start_new_session()
        session_id = chat.current_session.id
        
        result = chat.delete_session(session_id)
        
        assert result is True
        assert chat.current_session is None
        mock_unlink.assert_called_once()
    
    @patch('src.chat.TextGenerator')
    @patch('pathlib.Path.exists')
    def test_delete_session_not_found(self, mock_exists, mock_text_gen, mock_settings):
        """Test deleting non-existent session"""
        mock_exists.return_value = False
        
        chat = ChatInterface()
        result = chat.delete_session("nonexistent")
        
        assert result is False
    
    @patch('src.chat.TextGenerator')
    def test_get_session_info(self, mock_text_gen, mock_settings):
        """Test getting session information"""
        chat = ChatInterface()
        chat.start_new_session(title="Info Test Session")
        
        info = chat.get_session_info()
        
        assert info is not None
        assert info["title"] == "Info Test Session"
        assert "id" in info
        assert "created_at" in info
        assert "total_messages" in info
    
    @patch('src.chat.TextGenerator')
    def test_get_session_info_no_session(self, mock_text_gen, mock_settings):
        """Test getting info when no session exists"""
        chat = ChatInterface()
        info = chat.get_session_info()
        
        assert info is None


class TestChatBot:
    """Test cases for ChatBot class"""
    
    @patch('src.chat.ChatInterface')
    def test_init(self, mock_chat_interface, mock_settings):
        """Test ChatBot initialization"""
        bot = ChatBot(personality="friendly", provider="openai", model="gpt-4")
        
        mock_chat_interface.assert_called_once()
        # Check that start_new_session was called
        mock_chat_interface.return_value.start_new_session.assert_called_once()
    
    @patch('src.chat.ChatInterface')
    def test_ask(self, mock_chat_interface, mock_settings):
        """Test asking a question"""
        mock_chat = Mock()
        mock_chat.send_message.return_value = "Bot response"
        mock_chat_interface.return_value = mock_chat
        
        bot = ChatBot()
        response = bot.ask("Hello, bot!")
        
        assert response == "Bot response"
        mock_chat.send_message.assert_called_with("Hello, bot!")
    
    def test_personality_prompts(self, mock_settings):
        """Test that different personalities create different prompts"""
        personalities = ["helpful", "creative", "technical", "friendly"]
        
        for personality in personalities:
            with patch('src.chat.ChatInterface') as mock_chat_interface:
                bot = ChatBot(personality=personality)
                
                # Check that the system prompt was set appropriately
                call_args = mock_chat_interface.call_args
                system_prompt = call_args[1]['system_prompt']
                
                assert isinstance(system_prompt, str)
                assert len(system_prompt) > 0


@pytest.mark.requires_api_key
@pytest.mark.integration
class TestChatInterfaceIntegration:
    """Integration tests for ChatInterface (requires real API keys)"""
    
    def test_real_conversation(self, temp_dir):
        """Test actual conversation with real API"""
        # Use temp directory for session storage
        with patch('config.config.settings') as mock_settings:
            mock_settings.DATA_DIR = temp_dir / "data"
            mock_settings.DATA_DIR.mkdir()
            
            chat = ChatInterface(provider="openai", model="gpt-3.5-turbo")
            chat.start_new_session(title="Integration Test")
            
            response = chat.send_message("Say 'Hello, this is a test!'")
            
            assert isinstance(response, str)
            assert len(response) > 0
            assert len(chat.current_session.messages) == 3  # system + user + assistant
    
    @pytest.mark.slow
    def test_session_persistence(self, temp_dir):
        """Test session saving and loading"""
        with patch('config.config.settings') as mock_settings:
            mock_settings.DATA_DIR = temp_dir / "data"
            mock_settings.DATA_DIR.mkdir()
            
            # Create and save a session
            chat1 = ChatInterface(provider="openai")
            session_id = chat1.start_new_session(title="Persistence Test")
            chat1.send_message("Test message for persistence")
            chat1.save_session()
            
            # Load the session in a new interface
            chat2 = ChatInterface(provider="openai")
            loaded = chat2.load_session(session_id)
            
            assert loaded is True
            assert chat2.current_session.title == "Persistence Test"
            assert len(chat2.current_session.messages) >= 2