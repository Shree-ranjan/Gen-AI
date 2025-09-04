"""
Chat Interface Module
Provides conversational AI capabilities with memory and context management
"""

import asyncio
import json
from typing import List, Dict, Any, Optional, Union, AsyncGenerator
from datetime import datetime
from dataclasses import dataclass, asdict
from pathlib import Path
import uuid

from ..text_generation import TextGenerator
from config.config import settings

@dataclass
class ChatMessage:
    """Represents a single chat message"""
    id: str
    role: str  # "user", "assistant", "system"
    content: str
    timestamp: datetime
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary"""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ChatMessage':
        """Create message from dictionary"""
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)

@dataclass
class ChatSession:
    """Represents a chat session with metadata"""
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: List[ChatMessage]
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

class ChatInterface:
    """
    Advanced chat interface with conversation management, memory, and context awareness
    """
    
    def __init__(
        self,
        provider: str = "openai",
        model: str = None,
        system_prompt: str = None,
        max_context_length: int = 8000,
        conversation_memory: int = 20
    ):
        """
        Initialize chat interface
        
        Args:
            provider: AI provider for text generation
            model: Specific model to use
            system_prompt: System prompt to set behavior
            max_context_length: Maximum context length in tokens
            conversation_memory: Number of recent messages to keep in context
        """
        self.generator = TextGenerator(provider=provider, model=model)
        self.system_prompt = system_prompt or "You are a helpful AI assistant."
        self.max_context_length = max_context_length
        self.conversation_memory = conversation_memory
        
        # Current session
        self.current_session: Optional[ChatSession] = None
        
        # Session storage
        self.sessions_dir = settings.DATA_DIR / "chat_sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        
        # Conversation templates
        self.templates = {
            "helpful_assistant": "You are a helpful AI assistant. Provide accurate, helpful, and concise responses.",
            "creative_writer": "You are a creative writing assistant. Help users with storytelling, character development, and creative ideas.",
            "code_mentor": "You are an experienced software developer and mentor. Help users with coding questions, best practices, and debugging.",
            "research_assistant": "You are a research assistant. Help users find information, analyze data, and provide well-sourced insights.",
            "tutor": "You are a patient and knowledgeable tutor. Explain concepts clearly and help users learn step by step."
        }
    
    def start_new_session(self, title: str = None, template: str = None) -> str:
        """
        Start a new chat session
        
        Args:
            title: Custom title for the session
            template: Conversation template to use
            
        Returns:
            Session ID
        """
        session_id = str(uuid.uuid4())
        timestamp = datetime.now()
        
        # Set system prompt based on template
        if template and template in self.templates:
            self.system_prompt = self.templates[template]
        
        # Create system message
        system_message = ChatMessage(
            id=str(uuid.uuid4()),
            role="system",
            content=self.system_prompt,
            timestamp=timestamp
        )
        
        self.current_session = ChatSession(
            id=session_id,
            title=title or f"Chat Session {timestamp.strftime('%Y-%m-%d %H:%M')}",
            created_at=timestamp,
            updated_at=timestamp,
            messages=[system_message],
            metadata={"template": template, "provider": self.generator.provider, "model": self.generator.model}
        )
        
        return session_id
    
    def load_session(self, session_id: str) -> bool:
        """
        Load an existing chat session
        
        Args:
            session_id: ID of the session to load
            
        Returns:
            True if session loaded successfully, False otherwise
        """
        session_file = self.sessions_dir / f"{session_id}.json"
        
        if not session_file.exists():
            return False
        
        try:
            with open(session_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Convert messages back to ChatMessage objects
            messages = [ChatMessage.from_dict(msg_data) for msg_data in data['messages']]
            
            self.current_session = ChatSession(
                id=data['id'],
                title=data['title'],
                created_at=datetime.fromisoformat(data['created_at']),
                updated_at=datetime.fromisoformat(data['updated_at']),
                messages=messages,
                metadata=data.get('metadata', {})
            )
            
            return True
        except Exception as e:
            print(f"Error loading session: {e}")
            return False
    
    def save_session(self) -> bool:
        """
        Save the current session to disk
        
        Returns:
            True if saved successfully, False otherwise
        """
        if not self.current_session:
            return False
        
        try:
            session_file = self.sessions_dir / f"{self.current_session.id}.json"
            
            # Convert to serializable format
            data = {
                'id': self.current_session.id,
                'title': self.current_session.title,
                'created_at': self.current_session.created_at.isoformat(),
                'updated_at': self.current_session.updated_at.isoformat(),
                'messages': [msg.to_dict() for msg in self.current_session.messages],
                'metadata': self.current_session.metadata
            }
            
            with open(session_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            return True
        except Exception as e:
            print(f"Error saving session: {e}")
            return False
    
    def send_message(
        self,
        message: str,
        save_session: bool = True,
        **generation_kwargs
    ) -> str:
        """
        Send a message and get AI response
        
        Args:
            message: User message
            save_session: Whether to save session after response
            **generation_kwargs: Additional arguments for text generation
            
        Returns:
            AI response
        """
        if not self.current_session:
            self.start_new_session()
        
        # Add user message
        user_message = ChatMessage(
            id=str(uuid.uuid4()),
            role="user",
            content=message,
            timestamp=datetime.now()
        )
        self.current_session.messages.append(user_message)
        
        # Prepare context for generation
        context_messages = self._prepare_context()
        
        # Generate response
        try:
            # Format messages for the text generator
            formatted_prompt = self._format_messages_for_generation(context_messages)
            
            response = self.generator.generate(
                prompt=formatted_prompt,
                **generation_kwargs
            )
            
            # Add assistant message
            assistant_message = ChatMessage(
                id=str(uuid.uuid4()),
                role="assistant",
                content=response,
                timestamp=datetime.now()
            )
            self.current_session.messages.append(assistant_message)
            
            # Update session timestamp
            self.current_session.updated_at = datetime.now()
            
            # Save session if requested
            if save_session:
                self.save_session()
            
            return response
            
        except Exception as e:
            error_message = f"Error generating response: {str(e)}"
            print(error_message)
            return error_message
    
    async def send_message_stream(
        self,
        message: str,
        save_session: bool = True,
        **generation_kwargs
    ) -> AsyncGenerator[str, None]:
        """
        Send a message and stream AI response
        
        Args:
            message: User message
            save_session: Whether to save session after response
            **generation_kwargs: Additional arguments for text generation
            
        Yields:
            Response chunks as they arrive
        """
        if not self.current_session:
            self.start_new_session()
        
        # Add user message
        user_message = ChatMessage(
            id=str(uuid.uuid4()),
            role="user",
            content=message,
            timestamp=datetime.now()
        )
        self.current_session.messages.append(user_message)
        
        # Prepare context for generation
        context_messages = self._prepare_context()
        formatted_prompt = self._format_messages_for_generation(context_messages)
        
        # Stream response
        full_response = ""
        try:
            async for chunk in self.generator.generate_stream(
                prompt=formatted_prompt,
                **generation_kwargs
            ):
                full_response += chunk
                yield chunk
            
            # Add complete assistant message
            assistant_message = ChatMessage(
                id=str(uuid.uuid4()),
                role="assistant",
                content=full_response,
                timestamp=datetime.now()
            )
            self.current_session.messages.append(assistant_message)
            
            # Update session timestamp
            self.current_session.updated_at = datetime.now()
            
            # Save session if requested
            if save_session:
                self.save_session()
                
        except Exception as e:
            error_message = f"Error streaming response: {str(e)}"
            print(error_message)
            yield error_message
    
    def _prepare_context(self) -> List[ChatMessage]:
        """
        Prepare conversation context within memory limits
        
        Returns:
            List of messages to include in context
        """
        if not self.current_session or not self.current_session.messages:
            return []
        
        messages = self.current_session.messages
        
        # Always include system message if present
        system_messages = [msg for msg in messages if msg.role == "system"]
        conversation_messages = [msg for msg in messages if msg.role != "system"]
        
        # Limit conversation messages to recent ones
        recent_messages = conversation_messages[-self.conversation_memory:]
        
        return system_messages + recent_messages
    
    def _format_messages_for_generation(self, messages: List[ChatMessage]) -> str:
        """
        Format messages for text generation
        
        Args:
            messages: List of chat messages
            
        Returns:
            Formatted prompt string
        """
        formatted_parts = []
        
        for message in messages:
            if message.role == "system":
                formatted_parts.append(f"System: {message.content}")
            elif message.role == "user":
                formatted_parts.append(f"Human: {message.content}")
            elif message.role == "assistant":
                formatted_parts.append(f"Assistant: {message.content}")
        
        formatted_parts.append("Assistant:")
        return "\n\n".join(formatted_parts)
    
    def get_conversation_summary(self, max_length: int = 200) -> str:
        """
        Generate a summary of the current conversation
        
        Args:
            max_length: Maximum length of summary
            
        Returns:
            Conversation summary
        """
        if not self.current_session or len(self.current_session.messages) <= 2:
            return "No conversation to summarize."
        
        # Get conversation messages (excluding system)
        conversation_messages = [
            msg for msg in self.current_session.messages 
            if msg.role in ["user", "assistant"]
        ]
        
        if not conversation_messages:
            return "No conversation to summarize."
        
        # Format conversation for summarization
        conversation_text = "\n".join([
            f"{msg.role.title()}: {msg.content}" 
            for msg in conversation_messages
        ])
        
        # Generate summary
        summary_prompt = f"""Summarize the following conversation in {max_length} words or less:

{conversation_text}

Summary:"""
        
        try:
            summary = self.generator.generate(
                prompt=summary_prompt,
                max_tokens=max_length,
                temperature=0.3
            )
            return summary.strip()
        except Exception as e:
            return f"Error generating summary: {str(e)}"
    
    def list_sessions(self) -> List[Dict[str, Any]]:
        """
        List all available chat sessions
        
        Returns:
            List of session metadata
        """
        sessions = []
        
        for session_file in self.sessions_dir.glob("*.json"):
            try:
                with open(session_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                sessions.append({
                    'id': data['id'],
                    'title': data['title'],
                    'created_at': data['created_at'],
                    'updated_at': data['updated_at'],
                    'message_count': len(data['messages']),
                    'metadata': data.get('metadata', {})
                })
            except Exception as e:
                print(f"Error reading session file {session_file}: {e}")
        
        # Sort by updated time (most recent first)
        sessions.sort(key=lambda x: x['updated_at'], reverse=True)
        return sessions
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a chat session
        
        Args:
            session_id: ID of session to delete
            
        Returns:
            True if deleted successfully, False otherwise
        """
        session_file = self.sessions_dir / f"{session_id}.json"
        
        try:
            if session_file.exists():
                session_file.unlink()
                
                # Clear current session if it's the one being deleted
                if self.current_session and self.current_session.id == session_id:
                    self.current_session = None
                
                return True
            return False
        except Exception as e:
            print(f"Error deleting session: {e}")
            return False
    
    def export_session(
        self,
        session_id: str = None,
        format: str = "json",
        output_file: str = None
    ) -> Optional[str]:
        """
        Export a chat session to file
        
        Args:
            session_id: Session to export (current session if None)
            format: Export format ("json", "txt", "md")
            output_file: Output file path (auto-generated if None)
            
        Returns:
            Path to exported file, None if error
        """
        # Use current session if no ID provided
        if session_id is None:
            if not self.current_session:
                return None
            session = self.current_session
        else:
            # Load session temporarily
            if not self.load_session(session_id):
                return None
            session = self.current_session
        
        # Generate output filename if not provided
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"chat_export_{session.id[:8]}_{timestamp}.{format}"
        
        output_path = Path(output_file)
        
        try:
            if format == "json":
                self._export_json(session, output_path)
            elif format == "txt":
                self._export_txt(session, output_path)
            elif format == "md":
                self._export_markdown(session, output_path)
            else:
                raise ValueError(f"Unsupported export format: {format}")
            
            return str(output_path)
        except Exception as e:
            print(f"Error exporting session: {e}")
            return None
    
    def _export_json(self, session: ChatSession, output_path: Path):
        """Export session to JSON format"""
        data = {
            'id': session.id,
            'title': session.title,
            'created_at': session.created_at.isoformat(),
            'updated_at': session.updated_at.isoformat(),
            'messages': [msg.to_dict() for msg in session.messages],
            'metadata': session.metadata
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def _export_txt(self, session: ChatSession, output_path: Path):
        """Export session to plain text format"""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(f"Chat Session: {session.title}\n")
            f.write(f"Created: {session.created_at.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Updated: {session.updated_at.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 50 + "\n\n")
            
            for msg in session.messages:
                if msg.role != "system":
                    f.write(f"{msg.role.title()}: {msg.content}\n")
                    f.write(f"Time: {msg.timestamp.strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("-" * 30 + "\n\n")
    
    def _export_markdown(self, session: ChatSession, output_path: Path):
        """Export session to Markdown format"""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(f"# {session.title}\n\n")
            f.write(f"**Created:** {session.created_at.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Updated:** {session.updated_at.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            for msg in session.messages:
                if msg.role == "user":
                    f.write(f"## User\n\n{msg.content}\n\n")
                elif msg.role == "assistant":
                    f.write(f"## Assistant\n\n{msg.content}\n\n")
                elif msg.role == "system":
                    f.write(f"*System: {msg.content}*\n\n")
    
    def get_session_info(self) -> Optional[Dict[str, Any]]:
        """
        Get information about the current session
        
        Returns:
            Session information dictionary
        """
        if not self.current_session:
            return None
        
        conversation_messages = [
            msg for msg in self.current_session.messages 
            if msg.role in ["user", "assistant"]
        ]
        
        return {
            "id": self.current_session.id,
            "title": self.current_session.title,
            "created_at": self.current_session.created_at.isoformat(),
            "updated_at": self.current_session.updated_at.isoformat(),
            "total_messages": len(self.current_session.messages),
            "conversation_messages": len(conversation_messages),
            "provider": self.generator.provider,
            "model": self.generator.model,
            "metadata": self.current_session.metadata
        }


class ChatBot:
    """Simple chatbot interface for quick interactions"""
    
    def __init__(self, personality: str = "helpful", provider: str = "openai", model: str = None):
        """
        Initialize simple chatbot
        
        Args:
            personality: Bot personality ("helpful", "creative", "technical", "friendly")
            provider: AI provider
            model: Model to use
        """
        personalities = {
            "helpful": "You are a helpful and knowledgeable assistant. Provide clear, accurate, and useful responses.",
            "creative": "You are a creative and imaginative assistant. Think outside the box and provide innovative ideas.",
            "technical": "You are a technical expert. Provide detailed, accurate technical information and solutions.",
            "friendly": "You are a friendly and conversational assistant. Be warm, engaging, and personable."
        }
        
        system_prompt = personalities.get(personality, personalities["helpful"])
        self.chat = ChatInterface(provider=provider, model=model, system_prompt=system_prompt)
        self.chat.start_new_session(title=f"{personality.title()} ChatBot Session")
    
    def ask(self, question: str) -> str:
        """Ask a question and get a response"""
        return self.chat.send_message(question)
    
    async def ask_stream(self, question: str) -> AsyncGenerator[str, None]:
        """Ask a question and stream the response"""
        async for chunk in self.chat.send_message_stream(question):
            yield chunk