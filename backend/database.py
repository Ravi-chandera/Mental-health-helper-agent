import sqlite3
import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
from pydantic import BaseModel

# Use centrally configured paths to avoid hardcoded DB locations
from config import CHAT_DB_PATH, DATA_DIR

# Ensure the data directory exists (config already creates it, but keep for safety)
DATA_DIR.mkdir(exist_ok=True)
DEFAULT_DB_PATH = CHAT_DB_PATH


class Chat(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    is_locked: bool = False


class Message(BaseModel):
    id: str
    chat_id: str
    thread_id: Optional[str] = None  # Tracks the LangGraph thread/run
    role: str  # 'user' or 'assistant'
    content: str
    agent_name: Optional[str] = None  # Name of the agent that generated this message
    message_type: str = 'text'  # 'text', 'markdown', 'status'
    created_at: str
    iteration_count: int = 0
    is_accepted: bool = False
    parent_message_id: Optional[str] = None
    draft_version: int = 1


class Database:
    def __init__(self, db_path: str = None):
        self.db_path = db_path or DEFAULT_DB_PATH
        self.init_db()

    def init_db(self):
        """Initialize database tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Create chats table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                is_locked BOOLEAN DEFAULT FALSE
            )
        ''')

        # Create messages table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL,
                thread_id TEXT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                agent_name TEXT,
                message_type TEXT DEFAULT 'text',
                created_at TEXT NOT NULL,
                iteration_count INTEGER DEFAULT 0,
                is_accepted BOOLEAN DEFAULT FALSE,
                parent_message_id TEXT,
                draft_version INTEGER DEFAULT 1,
                FOREIGN KEY (chat_id) REFERENCES chats (id) ON DELETE CASCADE,
                FOREIGN KEY (parent_message_id) REFERENCES messages (id) ON DELETE SET NULL
            )
        ''')

        # Migration: Add missing columns if they don't exist
        try:
            cursor.execute('ALTER TABLE chats ADD COLUMN is_locked BOOLEAN DEFAULT FALSE')
        except sqlite3.OperationalError:
            pass  # Column already exists

        try:
            cursor.execute('ALTER TABLE messages ADD COLUMN iteration_count INTEGER DEFAULT 0')
        except sqlite3.OperationalError:
            pass  # Column already exists

        try:
            cursor.execute('ALTER TABLE messages ADD COLUMN is_accepted BOOLEAN DEFAULT FALSE')
        except sqlite3.OperationalError:
            pass  # Column already exists

        try:
            cursor.execute('ALTER TABLE messages ADD COLUMN parent_message_id TEXT')
        except sqlite3.OperationalError:
            pass  # Column already exists

        try:
            cursor.execute('ALTER TABLE messages ADD COLUMN thread_id TEXT')
        except sqlite3.OperationalError:
            pass  # Column already exists

        try:
            cursor.execute('ALTER TABLE messages ADD COLUMN draft_version INTEGER DEFAULT 1')
        except sqlite3.OperationalError:
            pass  # Column already exists

        # Create indexes for better performance
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_messages_chat_id ON messages(chat_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages(created_at)')

        conn.commit()
        conn.close()

    def create_chat(self, chat_id: str, title: str) -> Chat:
        """Create a new chat."""
        now = datetime.now().isoformat()
        chat = Chat(
            id=chat_id,
            title=title,
            created_at=now,
            updated_at=now
        )

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO chats (id, title, created_at, updated_at, is_locked) VALUES (?, ?, ?, ?, ?)',
            (chat.id, chat.title, chat.created_at, chat.updated_at, int(chat.is_locked))
        )
        conn.commit()
        conn.close()

        return chat

    def get_chat(self, chat_id: str) -> Optional[Chat]:
        """Get a chat by ID."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT id, title, created_at, updated_at, is_locked FROM chats WHERE id = ?', (chat_id,))
        row = cursor.fetchone()
        conn.close()

        if row:
            return Chat(id=row[0], title=row[1], created_at=row[2], updated_at=row[3], is_locked=bool(row[4]))
        return None

    def get_all_chats(self) -> List[Chat]:
        """Get all chats ordered by updated_at desc."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT id, title, created_at, updated_at, is_locked FROM chats ORDER BY updated_at DESC')
        rows = cursor.fetchall()
        conn.close()

        return [
            Chat(id=row[0], title=row[1], created_at=row[2], updated_at=row[3], is_locked=bool(row[4]))
            for row in rows
        ]

    def update_chat_title(self, chat_id: str, title: str):
        """Update chat title and updated_at timestamp."""
        now = datetime.now().isoformat()
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            'UPDATE chats SET title = ?, updated_at = ? WHERE id = ?',
            (title, now, chat_id)
        )
        conn.commit()
        conn.close()

    def lock_chat(self, chat_id: str):
        """Lock a chat so no further user input is allowed in the same chat."""
        now = datetime.now().isoformat()
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('UPDATE chats SET is_locked = TRUE, updated_at = ? WHERE id = ?', (now, chat_id))
        conn.commit()
        conn.close()

    def update_message_content(self, message_id: str, content: str):
        """Update message content (used for edited final storage)."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('UPDATE messages SET content = ? WHERE id = ?', (content, message_id))
        conn.commit()
        conn.close()

    def delete_chat(self, chat_id: str):
        """Delete a chat and all its messages."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('DELETE FROM messages WHERE chat_id = ?', (chat_id,))
        cursor.execute('DELETE FROM chats WHERE id = ?', (chat_id,))
        conn.commit()
        conn.close()

    def add_message(self, message: Message):
        """Add a message to a chat."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            '''INSERT INTO messages (id, chat_id, thread_id, role, content, agent_name, message_type, created_at,
                                     iteration_count, is_accepted, parent_message_id, draft_version)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (message.id, message.chat_id, message.thread_id, message.role, message.content,
             message.agent_name, message.message_type, message.created_at,
             message.iteration_count, message.is_accepted, message.parent_message_id, message.draft_version)
        )

        # Update chat's updated_at timestamp
        cursor.execute(
            'UPDATE chats SET updated_at = ? WHERE id = ?',
            (datetime.now().isoformat(), message.chat_id)
        )

        conn.commit()
        conn.close()

    def get_messages(self, chat_id: str) -> List[Message]:
        """Get all messages for a chat ordered by created_at."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            '''SELECT id, chat_id, thread_id, role, content, agent_name, message_type, created_at,
                      iteration_count, is_accepted, parent_message_id, draft_version
               FROM messages WHERE chat_id = ? ORDER BY created_at ASC''',
            (chat_id,)
        )
        rows = cursor.fetchall()
        conn.close()

        return [
            Message(
                id=row[0], chat_id=row[1], thread_id=row[2], role=row[3], content=row[4],
                agent_name=row[5], message_type=row[6], created_at=row[7],
                iteration_count=row[8], is_accepted=row[9], parent_message_id=row[10], draft_version=row[11]
            )
            for row in rows
        ]

    def get_last_message(self, chat_id: str) -> Optional[Message]:
        """Get the last message in a chat."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            '''SELECT id, chat_id, thread_id, role, content, agent_name, message_type, created_at,
                      iteration_count, is_accepted, parent_message_id, draft_version
               FROM messages WHERE chat_id = ? ORDER BY created_at DESC LIMIT 1''',
            (chat_id,)
        )
        row = cursor.fetchone()
        conn.close()

        if row:
            return Message(
                id=row[0], chat_id=row[1], thread_id=row[2], role=row[3], content=row[4],
                agent_name=row[5], message_type=row[6], created_at=row[7],
                iteration_count=row[8], is_accepted=row[9], parent_message_id=row[10], draft_version=row[11]
            )
        return None

    def accept_message(self, message_id: str):
        """Mark a message as accepted."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            'UPDATE messages SET is_accepted = TRUE WHERE id = ?',
            (message_id,)
        )
        conn.commit()
        conn.close()

    def get_last_accepted_message(self, chat_id: str) -> Optional[Message]:
        """Get the last accepted assistant message in a chat."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            '''SELECT id, chat_id, thread_id, role, content, agent_name, message_type, created_at,
                      iteration_count, is_accepted, parent_message_id, draft_version
               FROM messages WHERE chat_id = ? AND role = 'assistant' AND is_accepted = TRUE
               ORDER BY created_at DESC LIMIT 1''',
            (chat_id,)
        )
        row = cursor.fetchone()
        conn.close()

        if row:
            return Message(
                id=row[0], chat_id=row[1], thread_id=row[2], role=row[3], content=row[4],
                agent_name=row[5], message_type=row[6], created_at=row[7],
                iteration_count=row[8], is_accepted=row[9], parent_message_id=row[10], draft_version=row[11]
            )
        return None


# Global database instance
db = Database()
