import os
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver


def get_checkpointer_sync(db_path: str = "foundry.db"):
    """Create sync SQLite checkpointer for persistence.

    SqliteSaver provides persistent storage for LangGraph state management.

    Args:
        db_path: Path to SQLite database file for persistence.
    """
    # Ensure the directory exists
    db_dir = os.path.dirname(db_path)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)


async def get_checkpointer(db_path: str = "foundry.db"):
    """Create async SQLite checkpointer for persistence.

    Args:
        db_path: Path to SQLite database for persistence.
    """
    # Lazy import so sync-only environments don't require aiosqlite.
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    # Ensure the directory exists
    db_dir = os.path.dirname(db_path)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)

    conn = await aiosqlite.connect(db_path)
    return AsyncSqliteSaver(conn)
