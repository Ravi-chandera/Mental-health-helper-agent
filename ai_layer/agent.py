import asyncio
import os
import sys
from pathlib import Path

# Add current directory to path for relative imports
sys.path.insert(0, os.path.dirname(__file__))

from agents.graph_construction import create_foundry_graph
from utils.checkpointers_sqlite_config import get_checkpointer_sync, get_checkpointer

# Get the project root directory (parent of ai_layer)
AI_LAYER_DIR = Path(__file__).parent
PROJECT_ROOT = AI_LAYER_DIR.parent
DEFAULT_DB_PATH = os.getenv("AGENT_DB_PATH", str(PROJECT_ROOT / "data" / "foundry.db"))


def get_foundry_graph_sync(db_path: str = None):
    """Get the compiled foundry graph with checkpointing (sync version).

    Args:
        db_path: Path to SQLite database for persistence.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    # Ensure data directory exists
    db_dir = os.path.dirname(db_path)
    if db_dir:  # Only create directory if it's not empty (for relative paths)
        os.makedirs(db_dir, exist_ok=True)

    checkpointer = get_checkpointer_sync(db_path)
    return create_foundry_graph(checkpointer=checkpointer)


async def get_foundry_graph(db_path: str = None):
    """Get the compiled foundry graph with checkpointing (async wrapper).

    Args:
        db_path: Path to SQLite database for persistence.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    # Ensure data directory exists
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    checkpointer = await get_checkpointer(db_path)
    return create_foundry_graph(checkpointer=checkpointer)


# Default graph instance - will be initialized when first called
foundry_graph = None
