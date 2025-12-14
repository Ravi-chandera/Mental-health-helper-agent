import os
import sys
from pathlib import Path

# Project paths
BACKEND_DIR = Path(__file__).parent
PROJECT_ROOT = BACKEND_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

# Database paths
CHAT_DB_PATH = os.getenv("CHAT_DB_PATH", str(DATA_DIR / "chat_app.db"))
AGENT_DB_PATH = os.getenv("AGENT_DB_PATH", str(DATA_DIR / "foundry.db"))

# AI Layer path
AI_LAYER_PATH = PROJECT_ROOT / "ai_layer"

# Ensure project root is in Python path for imports
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
