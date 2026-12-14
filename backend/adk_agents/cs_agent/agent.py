"""Entry point for `adk web backend/adk_agents` (and ADK eval).

Prefix messages with the customer id, e.g. "C001: Why did my bill go up?".
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # backend/

from app.agent.adk_agent import build_root_agent  # noqa: E402

root_agent = build_root_agent()
