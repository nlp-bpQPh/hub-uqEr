"""子代理子系统：派发、隔离上下文、只回结论。"""

from .config import (MAX_CONCURRENT, MAX_DEPTH, MAX_STEPS, SUBTASK_TIMEOUT_S,
                     SubagentDepthError, SubagentError, SubagentHandle,
                     SubagentResult, SubagentSpec, SubagentTimeoutError)
from .parent import PARENT_TOOLS, ParentAgent
from .runtime import SubagentManager, format_notification
from .tools import PRESETS

__all__ = [
    "MAX_CONCURRENT", "MAX_DEPTH", "MAX_STEPS", "SUBTASK_TIMEOUT_S",
    "SubagentDepthError", "SubagentError", "SubagentHandle", "SubagentResult",
    "SubagentSpec", "SubagentTimeoutError", "SubagentManager", "format_notification",
    "ParentAgent", "PARENT_TOOLS", "PRESETS",
]
