"""
子代理子系统用到的常量、数据结构与异常。

这里只放「形状」，不放流程：
    - 上限（深度 / 并发 / 步数 / 超时）集中定义，方便课堂上一眼看到笼子扎在哪；
    - SubagentHandle 是父代理拿到的「已启动」句柄；
    - SubagentResult 是子代理最终的产出（只回结论，不回它的完整对话）。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

# ------------------------------------------------------------------ 预算与上限
MAX_DEPTH = 1            # 默认最多派 1 层：主代理 -> 子代理；设 0 就不准派
MAX_CONCURRENT = 8       # 同时最多 8 个子代理（与课上 DSH 的默认值对齐）
MAX_STEPS = 10           # 单个子代理最多调几轮模型（每轮可含多个工具调用）
SUBTASK_TIMEOUT_S = 90.0  # 单个子代理的墙钟预算
PARENT_MAX_ROUNDS = 8    # 主代理最多跑几轮
MAX_RESULT_CHARS = 4000  # 交回主代理的结论最长多少字符
MAX_FORK_MESSAGES = 8    # fork 上下文最多复制最近几轮
MAX_TOOL_CONTENT = 1800  # 单次工具结果给子代理看多少字符

CONTEXT_MODES = ("fresh", "fork")


# ------------------------------------------------------------------ 异常
class SubagentError(RuntimeError):
    """子代理子系统的通用错误。"""


class SubagentDepthError(SubagentError):
    """超过最大嵌套深度。"""


class SubagentLimitError(SubagentError):
    """超过并发/任务上限。"""


class SubagentTimeoutError(SubagentError):
    """等待结果超时。"""


class SubagentNotFoundError(SubagentError):
    """按 id 找不到子代理。"""


# ------------------------------------------------------------------ 数据结构
@dataclass
class SubagentSpec:
    """派发时定死的参数。"""

    task: str
    agent_type: str = "researcher"
    context_mode: str = "fresh"
    depth: int = 1
    parent_messages: list[dict] = field(default_factory=list)
    output_schema: dict | None = None
    timeout_s: float = SUBTASK_TIMEOUT_S


@dataclass
class SubagentHandle:
    """派发后立刻返回给父代理的句柄。"""

    id: str
    task: str
    agent_type: str
    context_mode: str
    depth: int
    created_at: float
    future: Any = None

    def to_public(self) -> dict:
        return {"id": self.id, "task": self.task, "agent_type": self.agent_type,
                "context_mode": self.context_mode, "depth": self.depth,
                "status": "started"}


@dataclass
class SubagentResult:
    """子代理的最终产出。content 是唯一交回主代理的结论。"""

    id: str
    task: str
    agent_type: str
    context_mode: str
    depth: int
    status: str = "running"          # running / completed / failed / timeout / cancelled
    content: str = ""
    structured: dict | None = None
    error_type: str | None = None
    error: str | None = None
    steps: int = 0
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=lambda: {"prompt": 0, "completion": 0})
    started_at: float = field(default_factory=time.time)
    ended_at: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "completed"

    def elapsed_ms(self) -> int:
        end = self.ended_at or time.time()
        return int((end - self.started_at) * 1000)

    def to_public(self, include_trace: bool = True) -> dict:
        """给父代理看 / 写日志的形状。父代理只看到 content，不看到子代理的 messages。"""
        out = {
            "id": self.id, "task": self.task, "agent_type": self.agent_type,
            "context_mode": self.context_mode, "depth": self.depth,
            "status": self.status, "ok": self.ok, "content": self.content,
            "structured": self.structured, "error_type": self.error_type,
            "error": self.error, "steps": self.steps, "usage": dict(self.usage),
            "elapsed_ms": self.elapsed_ms(),
        }
        if include_trace:
            out["tool_calls"] = [dict(x) for x in self.tool_calls]
        return out

    def as_dict(self) -> dict:
        return asdict(self)


# 供类型标注使用：LLM 调用签名与 common.llm_client.chat 一致。
LLMFunction = Callable[..., tuple[Any, dict]]
