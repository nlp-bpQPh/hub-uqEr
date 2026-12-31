"""
主代理（父代理）：只负责拆任务、派子代理、收结论、汇总。

主代理的工具只有 subagent / wait_subagent / list_subagents / cancel_subagent。
它没有 search_report、lookup_item 之类的工具——想查材料就必须派子代理。
这样「派发」不是一句可选提示，而是这张图里唯一的信息入口。

生命周期与 DSH 的约定对齐：
    subagent 工具调用 -> 立刻返回「已启动」+ id
    子代理结束         -> manager 发完成事件
    主代理如果直接收尾 -> harness 自动等待未完成子代理，并把「完成通知」塞回对话
    子代理的 messages  -> 永不进入主代理上下文，只把最终 content 交回来
"""

from __future__ import annotations

import json
import time
import uuid

from .config import (MAX_DEPTH, PARENT_MAX_ROUNDS, SUBTASK_TIMEOUT_S,
                     SubagentError, SubagentNotFoundError, SubagentTimeoutError)
from .prompts import (PARENT_SYSTEM_PROMPT, parent_notifications_message,
                      parent_nudge_for_delegation)
from .runtime import (_assistant_message, _parse_arguments, _safe_error, _tool_calls_of,
                      _usage_of, format_notification)
from .tools import PRESETS

# ------------------------------------------------------------------ 主代理看到的工具
PARENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "subagent",
            "description": ("派发一个子代理。立刻返回「已启动」和 subagent_id，"
                            "子代理的最终结论稍后以完成通知送回；也可以随后用 wait_subagent 主动等。"),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string",
                             "description": "自包含的子任务：写清公司、年份、要回答的问题和输出要求"},
                    "agent_type": {"type": "string", "enum": list(PRESETS),
                                   "description": "researcher 检索年报/图谱；analyst 精确取数+计算；reviewer 只核对"},
                    "context_mode": {"type": "string", "enum": ["fresh", "fork"],
                                     "description": "fresh=空白上下文只给任务（默认）；fork=复制已完成的父对话快照"},
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait_subagent",
            "description": "等待某个子代理结束并取回它的最终结论。",
            "parameters": {
                "type": "object",
                "properties": {
                    "subagent_id": {"type": "string"},
                    "timeout_s": {"type": "number", "description": "最多等多少秒（可选）"},
                },
                "required": ["subagent_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_subagents",
            "description": "查看已派发子代理的 id、任务、状态。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_subagent",
            "description": "取消一个尚未开始运行的子代理；已开始的子代理不会被硬杀。",
            "parameters": {
                "type": "object",
                "properties": {"subagent_id": {"type": "string"}},
                "required": ["subagent_id"],
            },
        },
    },
]


class ParentAgent:
    def __init__(self, manager, llm=None, *, max_rounds: int = PARENT_MAX_ROUNDS,
                 timeout_s: float = SUBTASK_TIMEOUT_S + 30, require_delegation: bool = True,
                 mode: str = "live"):
        self.manager = manager
        self._llm = llm
        self.max_rounds = max_rounds
        self.timeout_s = timeout_s
        self.require_delegation = require_delegation
        self.mode = mode
        self.rounds = 0

    def _call_llm(self, messages: list[dict], tools: list[dict], timeout: float):
        if self._llm is None:
            from common import llm_client
            return llm_client.chat(messages=messages, tools=tools, temperature=0.0, timeout=timeout)
        return self._llm(messages, tools=tools, timeout=timeout)

    # ---------------------------------------------------------- 主代理的工具执行
    def _run_tool(self, name: str, args: dict, messages: list[dict],
                  outstanding: dict, dispatched: list[str]) -> dict:
        if name == "subagent":
            task = str(args.get("task") or "").strip()
            agent_type = str(args.get("agent_type") or "researcher")
            context_mode = str(args.get("context_mode") or "fresh")
            try:
                handle = self.manager.dispatch(
                    task, agent_type=agent_type, context_mode=context_mode,
                    parent_depth=0, parent_messages=messages,
                )
            except SubagentError as e:
                return {"ok": False, "content": str(e), "error_type": "dispatch_rejected"}
            outstanding[handle.id] = handle
            dispatched.append(handle.id)
            return {
                "ok": True,
                "content": (f"已启动子代理 {handle.id}（{agent_type} / {context_mode}）。"
                            "正式结论会以完成通知送回；也可以调用 wait_subagent 等待。"),
                "data": handle.to_public(),
            }
        if name == "wait_subagent":
            sid = str(args.get("subagent_id") or "").strip()
            timeout = args.get("timeout_s")
            try:
                result = self.manager.wait(sid, timeout=float(timeout) if timeout else None)
            except (SubagentNotFoundError, SubagentTimeoutError) as e:
                return {"ok": False, "content": str(e), "error_type": "wait_failed"}
            outstanding.pop(sid, None)
            if result.ok:
                content = result.content
            else:
                content = f"子代理 {sid} 失败（{result.error_type}）：{result.error}"
            return {"ok": result.ok, "content": content,
                    "data": result.to_public(include_trace=False)}
        if name == "list_subagents":
            rows = [{"id": r["id"], "status": r["status"], "task": r["task"][:80]}
                    for r in self.manager.list_public()]
            return {"ok": True, "content": json.dumps(rows, ensure_ascii=False)}
        if name == "cancel_subagent":
            sid = str(args.get("subagent_id") or "").strip()
            try:
                cancelled = self.manager.cancel(sid)
            except SubagentNotFoundError as e:
                return {"ok": False, "content": str(e), "error_type": "not_found"}
            if cancelled:
                outstanding.pop(sid, None)
                return {"ok": True, "content": f"已取消尚未开始的子代理 {sid}。"}
            return {"ok": False, "content": f"子代理 {sid} 已开始或已结束，无法硬取消；"
                                           "请等它的完成通知或超时。"}
        return {"ok": False, "content": f"未知工具：{name}", "error_type": "unknown_tool"}

    # ---------------------------------------------------------- 主循环
    def run(self, question: str) -> dict:
        question = (question or "").strip()
        if not question:
            raise ValueError("问题不能为空")
        started = time.time()
        messages: list[dict] = [
            {"role": "system", "content": PARENT_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        outstanding: dict = {}
        dispatched: list[str] = []
        usage = {"prompt": 0, "completion": 0}
        nudges = 0
        status, final, error = "max_rounds", "", None

        for round_no in range(1, self.max_rounds + 1):
            self.rounds = round_no
            try:
                message, used = self._call_llm(messages, PARENT_TOOLS, timeout=self.timeout_s)
            except Exception as e:  # noqa: BLE001
                status, error = "failed", _safe_error(e)
                break
            for k, v in _usage_of(used).items():
                usage[k] = usage.get(k, 0) + v
            content = (getattr(message, "content", None) or "").strip()
            tool_calls = _tool_calls_of(message)

            if tool_calls:
                messages.append(_assistant_message(content, tool_calls))
                for tc in tool_calls:
                    args, parse_err = _parse_arguments(tc["arguments"])
                    if parse_err:
                        res = {"ok": False, "content": parse_err, "error_type": "bad_args"}
                    else:
                        res = self._run_tool(tc["name"], args or {}, messages,
                                             outstanding, dispatched)
                    messages.append({"role": "tool", "tool_call_id": tc["id"],
                                     "content": json.dumps(res, ensure_ascii=False)})
                continue

            # 主代理想收尾了：还有在跑的子代理，就先等它们，再把完成通知送回。
            if outstanding:
                notes = self._collect_outstanding(outstanding)
                if content:
                    messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": parent_notifications_message(notes)})
                continue

            # 一次都没派：不让它靠记忆直接答，提示一次（最多两次）。
            if self.require_delegation and not dispatched and nudges < 2:
                nudges += 1
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": parent_nudge_for_delegation()})
                continue

            final = content
            if content:
                status = "completed"
                break
            status, error = "failed", "主代理返回了空答案"
            break

        # 父代理失败/到轮数上限时也可能还有在跑的子代理：先等完，保证记录里是最终状态。
        if outstanding:
            notes = self._collect_outstanding(outstanding)
            if notes:
                messages.append({"role": "user", "content": parent_notifications_message(notes)})

        subagents = [r.to_public() for r in self.manager.results()]
        record = {
            "mode": self.mode,
            "question": question,
            "status": status,
            "final": final,
            "error": error,
            "elapsed_ms": int((time.time() - started) * 1000),
            "parent": {
                "rounds": self.rounds,
                "usage": usage,
                "dispatched": dispatched,
                "messages": messages,
            },
            "subagents": subagents,
            "events": self.manager.drain_events(),
        }
        return record

    def _collect_outstanding(self, outstanding: dict) -> list[str]:
        notes: list[str] = []
        for sid in list(outstanding):
            handle = outstanding.pop(sid)
            try:
                result = self.manager.wait(handle, timeout=self.manager.timeout_s + 10)
                notes.append(format_notification(result))
            except SubagentTimeoutError:
                notes.append(f"[子代理 {sid} 等待超时] 仍未有最终结论；需要的话由主代理决定是否重派。")
        return notes
