"""
子代理运行时：派发、并发、隔离、预算，以及子代理自己的工具循环。

与课上六个问题的对应：
    初始上下文   fresh（空白，只有任务） / fork（复制主代理已完成对话）
    生命周期     dispatch 立刻返回句柄；结果由 wait 或完成通知取回
    预算与深度   最大深度 1、并发 8、步数 6、墙钟 90 秒
    工具与权限   按预设给只读工具，永远没有 subagent 工具；没有写文件工具
    产出         只交回最终 content（可要求 JSON 结构，校验不过补写一次）
    隔离与传输   同一进程内的线程；子代理自己的 messages 不暴露给父代理

线程不是沙箱：这里限制的是「谁可以调什么、能跑多久、能交回什么」，
   不做文件系统/网络隔离；所有工具本身都是只读的。
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from .config import (CONTEXT_MODES, MAX_CONCURRENT, MAX_DEPTH, MAX_FORK_MESSAGES, MAX_RESULT_CHARS,
                     MAX_STEPS, SUBTASK_TIMEOUT_S, SubagentDepthError, SubagentError,
                     SubagentHandle, SubagentNotFoundError, SubagentResult, SubagentSpec,
                     SubagentTimeoutError)
from .prompts import schema_instruction, subagent_system_prompt
from .tools import PRESETS, execute_tool, wire_tools


# ------------------------------------------------------------------ 小工具

def _safe_error(e: Exception) -> str:
    """异常压成一句话，顺手抹掉 URL。"""
    text = re.sub(r"https?://\S+", "<地址已隐去>", f"{type(e).__name__}: {e}")
    return text[:300]


def _usage_of(usage: Any) -> dict:
    if not isinstance(usage, dict):
        return {}
    return {"prompt": int(usage.get("prompt", 0) or 0),
            "completion": int(usage.get("completion", 0) or 0)}


def _tool_calls_of(message: Any) -> list[dict]:
    """把 SDK 的 tool_calls 统一成 [{id, name, arguments(str)}]。"""
    out = []
    for tc in (getattr(message, "tool_calls", None) or []):
        fn = getattr(tc, "function", None)
        name = getattr(fn, "name", "") if fn is not None else ""
        arguments = getattr(fn, "arguments", "") if fn is not None else ""
        out.append({"id": str(getattr(tc, "id", "") or uuid.uuid4().hex),
                    "name": name, "arguments": arguments})
    return out


def _assistant_message(content: str, tool_calls: list[dict]) -> dict:
    msg: dict = {"role": "assistant", "content": content or ""}
    if tool_calls:
        msg["tool_calls"] = [{
            "id": tc["id"], "type": "function",
            "function": {"name": tc["name"], "arguments": tc["arguments"]},
        } for tc in tool_calls]
    return msg


def _parse_arguments(raw: str) -> tuple[dict | None, str]:
    if isinstance(raw, dict):
        return raw, ""
    text = (raw or "").strip()
    if not text:
        return {}, ""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return None, f"工具参数不是合法 JSON：{e}"
    if not isinstance(data, dict):
        return None, "工具参数必须是 JSON 对象"
    return data, ""


def _extract_json(text: str) -> dict | None:
    """模型偶尔会包一层 Markdown 或解释；取第一个 { 到最后一个 }。"""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


_TYPE_CHECKS = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def _validate_schema(value: Any, schema: dict, path: str = "$") -> str:
    """只实现课堂够用的 JSON Schema 子集：type / required / properties / items。"""
    expected = schema.get("type")
    if expected in _TYPE_CHECKS and not _TYPE_CHECKS[expected](value):
        return f"{path} 应为 {expected}"
    if expected == "object":
        if not isinstance(value, dict):
            return f"{path} 应为 object"
        for key in schema.get("required", []):
            if key not in value:
                return f"{path} 缺少字段 {key}"
        for key, sub in (schema.get("properties") or {}).items():
            if key in value:
                msg = _validate_schema(value[key], sub, f"{path}.{key}")
                if msg:
                    return msg
    if expected == "array" and isinstance(value, list) and schema.get("items"):
        for i, item in enumerate(value):
            msg = _validate_schema(item, schema["items"], f"{path}[{i}]")
            if msg:
                return msg
    return ""


def _cap(text: str) -> str:
    text = str(text or "").strip()
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return f"{text[:MAX_RESULT_CHARS]}\n…（结论过长已截断，原长 {len(text)} 字符）"


def _snapshot(parent_messages: list[dict] | None) -> list[dict]:
    """只复制已完成的 user/assistant 文本轮次；工具调用与结果不进来。"""
    out: list[dict] = []
    for m in parent_messages or []:
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant") or not content:
            continue
        text = str(content)
        if len(text) > 4000:
            text = text[:4000] + "…"
        out.append({"role": role, "content": text})
    return out[-MAX_FORK_MESSAGES:]


# ------------------------------------------------------------------ 管理器

class SubagentManager:
    """管理一批子代理：派发、等待、完成通知。一个实例 = 一次运行的父代理名下。"""

    def __init__(self, llm=None, *, max_depth: int = MAX_DEPTH,
                 max_concurrent: int = MAX_CONCURRENT, max_steps: int = MAX_STEPS,
                 timeout_s: float = SUBTASK_TIMEOUT_S):
        if max_depth < 0:
            raise ValueError("max_depth 不能小于 0")
        if max_concurrent < 1:
            raise ValueError("max_concurrent 至少为 1")
        self._llm = llm
        self.max_depth = max_depth
        self.max_concurrent = max_concurrent
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self._executor = ThreadPoolExecutor(max_workers=max_concurrent,
                                            thread_name_prefix="subagent")
        self._lock = threading.Lock()
        self._handles: dict[str, SubagentHandle] = {}
        self._results: dict[str, SubagentResult] = {}
        self._events: list[dict] = []
        self._active = 0
        self._closed = False

    # ---------------------------------------------------------- 配置
    def _call_llm(self, messages: list[dict], tools: list[dict] | None, timeout: float):
        if self._llm is None:
            # 延迟导入：离线测试注入 fake llm 时不需要装 openai。
            from common import llm_client
            return llm_client.chat(messages=messages, tools=tools, temperature=0.0, timeout=timeout)
        return self._llm(messages, tools=tools, timeout=timeout)

    def _emit(self, event: dict) -> None:
        with self._lock:
            self._events.append(event)

    # ---------------------------------------------------------- 派发
    def dispatch(self, task: str, *, agent_type: str = "researcher",
                 context_mode: str = "fresh", parent_depth: int = 0,
                 parent_messages: list[dict] | None = None,
                 output_schema: dict | None = None,
                 timeout_s: float | None = None) -> SubagentHandle:
        task = (task or "").strip()
        if not task:
            raise SubagentError("子任务不能为空")
        if agent_type not in PRESETS:
            raise SubagentError(f"未知 agent_type：{agent_type}（可选：{'、'.join(PRESETS)}）")
        if context_mode not in CONTEXT_MODES:
            raise SubagentError(f"未知 context_mode：{context_mode}（可选：{'、'.join(CONTEXT_MODES)}）")
        depth = parent_depth + 1
        if depth > self.max_depth:
            raise SubagentDepthError(
                f"子代理最多嵌套 {self.max_depth} 层：深度 {depth} 已被拒绝"
                "（子代理本身也拿不到 subagent 工具）")
        with self._lock:
            if self._closed:
                raise SubagentError("SubagentManager 已关闭")
            if self._active >= self.max_concurrent:
                raise SubagentError("超过同时可派的子代理数量上限")
            sid = f"sa_{uuid.uuid4().hex[:10]}"
            spec = SubagentSpec(task=task, agent_type=agent_type, context_mode=context_mode,
                                depth=depth,
                                parent_messages=_snapshot(parent_messages) if context_mode == "fork" else [],
                                output_schema=output_schema,
                                timeout_s=float(timeout_s or self.timeout_s))
            handle = SubagentHandle(id=sid, task=task, agent_type=agent_type,
                                    context_mode=context_mode, depth=depth,
                                    created_at=time.time())
            result = SubagentResult(id=sid, task=task, agent_type=agent_type,
                                    context_mode=context_mode, depth=depth)
            self._handles[sid] = handle
            self._results[sid] = result
            self._active += 1
        self._emit({"type": "started", "subagent_id": sid, "task": task[:120],
                    "agent_type": agent_type, "context_mode": context_mode, "depth": depth})
        try:
            handle.future = self._executor.submit(self._execute, spec, result)
        except Exception:
            with self._lock:
                self._handles.pop(sid, None)
                self._results.pop(sid, None)
                self._active -= 1
            raise
        return handle

    def _execute(self, spec: SubagentSpec, result: SubagentResult) -> SubagentResult:
        """线程入口：保证任何异常都落成一个 result，并发出完成事件。"""
        try:
            self._run_loop(spec, result)
        except Exception as e:  # noqa: BLE001 - 运行时边界：绝不让线程异常丢失
            self._fail(result, "runtime_error", _safe_error(e))
        finally:
            result.ended_at = time.time()
            if result.status == "running":
                self._fail(result, "runtime_error", "子代理未正常结束")
            with self._lock:
                self._active = max(0, self._active - 1)
            self._emit({"type": "completed", "subagent_id": result.id,
                        "status": result.status, "ok": result.ok,
                        "error_type": result.error_type})
        return result

    def _fail(self, result: SubagentResult, error_type: str, error: str,
              status: str = "failed") -> None:
        result.status = status
        result.error_type = error_type
        result.error = error
        result.content = result.content or ""

    def _run_loop(self, spec: SubagentSpec, result: SubagentResult) -> None:
        preset = PRESETS[spec.agent_type]
        tool_names = list(preset["tools"])
        tools = wire_tools(tool_names) or None
        deadline = time.monotonic() + spec.timeout_s

        messages: list[dict] = [{"role": "system",
                                 "content": subagent_system_prompt(spec.agent_type, preset["role"],
                                                                   tool_names)}]
        if spec.context_mode == "fork":
            messages.extend(spec.parent_messages)
        task_text = spec.task
        if spec.output_schema:
            task_text += schema_instruction(spec.output_schema)
        messages.append({"role": "user", "content": task_text})

        repair_used = False
        for step in range(1, self.max_steps + 1):
            result.steps = step
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._fail(result, "timeout", f"超过 {spec.timeout_s:.0f} 秒墙钟预算",
                           status="timeout")
                return
            try:
                message, usage = self._call_llm(messages, tools, timeout=max(1.0, remaining))
            except Exception as e:  # noqa: BLE001 - 模型/网络错误要交回父代理
                self._fail(result, "llm_error", _safe_error(e))
                return
            for k, v in _usage_of(usage).items():
                result.usage[k] = result.usage.get(k, 0) + v
            if time.monotonic() > deadline:
                # 模型调用本身超了预算：即使它刚好返回了内容，也不再接受。
                self._fail(result, "timeout", f"超过 {spec.timeout_s:.0f} 秒墙钟预算",
                           status="timeout")
                return
            tool_calls = _tool_calls_of(message)
            content = (getattr(message, "content", None) or "").strip()

            if tool_calls:
                messages.append(_assistant_message(content, tool_calls))
                for tc in tool_calls:
                    args, parse_err = _parse_arguments(tc["arguments"])
                    if parse_err:
                        tool_res = {"ok": False, "content": parse_err,
                                    "error_type": "bad_args", "latency_ms": 0}
                    else:
                        tool_res = execute_tool(tc["name"], args or {}, tool_names)
                    result.tool_calls.append({
                        "step": step, "id": tc["id"], "name": tc["name"],
                        "args": str(tc["arguments"])[:500],
                        "ok": bool(tool_res.get("ok")),
                        "error_type": tool_res.get("error_type"),
                        "latency_ms": tool_res.get("latency_ms"),
                        "content_preview": str(tool_res.get("content", ""))[:200],
                    })
                    messages.append({"role": "tool", "tool_call_id": tc["id"],
                                     "content": json.dumps(tool_res, ensure_ascii=False)})
                continue

            if not content:
                self._fail(result, "empty_result", "模型返回了空内容")
                return

            if spec.output_schema:
                parsed = _extract_json(content)
                schema_err = "不是合法 JSON 对象" if parsed is None else _validate_schema(
                    parsed, spec.output_schema)
                if schema_err:
                    if not repair_used:
                        # 类似 Hermes 的「格式不合格只让补写一遍」
                        repair_used = True
                        messages.append({"role": "assistant", "content": content})
                        messages.append({"role": "user", "content":
                                         f"上一次输出不符合 JSON 结构：{schema_err}。"
                                         "请不要解释，只重新输出一个符合要求的 JSON 对象。"})
                        continue
                    self._fail(result, "output_invalid", f"结构化输出校验失败：{schema_err}")
                    return
                result.structured = parsed
                content = json.dumps(parsed, ensure_ascii=False)
            result.content = _cap(content)
            result.status = "completed"
            return

        self._fail(result, "max_steps", f"超过 {self.max_steps} 步仍未给出最终结论")

    # ---------------------------------------------------------- 取结果
    def _resolve(self, handle: str | SubagentHandle) -> SubagentHandle:
        sid = handle.id if isinstance(handle, SubagentHandle) else str(handle)
        with self._lock:
            found = self._handles.get(sid)
        if not found:
            raise SubagentNotFoundError(f"没有这个子代理：{sid}")
        return found

    def wait(self, handle: str | SubagentHandle, timeout: float | None = None) -> SubagentResult:
        """等一个子代理结束；返回它最终的 result（不是它的 messages）。"""
        h = self._resolve(handle)
        wait_s = (self.timeout_s + 10.0) if timeout is None else float(timeout)
        try:
            return h.future.result(timeout=wait_s)
        except FuturesTimeoutError as e:
            raise SubagentTimeoutError(f"等待 {h.id} 超时（{wait_s:.1f} 秒）") from e

    def wait_all(self, timeout: float | None = None) -> list[SubagentResult]:
        with self._lock:
            handles = list(self._handles.values())
        return [self.wait(h, timeout=timeout) for h in handles]

    def get(self, sid: str) -> SubagentResult:
        self._resolve(sid)
        with self._lock:
            return self._results[sid]

    def list_public(self) -> list[dict]:
        with self._lock:
            return [r.to_public(include_trace=False) for r in self._results.values()]

    def results(self) -> list[SubagentResult]:
        with self._lock:
            return list(self._results.values())

    def cancel(self, handle: str | SubagentHandle) -> bool:
        """只能取消还没开始跑的；已开始的任务靠步数/超时预算自己停（不硬杀线程）。"""
        h = self._resolve(handle)
        cancelled = h.future.cancel()
        if cancelled:
            res = self._results[h.id]
            self._fail(res, "cancelled", "父代理取消了尚未开始的子代理", status="cancelled")
            res.ended_at = time.time()
            with self._lock:
                self._active = max(0, self._active - 1)
            self._emit({"type": "completed", "subagent_id": res.id, "status": res.status,
                        "ok": False, "error_type": result_error(res)})
        return cancelled

    # ---------------------------------------------------------- 通知
    def drain_events(self) -> list[dict]:
        with self._lock:
            out = self._events
            self._events = []
        return out

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=False)


def result_error(result: SubagentResult) -> str | None:
    return result.error_type


def format_notification(result: SubagentResult) -> str:
    """父代理看到的完成通知：只有结论，没有子代理的中间对话。"""
    head = f"[子代理 {result.id} {result.status}] 任务：{result.task[:120]}"
    if result.ok:
        return f"{head}\n结论：\n{result.content}"
    return (f"{head}\n失败原因（{result.error_type}）：{result.error}\n"
            f"（这是该子代理的最终状态；需要的话由主代理决定是否重派。）")
