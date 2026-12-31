"""子代理子系统的离线测试：用假模型，不联网、不花钱。

运行：
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multi_agent.subagent import (SubagentDepthError, SubagentError, SubagentManager,  # noqa: E402
                                  ParentAgent)
from multi_agent.subagent.tools import PRESETS, execute_tool  # noqa: E402


class FakeTC:
    def __init__(self, name: str, arguments, call_id: str = "call_1"):
        self.id = call_id
        self.type = "function"
        self.function = SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False))


class FakeMessage:
    def __init__(self, content: str = "", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class FakeLLM:
    """记录每次调用；handler 返回 FakeMessage。"""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, messages, tools=None, timeout=None):
        with self.lock:
            self.calls.append({"messages": json.loads(json.dumps(messages, ensure_ascii=False)),
                               "tools": tools})
        msg = self.handler(messages, tools)
        if isinstance(msg, Exception):
            raise msg
        return msg, {"prompt": 10, "completion": 5}


def final_handler(text="子代理结论（来源：太极股份 2024 年报第1页）"):
    return lambda messages, tools: FakeMessage(text)


def wait_manager(manager, handle, timeout=10):
    return manager.wait(handle, timeout=timeout)


class SubagentRuntimeTests(unittest.TestCase):
    def test_depth_zero_forbids_dispatch(self):
        manager = SubagentManager(llm=FakeLLM(final_handler()), max_depth=0)
        try:
            with self.assertRaises(SubagentDepthError):
                manager.dispatch("查一下")
        finally:
            manager.close()

    def test_depth_two_is_rejected(self):
        manager = SubagentManager(llm=FakeLLM(final_handler()), max_depth=1)
        try:
            with self.assertRaises(SubagentDepthError):
                manager.dispatch("孙子任务", parent_depth=1)
        finally:
            manager.close()

    def test_dispatch_returns_started_and_wait_returns_only_final(self):
        def handler(messages, tools):
            if messages[-1]["role"] == "user":
                return FakeMessage(tool_calls=[FakeTC("lookup_item", {
                    "company": "太极股份", "year": "2024", "item": "营业收入"})])
            return FakeMessage("太极股份 2024 年营业收入见工具结果（来源：太极股份 2024 年报）")

        manager = SubagentManager(llm=FakeLLM(handler))
        try:
            handle = manager.dispatch("查太极股份 2024 营业收入", agent_type="analyst")
            self.assertEqual(handle.to_public()["status"], "started")
            result = wait_manager(manager, handle)
            self.assertEqual(result.status, "completed")
            self.assertTrue(result.ok)
            self.assertIn("营业收入", result.content)
            self.assertEqual(result.tool_calls[0]["name"], "lookup_item")
            public = result.to_public()
            self.assertNotIn("messages", public)  # 只回结论，不回子代理对话
        finally:
            manager.close()

    def test_fresh_context_has_no_parent_secret(self):
        seen = {}

        def handler(messages, tools):
            seen["messages"] = messages
            return FakeMessage("ok")

        manager = SubagentManager(llm=FakeLLM(handler))
        try:
            handle = manager.dispatch("新任务", context_mode="fresh", parent_messages=[
                {"role": "user", "content": "父代理的秘密"},
                {"role": "assistant", "content": "父代理的回答"},
            ])
            wait_manager(manager, handle)
            text = json.dumps(seen["messages"], ensure_ascii=False)
            self.assertNotIn("父代理的秘密", text)
            self.assertEqual(seen["messages"][0]["role"], "system")
            self.assertEqual(seen["messages"][-1]["role"], "user")
            self.assertIn("新任务", seen["messages"][-1]["content"])
        finally:
            manager.close()

    def test_fork_context_copies_completed_turns_only(self):
        seen = {}

        def handler(messages, tools):
            seen["messages"] = messages
            return FakeMessage("ok")

        manager = SubagentManager(llm=FakeLLM(handler))
        try:
            handle = manager.dispatch("接着查", context_mode="fork", parent_messages=[
                {"role": "system", "content": "父系统提示"},
                {"role": "user", "content": "前情问题"},
                {"role": "assistant", "content": "上一轮回答"},
                {"role": "tool", "content": "工具结果不该复制"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "x"}]},
            ])
            wait_manager(manager, handle)
            text = json.dumps(seen["messages"], ensure_ascii=False)
            self.assertIn("前情问题", text)
            self.assertIn("上一轮回答", text)
            self.assertNotIn("父系统提示", text)
            self.assertNotIn("工具结果不该复制", text)
        finally:
            manager.close()

    def test_subagent_toolset_is_readonly_and_cannot_delegate(self):
        for name, preset in PRESETS.items():
            self.assertNotIn("subagent", preset["tools"], name)
            self.assertNotIn("write", "".join(preset["tools"]))
        res = execute_tool("subagent", {"task": "再派一个"}, ["search_report"])
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "tool_not_allowed")

    def test_real_readonly_tools(self):
        res = execute_tool("lookup_item", {"company": "太极股份", "year": "2024",
                                           "item": "营业收入"}, ["lookup_item"])
        self.assertTrue(res["ok"])
        self.assertIn("营业收入", res["content"])
        self.assertIn("页", res["content"])
        calc = execute_tool("calculate", {"expression": "100 * 2 / 3"}, ["calculate"])
        self.assertTrue(calc["ok"])
        self.assertIn("66.6667", calc["content"])
        bad = execute_tool("lookup_item", {"company": "不存在的公司", "year": "2024",
                                           "item": "营业收入"}, ["lookup_item"])
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error_type"], "bad_args")

    def test_parallel_subagents_run_concurrently(self):
        active = {"now": 0, "max": 0}
        lock = threading.Lock()

        def handler(messages, tools):
            with lock:
                active["now"] += 1
                active["max"] = max(active["max"], active["now"])
            time.sleep(0.15)
            with lock:
                active["now"] -= 1
            return FakeMessage("ok")

        manager = SubagentManager(llm=FakeLLM(handler), max_concurrent=3)
        try:
            handles = [manager.dispatch(f"任务{i}") for i in range(3)]
            results = manager.wait_all(timeout=10)
            self.assertEqual([r.status for r in results], ["completed"] * 3)
            self.assertGreaterEqual(active["max"], 2)
            self.assertEqual(len(handles), 3)
        finally:
            manager.close()

    def test_concurrency_cap_rejects_extra_dispatch(self):
        gate = threading.Event()

        def handler(messages, tools):
            gate.wait(2)
            return FakeMessage("ok")

        manager = SubagentManager(llm=FakeLLM(handler), max_concurrent=1)
        try:
            first = manager.dispatch("占住名额")
            with self.assertRaises(SubagentError):
                manager.dispatch("第二个")
            gate.set()
            wait_manager(manager, first)
        finally:
            gate.set()
            manager.close()

    def test_max_steps_stops_loop(self):
        def handler(messages, tools):
            return FakeMessage(tool_calls=[FakeTC("list_corpus", {})])

        manager = SubagentManager(llm=FakeLLM(handler), max_steps=2)
        try:
            result = wait_manager(manager, manager.dispatch("一直调工具"))
            self.assertEqual(result.status, "failed")
            self.assertEqual(result.error_type, "max_steps")
            self.assertEqual(result.steps, 2)
        finally:
            manager.close()

    def test_timeout_budget(self):
        def handler(messages, tools):
            time.sleep(0.15)
            return FakeMessage("ok")

        manager = SubagentManager(llm=FakeLLM(handler), timeout_s=0.05)
        try:
            result = wait_manager(manager, manager.dispatch("慢任务"), timeout=10)
            self.assertEqual(result.status, "timeout")
            self.assertEqual(result.error_type, "timeout")
        finally:
            manager.close()

    def test_llm_error_is_sanitized(self):
        manager = SubagentManager(llm=FakeLLM(RuntimeError("gateway https://secret.example/x 挂了")))
        try:
            result = wait_manager(manager, manager.dispatch("任务"))
            self.assertEqual(result.status, "failed")
            self.assertEqual(result.error_type, "llm_error")
            self.assertNotIn("secret.example", result.error)
        finally:
            manager.close()

    def test_structured_output_repairs_once(self):
        calls = {"n": 0}

        def handler(messages, tools):
            calls["n"] += 1
            if calls["n"] == 1:
                return FakeMessage("这不是 JSON")
            return FakeMessage('{"answer": "有出处", "count": 2}')

        manager = SubagentManager(llm=FakeLLM(handler))
        schema = {"type": "object", "required": ["answer"],
                  "properties": {"answer": {"type": "string"}, "count": {"type": "integer"}}}
        try:
            result = wait_manager(manager, manager.dispatch(
                "给个结构化结论", output_schema=schema))
            self.assertEqual(result.status, "completed")
            self.assertEqual(result.structured["answer"], "有出处")
            self.assertEqual(calls["n"], 2)
        finally:
            manager.close()


class ParentAgentTests(unittest.TestCase):
    def test_auto_waits_and_injects_completion_notification(self):
        def sub_handler(messages, tools):
            return FakeMessage("子代理结论：太极股份 2024 营业收入见年报（来源：太极股份 2024 年报第1页）")

        calls = {"parent": 0, "saw_notification": False}

        def parent_handler(messages, tools):
            calls["parent"] += 1
            last = messages[-1]
            if last["role"] == "user" and len(messages) == 2:
                return FakeMessage(tool_calls=[FakeTC("subagent", {
                    "task": "查太极股份 2024 营业收入与占比",
                    "agent_type": "analyst", "context_mode": "fresh"})])
            if last["role"] == "tool":
                return FakeMessage("我先等子代理结果。")   # 故意抢跑，触发自动等待
            if last["role"] == "user" and "完成通知" in last["content"]:
                calls["saw_notification"] = "子代理结论" in last["content"]
                return FakeMessage("最终答案：根据子代理结论，……（来源：太极股份 2024 年报第1页）")
            return FakeMessage("重试")

        manager = SubagentManager(llm=FakeLLM(sub_handler))
        try:
            parent = ParentAgent(manager, llm=FakeLLM(parent_handler))
            record = parent.run("查一下太极股份 2024 营业收入")
            self.assertEqual(record["status"], "completed")
            self.assertEqual(len(record["subagents"]), 1)
            self.assertEqual(record["subagents"][0]["status"], "completed")
            self.assertTrue(calls["saw_notification"])
            self.assertIn("最终答案", record["final"])
            # 子代理的内部对话没有进入主代理 messages
            parent_text = json.dumps(record["parent"]["messages"], ensure_ascii=False)
            self.assertNotIn("子代理内部提示词", parent_text)
        finally:
            manager.close()

    def test_parent_must_delegate_before_answering(self):
        calls = {"n": 0}

        def parent_handler(messages, tools):
            calls["n"] += 1
            last = messages[-1]
            if calls["n"] == 1:
                return FakeMessage("我直接靠记忆回答。")
            if calls["n"] == 2:
                self.assertIn("还没有派发任何子代理", last["content"])
                return FakeMessage(tool_calls=[FakeTC("subagent", {"task": "查一下"})])
            if last["role"] == "tool":
                return FakeMessage("等结果。")
            if last["role"] == "user" and "完成通知" in last["content"]:
                return FakeMessage("最终答案（来源：子代理）")
            return FakeMessage("重试")

        manager = SubagentManager(llm=FakeLLM(final_handler()))
        try:
            record = ParentAgent(manager, llm=FakeLLM(parent_handler)).run("问题")
            self.assertEqual(record["status"], "completed")
            self.assertEqual(len(record["subagents"]), 1)
            self.assertIn("最终答案", record["final"])
        finally:
            manager.close()


if __name__ == "__main__":
    unittest.main()
