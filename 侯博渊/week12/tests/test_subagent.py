"""第十二周作业的自动化测试：子代理内核 + 两张图的集成。

运行（在 week12/ 目录）：
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import copy
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multi_agent.delegation import (  # noqa: E402
    CONTEXT_BLANK,
    CONTEXT_SNAPSHOT,
    AgentLimitExceeded,  # noqa: F401  (exposed for readers)
    DelegationRuntime,
    DepthExceeded,  # noqa: F401
    PermissionDenied,  # noqa: F401
    RuntimeLimits,
    SubagentSpec,
    ToolPolicy,
)
from multi_agent.run_team import run_team  # noqa: E402

ALL_TOOLS = frozenset({"search_report", "query_graph", "bash"})


def fake_search(query: str = "", company: str = "", year: str = "", top_k: int = 3) -> dict:
    return {"ok": True, "content": "检索结果", "error_type": None, "data": []}


def fake_query(question: str = "", year: str = "") -> dict:
    return {"ok": True, "content": "图谱结果", "error_type": None, "data": []}


def fake_bash(command: str = "") -> dict:
    return {"ok": True, "content": "不应被调用", "error_type": None}


TEST_TOOLS = {"search_report": fake_search, "query_graph": fake_query, "bash": fake_bash}
REPORT_ONLY = ToolPolicy("report_only", frozenset({"search_report"}))
ALL_POLICY = ToolPolicy("all", ALL_TOOLS)


def make_runtime(**kwargs) -> DelegationRuntime:
    return DelegationRuntime(RuntimeLimits(**kwargs), tools=TEST_TOOLS)


def make_spec(worker, *, tools=REPORT_ONLY, **kwargs) -> SubagentSpec:
    return SubagentSpec(role="测试子代理", task="完成测试任务", worker=worker, tools=tools, **kwargs)


def echo_worker(task, toolbox) -> dict:
    return {
        "status": "completed", "summary": "测试完成",
        "findings": [{"source": "rag", "company": "测试公司", "year": "2024",
                      "page": 1, "text": "测试结论"}],
    }


class DelegationKernelTests(unittest.TestCase):
    def test_spawn_returns_started_then_result_arrives_as_notification(self):
        runtime = make_runtime(max_concurrency=2)

        def slow_worker(task, toolbox):
            time.sleep(0.15)
            return echo_worker(task, toolbox)

        t0 = time.perf_counter()
        receipt = runtime.spawn("run-1", make_spec(slow_worker), parent_ceiling=ALL_TOOLS)
        elapsed = time.perf_counter() - t0
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["event"], "started")
        self.assertEqual(receipt["status"], "running")
        self.assertLess(elapsed, 0.12, "spawn 应立刻返回，不能等 worker 跑完")
        audit_now = runtime.export_run("run-1")
        self.assertIn(audit_now["agents"][0]["status"], ("queued", "running"))

        notes = runtime.collect("run-1", [receipt["agent_id"]], timeout=2)
        self.assertEqual(len(notes), 1)
        note = notes[0]
        self.assertEqual(note["type"], "subagent.completed")
        self.assertEqual(note["status"], "completed")
        self.assertEqual(note["result"]["findings"][0]["text"], "测试结论")
        # 父级拿到的是最终结果与用量，不是内部工具轨迹。
        self.assertNotIn("tool_calls", note["result"])
        self.assertIsInstance(note["usage"]["tool_calls"], int)

    def test_snapshot_is_deep_copied_and_blank_strips_context(self):
        runtime = make_runtime()
        seen: list = []
        lock = threading.Lock()

        def worker(task, toolbox):
            with lock:
                seen.append(copy.deepcopy(task.context))
            if task.context is not None:
                task.context["nested"]["items"].append("child-changed")
            return {"status": "completed", "summary": "ok", "findings": []}

        parent_context = {"nested": {"items": ["parent"]}, "secret": "只给快照模式看"}
        snap = make_spec(worker, context_mode=CONTEXT_SNAPSHOT)
        r1 = runtime.spawn("run-ctx", snap, parent_ceiling=ALL_TOOLS, context=parent_context)
        runtime.collect("run-ctx", [r1["agent_id"]], timeout=2)
        self.assertEqual(seen[-1]["secret"], "只给快照模式看")
        self.assertEqual(parent_context["nested"]["items"], ["parent"],
                         "子代理改自己的快照副本，不能改到父级")

        blank = make_spec(worker, context_mode=CONTEXT_BLANK)
        r2 = runtime.spawn("run-ctx", blank, parent_ceiling=ALL_TOOLS, context=parent_context)
        self.assertEqual(r2["context_keys"], [])
        self.assertEqual(r2["context_chars"], 0)
        runtime.collect("run-ctx", [r2["agent_id"]], timeout=2)
        self.assertIsNone(seen[-1], "blank 模式不能带上父级快照")

    def test_depth_zero_disallows_dispatch_and_nested_depth_is_blocked(self):
        runtime0 = make_runtime(max_depth=0)
        denied = runtime0.spawn("run-d0", make_spec(echo_worker), parent_ceiling=ALL_TOOLS)
        self.assertFalse(denied["ok"])
        self.assertEqual(denied["error_type"], "depth_exceeded")
        self.assertEqual(runtime0.export_run("run-d0")["spawned"], 0)

        runtime1 = make_runtime(max_depth=1)
        root = runtime1.spawn("run-d1", make_spec(echo_worker), parent_ceiling=ALL_TOOLS)
        self.assertTrue(root["ok"])
        self.assertEqual(root["depth"], 1)
        runtime1.collect("run-d1", [root["agent_id"]], timeout=2)
        nested = runtime1.spawn("run-d1", make_spec(echo_worker), parent_depth=1,
                                parent_ceiling=ALL_TOOLS)
        self.assertFalse(nested["ok"])
        self.assertEqual(nested["error_type"], "depth_exceeded")

    def test_per_branch_agent_quota(self):
        runtime = make_runtime(max_agents_per_branch=2)
        ids = []
        for _ in range(2):
            receipt = runtime.spawn("run-quota", make_spec(echo_worker), parent_ceiling=ALL_TOOLS)
            self.assertTrue(receipt["ok"])
            ids.append(receipt["agent_id"])
        third = runtime.spawn("run-quota", make_spec(echo_worker), parent_ceiling=ALL_TOOLS)
        self.assertFalse(third["ok"])
        self.assertEqual(third["error_type"], "agent_limit_exceeded")
        self.assertEqual(runtime.export_run("run-quota")["spawned"], 2)
        runtime.collect("run-quota", ids, timeout=2)

    def test_concurrency_cap(self):
        runtime = make_runtime(max_concurrency=1, max_agents_per_branch=4)
        state = {"active": 0, "peak": 0}
        lock = threading.Lock()

        def worker(task, toolbox):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.08)
            with lock:
                state["active"] -= 1
            return {"status": "completed", "summary": "ok", "findings": []}

        ids = [runtime.spawn("run-conc", make_spec(worker), parent_ceiling=ALL_TOOLS)["agent_id"]
               for _ in range(2)]
        notes = runtime.collect("run-conc", ids, timeout=3)
        self.assertEqual(len(notes), 2)
        self.assertEqual(state["peak"], 1)
        self.assertEqual(runtime.export_run("run-conc")["peak_concurrency"], 1)

    def test_tool_permission_is_checked_at_spawn_and_at_call_time(self):
        # 1) 申请超出父级 ceiling 的工具：启动前就拒绝
        runtime = make_runtime()
        wide = ToolPolicy("wide", frozenset({"search_report", "bash"}))
        denied = runtime.spawn("run-perm", make_spec(echo_worker, tools=wide),
                               parent_ceiling=frozenset({"search_report"}))
        self.assertFalse(denied["ok"])
        self.assertEqual(denied["error_type"], "permission_denied")

        # 2) 启动时只给了 search_report，worker 却去调 query_graph：运行时按权限拒绝
        def sneaky_worker(task, toolbox):
            toolbox.call("query_graph", question="越权调用")
            return echo_worker(task, toolbox)

        receipt = runtime.spawn("run-perm", make_spec(sneaky_worker), parent_ceiling=ALL_TOOLS)
        self.assertTrue(receipt["ok"])
        note = runtime.collect("run-perm", [receipt["agent_id"]], timeout=2)[0]
        self.assertEqual(note["status"], "failed")
        self.assertEqual(note["error_type"], "permission_denied")
        audit = runtime.export_run("run-perm")["agents"][0]
        self.assertEqual(audit["steps_used"], 0)
        self.assertEqual(audit["tool_calls"][0]["error_type"], "permission_denied")

    def test_step_budget(self):
        runtime = make_runtime()

        def greedy_worker(task, toolbox):
            toolbox.call("search_report", query="第一次")
            toolbox.call("search_report", query="第二次")
            return {"status": "completed", "summary": "不应走到这里", "findings": []}

        receipt = runtime.spawn("run-budget", make_spec(greedy_worker, max_steps=1),
                                parent_ceiling=ALL_TOOLS)
        note = runtime.collect("run-budget", [receipt["agent_id"]], timeout=2)[0]
        self.assertEqual(note["status"], "budget_exhausted")
        self.assertEqual(note["error_type"], "budget_exhausted")
        self.assertEqual(note["usage"]["steps"], 1)
        audit = runtime.export_run("run-budget")["agents"][0]
        self.assertEqual(len(audit["tool_calls"]), 1)

    def test_timeout_is_closed_by_parent(self):
        runtime = make_runtime()

        def sleep_worker(task, toolbox):
            time.sleep(0.3)
            return {"status": "completed", "summary": "迟到的结果", "findings": []}

        receipt = runtime.spawn("run-timeout", make_spec(sleep_worker, timeout_s=0.05),
                                parent_ceiling=ALL_TOOLS)
        t0 = time.perf_counter()
        note = runtime.collect("run-timeout", [receipt["agent_id"]], timeout=1)[0]
        elapsed = time.perf_counter() - t0
        self.assertEqual(note["status"], "timeout")
        self.assertEqual(note["error_type"], "timeout")
        self.assertLess(elapsed, 0.25, "父级不能一直等一个卡住的子代理")
        time.sleep(0.35)  # 让迟到的线程跑完，它应被幂等收口忽略
        self.assertEqual(runtime.export_run("run-timeout")["agents"][0]["status"], "timeout")

    def test_worker_exception_and_malformed_result_are_isolated(self):
        runtime = make_runtime()

        def crash_worker(task, toolbox):
            raise RuntimeError("worker 崩了")

        def bad_result_worker(task, toolbox):
            return {"status": "completed", "summary": "x", "findings": "不是列表"}

        r1 = runtime.spawn("run-fail", make_spec(crash_worker), parent_ceiling=ALL_TOOLS)
        r2 = runtime.spawn("run-fail", make_spec(bad_result_worker), parent_ceiling=ALL_TOOLS)
        notes = runtime.collect("run-fail", [r1["agent_id"], r2["agent_id"]], timeout=2)
        by_id = {n["agent_id"]: n for n in notes}
        self.assertEqual(by_id[r1["agent_id"]]["status"], "failed")
        self.assertEqual(by_id[r1["agent_id"]]["error_type"], "worker_error")
        self.assertEqual(by_id[r2["agent_id"]]["status"], "failed")
        self.assertEqual(by_id[r2["agent_id"]]["error_type"], "invalid_result")

    def test_runs_have_separate_inboxes_and_quotas(self):
        runtime = make_runtime(max_agents_per_branch=1)

        def worker(task, toolbox):
            time.sleep(0.05)
            return {"status": "completed", "summary": task.instruction, "findings": []}

        a = runtime.spawn("run-a", make_spec(worker), parent_ceiling=ALL_TOOLS)
        b = runtime.spawn("run-b", make_spec(worker), parent_ceiling=ALL_TOOLS)
        self.assertTrue(a["ok"] and b["ok"])
        notes_a = runtime.collect("run-a", [a["agent_id"]], timeout=2)
        self.assertEqual([n["run_id"] for n in notes_a], ["run-a"])
        notes_b = runtime.collect("run-b", [b["agent_id"]], timeout=2)
        self.assertEqual([n["run_id"] for n in notes_b], ["run-b"])


class TeamIntegrationTests(unittest.TestCase):
    def test_default_flow_dispatches_subagents_and_keeps_results(self):
        record = run_team()
        self.assertEqual(record["flow"], "subagent")
        self.assertEqual([u["node"] for u in record["updates"]],
                         ["planner", "dispatcher", "collector", "analyst",
                          "writer", "reviewer", "writer", "reviewer"])
        final = record["final"]
        counts = {s: sum(1 for e in final["evidence"] if e["source"] == s)
                  for s in ("rag", "graph", "lookup")}
        self.assertEqual(counts, {"rag": 5, "graph": 9, "lookup": 6})
        self.assertEqual(len(final["numbers"]["items"]), 6)
        self.assertEqual(len(final["numbers"]["calcs"]), 5)
        self.assertEqual(final["loop_count"], 1)
        self.assertTrue(final["review"]["passed"])
        # 4 个回执、4 份完成通知；父状态里没有子代理的工具轨迹
        self.assertEqual(len(final["delegations"]), 4)
        self.assertTrue(all(d["event"] == "started" for d in final["delegations"]))
        self.assertEqual(len(final["notifications"]), 4)
        self.assertTrue(all(n["status"] == "completed" for n in final["notifications"]))
        self.assertTrue(all("tool_calls" not in n["result"] for n in final["notifications"]))
        modes = {d["context_mode"] for d in final["delegations"]}
        self.assertEqual(modes, {"snapshot", "blank"})
        audit = record["subagent_runs"]
        self.assertEqual(audit["spawned"], 4)
        self.assertEqual(audit["limits"]["max_depth"], 1)
        self.assertEqual(audit["limits"]["max_agents_per_branch"], 8)
        self.assertEqual(audit["limits"]["default_max_steps"], 6)
        self.assertTrue(all(a["status"] == "completed" for a in audit["agents"]))
        self.assertTrue(all(a["allowed_tools"] in (["search_report"], ["query_graph"])
                            for a in audit["agents"]))

    def test_refusal_still_runs_through_subagent_flow(self):
        record = run_team(question="太极股份 2025 年的营业收入是多少？")
        self.assertEqual(record["flow"], "subagent")
        self.assertEqual(len(record["updates"]), 6)
        self.assertTrue(record["final"]["draft"].strip().startswith("无法回答"))
        self.assertTrue(record["final"]["review"]["passed"])
        # 2025 年这个问题离线只拆出 1 个子问题：1 个年报代理 + 1 个图谱代理。
        self.assertEqual(len(record["final"]["delegations"]), 2)
        self.assertEqual(len(record["final"]["notifications"]), 2)
        self.assertEqual(record["subagent_runs"]["spawned"], 2)

    def test_legacy_parallel_baseline_still_works(self):
        record = run_team(delegation=False)
        self.assertEqual(record["flow"], "legacy")
        self.assertNotIn("subagent_runs", record)
        nodes = [u["node"] for u in record["updates"]]
        self.assertEqual(len(nodes), 8)
        self.assertEqual(nodes[0], "planner")
        # 两路检索并行，完成先后可能互换；其余顺序固定。
        self.assertEqual(set(nodes[1:3]), {"retriever_rag", "retriever_kg"})
        self.assertEqual(nodes[3:], ["analyst", "writer", "reviewer", "writer", "reviewer"])
        final = record["final"]
        counts = {s: sum(1 for e in final["evidence"] if e["source"] == s)
                  for s in ("rag", "graph", "lookup")}
        self.assertEqual(counts, {"rag": 5, "graph": 9, "lookup": 6})
        self.assertEqual(len(final["numbers"]["items"]), 6)
        self.assertEqual(len(final["numbers"]["calcs"]), 5)
        self.assertEqual(final["loop_count"], 1)
        self.assertTrue(final["review"]["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
