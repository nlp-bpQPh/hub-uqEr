"""
把子代理内核接进 LangGraph 的两个节点：dispatcher（派发）与 collector（收通知）。

    planner → dispatcher ──(立刻返回「已启动」回执)──→ collector
                                                        │ 等完成通知，只合并最终结论
                                                        ▼
                                       analyst → writer → reviewer

dispatcher 不等待子代理跑完；collector 才阻塞等待完成通知。两者是两个独立的图节点，
所以页面回放时能清楚看到「派发」与「回收」是两个时刻。
"""

from __future__ import annotations

import copy
import uuid

from .delegation import CONTEXT_SNAPSHOT, DelegationRuntime
from .research import MAX_EVIDENCE
from .subagent_workers import ROOT_CEILING, build_research_specs


def make_dispatcher(runtime: DelegationRuntime):
    def dispatcher(state: dict) -> dict:
        run_id = state.get("run_id") or f"run-{uuid.uuid4().hex[:10]}"
        runtime.begin_run(run_id)
        limits = runtime.limits_for(run_id)
        question = state["question"].strip()
        scope = state["scope"]
        plan = list(state["plan"])
        specs = build_research_specs(question, plan, scope, limits)

        # 已完成轮次的只读快照：只有规划阶段产出的东西，不含之后的稿子/审查。
        # runtime 会为每个 snapshot 子代理再深拷贝一份，子代理改自己的副本不影响父级。
        snapshot = {"question": question, "scope": copy.deepcopy(scope), "plan": list(plan)}
        receipts: list[dict] = []
        for spec in specs:
            context = snapshot if spec.context_mode == CONTEXT_SNAPSHOT else None
            receipts.append(runtime.spawn(
                run_id, spec, parent_depth=0, parent_ceiling=ROOT_CEILING, context=context,
            ))

        started = [r for r in receipts if r.get("ok")]
        rejected = [r for r in receipts if not r.get("ok")]
        rag = sum(1 for r in started if r.get("preset") == "report_researcher")
        kg = sum(1 for r in started if r.get("preset") == "graph_researcher")
        log = [f"派发：已启动 {len(started)} 个子代理（年报检索 {rag} 个·快照上下文，"
               f"图谱检索 {kg} 个·空白上下文），立即返回启动回执"]
        for r in rejected:
            log.append(f"派发被拒绝：{r.get('error_type')}：{r.get('error')}")
        return {"run_id": run_id, "delegations": receipts, "log": log}

    return dispatcher


def make_collector(runtime: DelegationRuntime):
    def collector(state: dict) -> dict:
        run_id = state.get("run_id") or ""
        receipts = state.get("delegations") or []
        expected = [r["agent_id"] for r in receipts if r.get("ok") and r.get("agent_id")]
        notifications = runtime.collect(run_id, expected)

        evidence: list[dict] = []
        seen: set[tuple] = set()
        counts = {"rag": 0, "graph": 0}
        degraded: list[dict] = []
        for note in sorted(notifications, key=lambda n: n.get("seq", 0)):
            if note.get("status") not in ("completed", "budget_exhausted"):
                degraded.append(note)
                continue
            result = note.get("result") or {}
            for finding in result.get("findings") or []:
                if not isinstance(finding, dict):
                    continue
                source = finding.get("source")
                if source not in counts or counts[source] >= MAX_EVIDENCE:
                    continue
                if source == "rag":
                    key = (source, finding.get("company"), finding.get("year"),
                           finding.get("page"), finding.get("text"))
                else:
                    key = (source, finding.get("src"), finding.get("rel"),
                           finding.get("dst"), finding.get("year"))
                if key in seen:
                    continue
                seen.add(key)
                counts[source] += 1
                evidence.append(finding)

        received = len(notifications)
        failed = len(degraded)
        log = [f"回收：收到 {received}/{len(expected)} 份完成通知（失败/超时 {failed}），"
               f"合并 {len(evidence)} 条证据（年报 {counts['rag']}、图谱 {counts['graph']}；"
               f"只含结论与出处，不含子代理内部轨迹）"]
        for note in degraded:
            log.append(f"子代理 {note.get('agent_id')} {note.get('role')} 未交付结果："
                       f"{note.get('error_type')}：{note.get('error')}")
        return {"notifications": notifications, "evidence": evidence, "log": log}

    return collector
