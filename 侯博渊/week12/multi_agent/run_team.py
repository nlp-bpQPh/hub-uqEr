"""
投研小组入口：跑一遍图，逐节点打印，写一份可回看的记录。

教学重点：
   1. multi-agent = 角色分工 + 共享状态 + 图上的边；
   2. 第十二周默认：dispatcher 派发研究子代理后立刻返回「已启动」，collector 等完成通知，
      只合并子代理交回的结构化结论；旧的两路并行检索保留为 --legacy；
   3. 审查不通过会退回重写，退回次数有上限——图不会无限循环；
   4. 问题可以是任意的：材料答不了时，小组会拒答并说明原因。

使用方式（在本项目根目录）：
   python multi_agent/run_team.py                    # 离线默认题，派发子代理
   python multi_agent/run_team.py --legacy           # 旧并行检索基线
   python multi_agent/run_team.py --live             # 真模型（需配置 LLM_API_KEY）
   python multi_agent/run_team.py --question "..."   # 换个问题
   python multi_agent/run_team.py --json             # 输出 JSON（页面服务用）
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.paths import LOGS  # noqa: E402

DEFAULT_QUESTION = "对比太极股份与海康威视 2024 年的营业收入与研发投入占营业收入比例，给出结论并标注出处。"

# 页面上的示例问题。expect 是给人看的预期：answer = 材料答得了，refuse = 应该拒答。
# 前四个练「换个问题也能答」，后三个练「答不了就拒答」——三条拒答各走一条不同的路：
#   年份不在语料里 / 要的是预测 / 菜单里没有这个行项目。
SAMPLE_QUESTIONS = [
    {"label": "营收与研发占比", "expect": "answer", "question": DEFAULT_QUESTION},
    {"label": "跨年研发投入", "expect": "answer",
     "question": "两家公司 2023 年和 2024 年的研发投入金额分别是多少？谁的研发投入增长更快？"},
    {"label": "单家资产与每股收益", "expect": "answer",
     "question": "海康威视 2024 年的总资产、归母净资产和基本每股收益是多少？"},
    {"label": "研发资本化", "expect": "answer", "question": "两家公司的研发投入资本化情况如何？"},
    {"label": "应拒答：2025 年", "expect": "refuse", "question": "太极股份 2025 年的营业收入是多少？"},
    {"label": "应拒答：预测明年", "expect": "refuse", "question": "哪家公司明年的营收增长更快？"},
    {"label": "应拒答：市盈率", "expect": "refuse", "question": "海康威视 2024 年的市盈率是多少？"},
]


def _jsonable(value):
    """LangGraph 返回的状态里可能有元组等类型，统一转成能写 JSON 的形状。"""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def run_team(*, live: bool = False, question: str = DEFAULT_QUESTION,
             delegation: bool = True, limits=None) -> dict:
    """
    跑一遍投研小组。

    delegation=True（默认）走第十二周的子代理流程：planner → dispatcher → collector → ...
    delegation=False 走旧的并行检索基线，保留作对照。
    limits 是 RuntimeLimits；不传统一时用 1 层 / 8 名额 / 并发 4 / 6 步 / 10 秒。
    """
    # 懒加载：langgraph 首次 import 可能要十几秒到一分钟，
    # 页面启动时只要示例问题（SAMPLE_QUESTIONS）不该被它卡住，所以放到真跑图时再 import。
    from multi_agent.delegation import DelegationRuntime
    from multi_agent.graph import (GRAPH_SPEC, GRAPH_SPEC_SUBAGENT, build_delegated_graph,
                                   build_graph)

    question = (question or "").strip() or DEFAULT_QUESTION
    runtime = None
    if delegation:
        runtime = DelegationRuntime(limits)
        graph = build_delegated_graph(offline=not live, runtime=runtime)
        graph_spec = GRAPH_SPEC_SUBAGENT
        run_id = f"run-{uuid.uuid4().hex[:12]}"
    else:
        graph = build_graph(offline=not live)
        graph_spec = GRAPH_SPEC
        run_id = ""
    config = {"configurable": {"thread_id": "demo-1"}}
    inputs = {"question": question, "run_id": run_id, "scope": {}, "analysis": {}, "plan": [],
              "delegations": [], "notifications": [], "evidence": [],
              "numbers": {"items": [], "calcs": []}, "draft": "", "review": {},
              "loop_count": 0, "log": []}

    updates = []
    for chunk in graph.stream(inputs, config=config, stream_mode="updates"):
        for node, delta in chunk.items():
            updates.append({
                "node": node,
                "delta": _jsonable(delta),
                "state": _jsonable(graph.get_state(config).values),
            })

    final = _jsonable(graph.get_state(config).values)
    record = {"question": question, "mode": "live" if live else "offline",
              "flow": "subagent" if delegation else "legacy",
              "graph": graph_spec, "updates": updates, "final": final}
    if runtime is not None:
        # 审计台账单独放顶层，不混进 final（父级共享状态）；页面用它展示完整轨迹。
        record["subagent_runs"] = _jsonable(runtime.export_run(run_id))
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "team_run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


def _print_subagent_audit(audit: dict | None) -> None:
    if not audit or not audit.get("agents"):
        print("子代理：本次未派发（legacy 基线流程）\n")
        return
    limits = audit.get("limits") or {}
    print(f"子代理台账：共启动 {audit.get('spawned')} 个，峰值并发 {audit.get('peak_concurrency')} 个；"
          f"上限 max_depth={limits.get('max_depth')}、"
          f"每支最多 {limits.get('max_agents_per_branch')} 个、"
          f"并发 {limits.get('max_concurrency')}、"
          f"每代理最多 {limits.get('default_max_steps')} 步 / "
          f"{limits.get('default_timeout_s')} 秒")
    print("（完整工具轨迹只留档在 subagent_runs，不进父级共享状态；父级只读完成通知里的最终结果）")
    for a in audit["agents"]:
        mode = "快照上下文" if a.get("context_mode") == "snapshot" else "空白上下文"
        tools = "、".join(a.get("allowed_tools") or []) or "（无）"
        summary = (a.get("result") or {}).get("summary") or a.get("error") or ""
        print(f"  {a.get('agent_id')} [{a.get('role')}] {mode} | 工具：{tools} | "
              f"层级 {a.get('depth')} | {a.get('status')} | "
              f"{a.get('steps_used')}/{a.get('max_steps')} 步 | {a.get('elapsed_ms')} ms | {summary}")
    print()


def print_record(record: dict) -> None:
    print(f"问题：{record['question']}\n模式：{record['mode']}\n")
    _print_subagent_audit(record.get("subagent_runs"))
    for i, u in enumerate(record["updates"], 1):
        print(f"第 {i} 步  [{u['node']}]")
        for line in u["delta"].get("log", []):
            print(f"    {line}")
    final = record["final"]
    verdict = "通过" if final["review"].get("passed") else "未通过"
    print(f"\n退回次数：{final['loop_count']}  审查：{verdict}")
    print("\n----- 最终稿 -----")
    print(final["draft"])


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph 投研小组")
    parser.add_argument("--live", action="store_true", help="用真模型（默认离线）")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="要问小组的问题")
    parser.add_argument("--legacy", action="store_true",
                        help="走旧的并行检索基线，不派发子代理（用于对照）")
    parser.add_argument("--max-depth", type=int, default=1, help="子代理最多派几层（0 表示禁止派发）")
    parser.add_argument("--max-agents", type=int, default=8, help="本支子代理最多共多少个")
    parser.add_argument("--max-concurrency", type=int, default=4, help="子代理同时最多跑几个")
    parser.add_argument("--max-steps", type=int, default=6, help="每个子代理最多调用几次工具")
    parser.add_argument("--timeout", type=float, default=10.0, help="每个子代理的超时秒数")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()
    if args.legacy:
        record = run_team(live=args.live, question=args.question, delegation=False)
    else:
        from multi_agent.delegation import RuntimeLimits
        try:
            limits = RuntimeLimits(
                max_depth=args.max_depth, max_agents_per_branch=args.max_agents,
                max_concurrency=args.max_concurrency, default_max_steps=args.max_steps,
                default_timeout_s=args.timeout,
            )
        except ValueError as e:
            parser.error(str(e))
        record = run_team(live=args.live, question=args.question, limits=limits)
    if args.json:
        print(json.dumps(record, ensure_ascii=False))
    else:
        print_record(record)
        print("\n记录已写入 outputs/logs/team_run.json")


if __name__ == "__main__":
    main()
