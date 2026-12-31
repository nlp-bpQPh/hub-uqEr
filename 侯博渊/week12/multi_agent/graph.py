"""
把六个节点连成一张图。

第十二周默认图（build_delegated_graph）：
   planner → dispatcher（派发子代理，立刻返回）→ collector（等完成通知）→ analyst → writer → reviewer
   子代理在后台线程跑，不在主图里占节点；旧图（build_graph）保留作 --legacy 对照。

旧并行基线（build_graph）：
   planner → 两路检索（并行）→ analyst → writer → reviewer
   reviewer 之后是条件边：通过去 END，不通过回 writer。

两路检索并行、analyst 等两路都完成才跑——这是 LangGraph 自动保证的：
   一个节点有多条入边时，它会等所有入边都到齐。
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .delegation import DelegationRuntime
from .delegation_nodes import make_collector, make_dispatcher
from .nodes import (make_analyst, make_planner, make_writer, retriever_kg, retriever_rag,
                    reviewer, route_after_review)
from .state import TeamState

# 给页面画图用的拓扑（节点名与 add_node 的名字一一对应）
GRAPH_SPEC = {
    "nodes": [
        {"id": "planner", "label": "规划", "desc": "把问题拆成子问题"},
        {"id": "retriever_rag", "label": "年报检索", "desc": "按子问题查年报，只回结论与出处"},
        {"id": "retriever_kg", "label": "图谱检索", "desc": "查控股关系"},
        {"id": "analyst", "label": "分析", "desc": "按表头取数并计算"},
        {"id": "writer", "label": "撰稿", "desc": "写结论，每条带出处"},
        {"id": "reviewer", "label": "审查", "desc": "规则核对，不通过就退回"},
    ],
    "edges": [
        {"from": START, "to": "planner"},
        {"from": "planner", "to": "retriever_rag"},
        {"from": "planner", "to": "retriever_kg"},
        {"from": "retriever_rag", "to": "analyst"},
        {"from": "retriever_kg", "to": "analyst"},
        {"from": "analyst", "to": "writer"},
        {"from": "writer", "to": "reviewer"},
        {"from": "reviewer", "to": END, "label": "通过"},
        {"from": "reviewer", "to": "writer", "label": "退回"},
    ],
}

# 第十二周默认流程：原来的两路并行检索换成「主代理派发两个研究子代理」。
# 图节点数仍是 6 个（规划 / 派发 / 收集 / 分析 / 撰稿 / 审查），退回边不变。
GRAPH_SPEC_SUBAGENT = {
    "nodes": [
        {"id": "planner", "label": "规划", "desc": "把问题拆成子问题"},
        {"id": "dispatcher", "label": "派发子代理", "desc": "启动研究子代理，立刻返回回执"},
        {"id": "collector", "label": "收集通知", "desc": "等完成通知，只合并最终结论"},
        {"id": "analyst", "label": "分析", "desc": "按表头取数并计算"},
        {"id": "writer", "label": "撰稿", "desc": "写结论，每条带出处"},
        {"id": "reviewer", "label": "审查", "desc": "规则核对，不通过就退回"},
    ],
    "edges": [
        {"from": START, "to": "planner"},
        {"from": "planner", "to": "dispatcher"},
        {"from": "dispatcher", "to": "collector"},
        {"from": "collector", "to": "analyst"},
        {"from": "analyst", "to": "writer"},
        {"from": "writer", "to": "reviewer"},
        {"from": "reviewer", "to": END, "label": "通过"},
        {"from": "reviewer", "to": "writer", "label": "退回"},
    ],
}


def build_graph(offline: bool = True):
    """旧基线：两路检索并行跑。offline=True 时需要模型的节点用预设结果。"""
    g = StateGraph(TeamState)
    g.add_node("planner", make_planner(offline))
    g.add_node("retriever_rag", retriever_rag)
    g.add_node("retriever_kg", retriever_kg)
    g.add_node("analyst", make_analyst(offline))
    g.add_node("writer", make_writer(offline))
    g.add_node("reviewer", reviewer)

    g.add_edge(START, "planner")
    g.add_edge("planner", "retriever_rag")
    g.add_edge("planner", "retriever_kg")
    g.add_edge("retriever_rag", "analyst")
    g.add_edge("retriever_kg", "analyst")
    g.add_edge("analyst", "writer")
    g.add_edge("writer", "reviewer")
    g.add_conditional_edges("reviewer", route_after_review, {"end": END, "writer": "writer"})

    # 检查点：每跑完一个节点存一次。同一个 thread_id 可以取回任意时刻的状态，也能断点续跑。
    return g.compile(checkpointer=MemorySaver())


def build_delegated_graph(offline: bool = True, runtime: DelegationRuntime | None = None):
    """
    第十二周默认图：planner → dispatcher（派发子代理，立刻返回）→ collector（等完成通知）
    → analyst → writer → reviewer。

    runtime 由 run_team 创建并持有，运行结束后用它导出子代理审计台账；
    不传则在这里新建一个默认配置的 runtime。
    """
    runtime = runtime or DelegationRuntime()
    g = StateGraph(TeamState)
    g.add_node("planner", make_planner(offline))
    g.add_node("dispatcher", make_dispatcher(runtime))
    g.add_node("collector", make_collector(runtime))
    g.add_node("analyst", make_analyst(offline))
    g.add_node("writer", make_writer(offline))
    g.add_node("reviewer", reviewer)

    g.add_edge(START, "planner")
    g.add_edge("planner", "dispatcher")
    g.add_edge("dispatcher", "collector")
    g.add_edge("collector", "analyst")
    g.add_edge("analyst", "writer")
    g.add_edge("writer", "reviewer")
    g.add_conditional_edges("reviewer", route_after_review, {"end": END, "writer": "writer"})
    return g.compile(checkpointer=MemorySaver())
