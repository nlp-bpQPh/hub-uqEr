"""
两个研究子代理的实现，以及把它们打包成 SubagentSpec 的工厂。

它们和旧并行检索节点做同一件事（查年报 / 查图谱），但这次是作为「被派出去的子代理」：
    - 年报检索子代理用 snapshot 上下文：复制规划节点完成的 question/scope/plan；
    - 图谱检索子代理用 blank 上下文：不带父级对话，任务说明里把问题、公司、年份写全；
    - 两个 worker 都只通过 SubagentToolbox 调工具，权限、步数、超时由 harness 检查；
    - 交回的是 {summary, findings} 结构化结果，不是整个内部过程的流水账。
"""

from __future__ import annotations

import copy

from .delegation import (
    CONTEXT_BLANK,
    CONTEXT_SNAPSHOT,
    BudgetExceeded,
    RuntimeLimits,
    SubagentSpec,
    SubagentTask,
    SubagentToolbox,
    ToolPolicy,
)
from .research import MAX_EVIDENCE, best_line

# 工具预设：按角色给最小可用集合。父级 ceiling 是这两个工具的全集，子代理只能取其子集。
REPORT_POLICY = ToolPolicy("report_researcher", frozenset({"search_report"}))
GRAPH_POLICY = ToolPolicy("graph_researcher", frozenset({"query_graph"}))
ROOT_CEILING = frozenset({"search_report", "query_graph"})


def rag_researcher(task: SubagentTask, toolbox: SubagentToolbox) -> dict:
    """年报检索子代理：只回答分给它的那一个子问题。"""
    context = task.context or {}
    scope = context.get("scope") or task.payload.get("scope") or {}
    companies = list(scope.get("companies") or [])
    years = [str(y) for y in (scope.get("years") or [])]
    line = str(task.payload.get("subquestion") or "").strip()
    limit = int(task.payload.get("limit") or MAX_EVIDENCE)
    items: list[dict] = []
    seen: set[tuple] = set()
    truncated = False
    try:
        for company in companies:
            for year in years:
                if len(items) >= limit:
                    break
                res = toolbox.call("search_report", query=line, company=company, year=year, top_k=3)
                for hit in (res.get("data") or [])[:2]:
                    text = best_line(hit["text"], line)
                    key = (hit["company"], hit["year"], hit["page"], text)
                    if not text or key in seen:      # 不同公司/年份可能命中同一行，去重
                        continue
                    seen.add(key)
                    items.append({
                        "source": "rag", "company": hit["company"], "year": hit["year"],
                        "page": hit["page"], "section": hit["section"], "text": text,
                    })
                    if len(items) >= limit:
                        break
    except BudgetExceeded:
        truncated = True
    brief = line[:30] + ("…" if len(line) > 30 else "")
    if truncated:
        summary = (f"年报检索「{brief}」：达到步数上限 {toolbox.max_steps}，"
                   f"只交回已拿到的 {len(items)} 条片段（只留结论与出处）")
    else:
        summary = f"年报检索「{brief}」：拿到 {len(items)} 条片段（只留结论与出处）"
    return {
        "status": "budget_exhausted" if truncated else "completed",
        "summary": summary, "findings": items, "truncated": truncated,
        "error_type": "budget_exhausted" if truncated else None,
        "error": f"工具调用达到上限 {toolbox.max_steps}" if truncated else None,
    }


def kg_researcher(task: SubagentTask, toolbox: SubagentToolbox) -> dict:
    """图谱检索子代理：查控股 / 实际控制关系。blank 模式下只靠显式 payload。"""
    question = str(task.payload.get("question") or "")
    scope = task.payload.get("scope") or {}
    companies = list(scope.get("companies") or [])
    years = [str(y) for y in (scope.get("years") or [])]
    limit = int(task.payload.get("limit") or MAX_EVIDENCE)
    # 问题可能只说「两家公司」：把范围里的公司名补进去，图谱实体才认得出来。
    text = question + " " + " ".join(companies)
    items: list[dict] = []
    seen: set[tuple] = set()
    truncated = False
    try:
        for year in years:
            if len(items) >= limit:
                break
            res = toolbox.call("query_graph", question=text, year=year)
            for e in res.get("data") or []:
                key = (e["src"], e["rel"], e["dst"], e["year"])
                if key in seen:
                    continue
                seen.add(key)
                items.append({
                    "source": "graph", "company": e["doc"], "year": e["year"], "page": e["page"],
                    "section": e["rel"], "rel": e["rel"], "src": e["src"], "dst": e["dst"],
                    "text": f"{e['src']} -[{e['rel']}]-> {e['dst']}；证据：{e['evidence'][:60]}",
                })
                if len(items) >= limit:
                    break
    except BudgetExceeded:
        truncated = True
    if truncated:
        summary = (f"图谱检索：达到步数上限 {toolbox.max_steps}，"
                   f"只交回已拿到的 {len(items)} 条关系边")
    else:
        summary = f"图谱检索：拿到 {len(items)} 条关系边"
    return {
        "status": "budget_exhausted" if truncated else "completed",
        "summary": summary, "findings": items, "truncated": truncated,
        "error_type": "budget_exhausted" if truncated else None,
        "error": f"工具调用达到上限 {toolbox.max_steps}" if truncated else None,
    }


def build_research_specs(question: str, plan: list[str], scope: dict,
                         limits: RuntimeLimits) -> list[SubagentSpec]:
    """为一次主流程运行生成子代理规格：每个子问题一个年报检索代理 + 一个图谱代理。"""
    companies = "、".join(scope.get("companies") or [])
    years = "、".join(str(y) for y in (scope.get("years") or []))
    specs: list[SubagentSpec] = []
    for i, line in enumerate(plan, 1):
        text = str(line).strip()
        if not text:
            continue
        specs.append(SubagentSpec(
            role="年报检索子代理",
            task=(f"回答子问题 {i}：{text}。范围：{companies}（{years} 年）。"
                  f"只把结论行与出处交回，不返回原文整段。"),
            worker=rag_researcher,
            tools=REPORT_POLICY,
            context_mode=CONTEXT_SNAPSHOT,
            payload={"subquestion": text, "limit": MAX_EVIDENCE},
            max_steps=limits.default_max_steps,
            timeout_s=limits.default_timeout_s,
        ))
    specs.append(SubagentSpec(
        role="图谱检索子代理",
        task=(f"查询 {companies} 在 {years} 年的控股 / 实际控制关系。"
              f"用户问题：{question}。只返回关系结论与证据。"),
        worker=kg_researcher,
        tools=GRAPH_POLICY,
        context_mode=CONTEXT_BLANK,
        payload={"question": question, "scope": copy.deepcopy(scope), "limit": MAX_EVIDENCE},
        max_steps=limits.default_max_steps,
        timeout_s=limits.default_timeout_s,
    ))
    return specs
