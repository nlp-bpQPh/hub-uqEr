"""
子代理能用的工具：全部只读。

工具白名单按预设（agent_type）分配；
    researcher -> 检索年报 / 查图谱 / 看材料清单
    analyst    -> 再加精确取数 + 安全计算器
    reviewer   -> 不给工具，只做核对
子代理永远拿不到 subagent 工具，所以默认只能派一层；即使将来把 manager 直接暴露出去，
depth 检查也会在 runtime 里再拦一次。
"""

from __future__ import annotations

import json
import time

from common import corpus
from tools import calc_tool, graph_tools, report_tools
from tools.base import err, ok

from .config import MAX_TOOL_CONTENT

# ------------------------------------------------------------------ 工具实现


def _shrink(text: str, limit: int = MAX_TOOL_CONTENT) -> str:
    text = str(text or "")
    return text if len(text) <= limit else f"{text[:limit]}\n…（工具结果已截断，原长 {len(text)} 字符）"


def _to_agent(res: dict) -> dict:
    """工具结果只保留模型需要的字段；统一形状，出错也不抛异常。"""
    out = {"ok": bool(res.get("ok")), "content": _shrink(res.get("content", "")),
           "error_type": res.get("error_type")}
    if res.get("latency_ms") is not None:
        out["latency_ms"] = res["latency_ms"]
    return out


def _check_company(company: str) -> str | None:
    if company and company not in corpus.companies():
        return f"company 必须是 {'、'.join(corpus.companies())} 之一，或留空"
    return None


def _check_year(year: str) -> str | None:
    if year and year not in corpus.years():
        return f"year 必须是 {'、'.join(corpus.years())} 之一，或留空"
    return None


def tool_list_corpus(args: dict) -> dict:
    t0 = time.perf_counter()
    data = {
        "companies": corpus.companies(),
        "years": corpus.years(),
        "line_items": list(corpus.LINE_ITEMS),
        "note": "取数时 item 必须原样使用 line_items 里的名字；金额保留原样，不要换算单位。",
    }
    return ok(json.dumps(data, ensure_ascii=False), t0, data=data)


def tool_search_report(args: dict) -> dict:
    t0 = time.perf_counter()
    query = str(args.get("query") or "").strip()
    company = str(args.get("company") or "").strip()
    year = str(args.get("year") or "").strip()
    if not query:
        return err("query 不能为空", "bad_args", t0)
    for msg in (_check_company(company), _check_year(year)):
        if msg:
            return err(msg, "bad_args", t0)
    return _to_agent(report_tools.search_report(query=query, company=company, year=year, top_k=3))


def tool_query_graph(args: dict) -> dict:
    t0 = time.perf_counter()
    question = str(args.get("question") or "").strip()
    year = str(args.get("year") or "").strip()
    if not question:
        return err("question 不能为空", "bad_args", t0)
    msg = _check_year(year)
    if msg:
        return err(msg, "bad_args", t0)
    return _to_agent(graph_tools.query_graph(question=question, year=year))


def tool_lookup_item(args: dict) -> dict:
    t0 = time.perf_counter()
    company = str(args.get("company") or "").strip()
    year = str(args.get("year") or "").strip()
    item = str(args.get("item") or "").strip()
    if not (company and year and item):
        return err("company / year / item 都不能为空", "bad_args", t0)
    for msg in (_check_company(company), _check_year(year)):
        if msg:
            return err(msg, "bad_args", t0)
    if item not in corpus.LINE_ITEMS:
        return err(f"item 只能从行项目菜单里选：{'、'.join(corpus.LINE_ITEMS)}", "bad_args", t0)
    found = corpus.lookup_item(company, year, item)
    if not found:
        return ok(f"材料里没有取到 {company} {year} 年的{item}；请如实说明缺口，不要补数字。", t0, data=None)
    data = {"company": company, "year": year, **found}
    content = (f"{company} {year} 年 {found['name']}：{found['value']}"
               f"（年报标签：{found['label']}，第{found['page']}页）")
    return ok(content, t0, data=data)


def tool_calculate(args: dict) -> dict:
    t0 = time.perf_counter()
    expression = str(args.get("expression") or "").strip()
    if not expression:
        return err("expression 不能为空", "bad_args", t0)
    if len(expression) > 200:
        return err("表达式过长（最多 200 字符）", "bad_args", t0)
    return _to_agent(calc_tool.calculate(expression))


# ------------------------------------------------------------------ 工具 schema（OpenAI function calling）
_TOOL_SPECS: dict[str, dict] = {
    "list_corpus": {
        "description": "查看材料里有哪些公司、年份和可用的行项目菜单。",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    "search_report": {
        "description": ("按关键词检索年报切片。返回带公司/年份/页码/章节的片段。"
                        "一次最多返回 3 段；查不到就如实说明。"),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "要查的关键词或子问题"},
                "company": {"type": "string", "description": "公司名（可选），如 太极股份、海康威视"},
                "year": {"type": "string", "description": "年份（可选），如 2023、2024"},
            },
            "required": ["query"],
        },
    },
    "query_graph": {
        "description": "查询控股/实际控制人等关系边（本地图谱，一跳）。",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "包含公司名或股票代码的问句"},
                "year": {"type": "string", "description": "年份（可选）"},
            },
            "required": ["question"],
        },
    },
    "lookup_item": {
        "description": ("按行项目菜单精确取数，返回原样数值、年报标签和页码。"
                        "item 必须来自菜单（可先调 list_corpus）。"),
        "parameters": {
            "type": "object",
            "properties": {
                "company": {"type": "string", "description": "公司名，如 太极股份"},
                "year": {"type": "string", "description": "年份，如 2024"},
                "item": {"type": "string", "description": "行项目显示名，如 营业收入、研发投入占营业收入比例"},
            },
            "required": ["company", "year", "item"],
        },
    },
    "calculate": {
        "description": "安全计算器：只支持数字与 + - * / // % ** 及括号，用于算比率/同比/差值。",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "算术表达式，如 100 * 2 / 3"}},
            "required": ["expression"],
        },
    },
}

TOOL_FUNCTIONS = {
    "list_corpus": tool_list_corpus,
    "search_report": tool_search_report,
    "query_graph": tool_query_graph,
    "lookup_item": tool_lookup_item,
    "calculate": tool_calculate,
}


def wire_tool(name: str) -> dict:
    """转成 OpenAI tools 列表里的形状。"""
    return {"type": "function", "function": {"name": name, **_TOOL_SPECS[name]}}


def wire_tools(names: list[str]) -> list[dict]:
    return [wire_tool(n) for n in names]


# ------------------------------------------------------------------ 预设（工具集 + 角色说明）
PRESETS: dict[str, dict] = {
    "researcher": {
        "role": "你擅长用关键词检索年报切片、用图谱查公司关系；负责把任务查清楚并给出带出处的结论。",
        "tools": ["list_corpus", "search_report", "query_graph"],
    },
    "analyst": {
        "role": ("你擅长按行项目菜单精确取数并用计算器算比率、同比和差值；"
                 "数值必须来自 lookup_item，不能自己写。"),
        "tools": ["list_corpus", "search_report", "lookup_item", "calculate"],
    },
    "reviewer": {
        "role": "你只做材料核对：根据任务中给出的结论与证据，检查数字、出处、覆盖范围和前瞻性表述。",
        "tools": [],
    },
}


def execute_tool(name: str, args: dict, allowed: list[str]) -> dict:
    """执行一个工具；白名单外、参数坏、工具内部抛异常，都返回标准报错而不中断循环。"""
    t0 = time.perf_counter()
    if name not in allowed:
        return err(f"工具 {name} 不在这个子代理的工具集里（可用：{'、'.join(allowed) or '无'}）",
                   "tool_not_allowed", t0)
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        return err(f"未知工具：{name}", "unknown_tool", t0)
    if not isinstance(args, dict):
        return err("工具参数应为 JSON 对象", "bad_args", t0)
    try:
        return fn(args)
    except Exception as e:  # 工具失败不能把子代理循环打崩
        return err(f"工具 {name} 执行失败：{type(e).__name__}: {e}", "tool_error", t0)
