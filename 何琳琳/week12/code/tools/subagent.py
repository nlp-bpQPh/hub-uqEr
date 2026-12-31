"""子 agent：父 agent 派一个任务出去，只拿回它的结论，不拿回它的过程。"""
import json
import os
import time

from common import llm_client

# 子 agent 只准用这三个工具；"delegate_task" 不在里面 = 它不能再派子代理（防无限套娃）
CHILD_TOOLS = ("web_search", "fetch_page", "query_graph")

SUB_SYSTEM = """你是子代理，只做一件事：完成下面这个查证任务，然后给出结论。
规则：
1. 只输出结论 + 出处（URL 或 页码），不要复述任务、不要解释过程；
2. 查不到就写"查不到"，绝对不要编；
3. 最多用 {max_steps} 步工具调用。"""


def _child_tools():
    # 注册表里的工具定义，过滤出一个子集给子 agent 看
    from tools import registry
    return [s for s in registry.get_python_schema()
            if s["function"]["name"] in CHILD_TOOLS]


def delegate_task(task: str, max_steps: int = 4) -> dict:
    """父 agent 调这个函数，等于"派一个下属去查"。返回值沿用项目统一格式。"""
    try:  # ← 新增：模型可能把 4 写成 "4"
        max_steps = max(1, int(max_steps or 4))
    except (TypeError, ValueError):
        max_steps = 4
    t0 = time.perf_counter()

    # 深度闸：只允许一层。父级运行时 SUBAGENT_DEPTH=0，子级里面若再想派就被拦住
    depth = int(os.getenv("SUBAGENT_DEPTH", "0") or 0)
    if depth >= 1:
        return {"ok": False, "content": "子代理最多一层，不能再派子代理",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    from tools import registry     # 放函数里 import：放文件顶部会和 registry.py 互相导入
    os.environ["SUBAGENT_DEPTH"] = "1"
    try:
        messages = [
            {"role": "system", "content": SUB_SYSTEM.format(max_steps=max_steps)},
            {"role": "user", "content": task},          # 只给任务，不给父级聊天记录
        ]
        tools = _child_tools()
        used, steps, answer = [], 0, ""
        tokens = {"prompt": 0, "completion": 0}

        while steps < max_steps:
            msg, usage = llm_client.chat(messages, tools=tools, temperature=0.0)
            for k in tokens:
                tokens[k] += int((usage or {}).get(k, 0))

            calls = getattr(msg, "tool_calls", None) or []
            if not calls:                               # 不再调工具 = 它想收尾了
                answer = (msg.content or "").strip()
                break

            messages.append({
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [{"id": c.id, "type": "function",
                                "function": {"name": c.function.name,
                                             "arguments": c.function.arguments}} for c in calls],
            })
            for c in calls:
                steps += 1
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                res = registry.dispatch(c.function.name, args)   # 复用父级同一套工具执行
                used.append(c.function.name)
                messages.append({"role": "tool", "tool_call_id": c.id,
                                 "content": (res.get("content") or "")[:2000]})
    finally:
        os.environ["SUBAGENT_DEPTH"] = str(depth)   # 还原，不影响父级后面的行为

    # 步数用尽但没收到结论：再要一次「只总结、不带工具」的收尾。
    # 不加这一步的话，max_steps=3 就等于「调 3 次工具、永远没机会说话」，
    # 每次都会以 timeout 收场——工具用满了恰恰是最需要它开口总结的时候。
    if not answer:
        msg, usage = llm_client.chat(
            messages + [{"role": "user",
                         "content": "步数已用完，不要再调工具。基于上面已经拿到的材料直接给结论；"
                                    "材料不足就明确说缺什么，不要编造。"}],
            tools=None, temperature=0.0,
        )
        for k in tokens:
            tokens[k] += int((usage or {}).get(k, 0))
        answer = (msg.content or "").strip()

    ms = int((time.perf_counter() - t0) * 1000)
    if not answer:
        answer = "（子代理在步数内没得出结论）"
        return {"ok": False, "error_type": "timeout", "latency_ms": int((time.perf_counter() - t0) * 1000),
                "content": f"子代理用了 {steps} 步仍未给出结论，请自己查或换个更明确的任务描述。",
                "data": {"answer": "", "steps": steps, "tools_used": used, "tokens": tokens,
                         "delegated": True}}

    # 成功路径：子代理给出了结论。
    # 注意这里必须显式 return——少了它，函数返回 None，父级 react.py 第 172 行
    # 的 res.get("content") 会抛 AttributeError，整条 Agent 循环直接崩。
    return {
        "ok": True,
        "content": f"子代理用了 {steps} 步，结论：{answer}"[:1200],
        "error_type": None,
        "latency_ms": ms,
        "data": {"answer": answer, "steps": steps, "tools_used": used, "tokens": tokens,
                 "delegated": True},
    }
