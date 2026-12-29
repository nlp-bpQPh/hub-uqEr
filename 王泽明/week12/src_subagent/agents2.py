"""主 agent + 并行 subagent"""
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

from react_loop2 import FunctionCallingAgent

MAIN_SYSTEM = """你是市场调研主分析师。你有 2 个工具：
- web_search(query)：联网搜索一次。仅用于单一事实可一次答出的问题
- dispatch_subagents(subtopics)：把多个侧面拆给子调研员并行调研，subtopics 是字符串数组（最多 3 个）

决策原则：
- 问题涉及 2 个及以上侧面（市场调研、竞品分析、行业分析、XX 概况/现状/趋势）时，
  调用 dispatch_subagents，把每个侧面写成一个子课题放进 subtopics（最多 3 个），不要自己连续调用 web_search
- 只有单一事实问题（如“2024年比亚迪销量”）才调用 web_search
- 收齐子调研结果后，综合成结构化报告

报告要求：分维度组织，每个要点带来源，末尾给结论与不确定性说明。
"""

WEB_SEARCH_PARAMS = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "搜索查询词"}},
    "required": ["query"],
}

DISPATCH_PARAMS = {
    "type": "object",
    "properties": {"subtopics": {
        "type": "array",
        "items": {"type": "string"},
        "description": "2~3 个独立子课题，每个是一个完整问题",
    }},
    "required": ["subtopics"],
}


def _web_search(args: dict, shared_state=None) -> str:
    """模拟搜索：不联网、不依赖搜索 API，只为演示 agent 循环。"""
    return f"【模拟搜索】关于「{args.get('query', '')}」：市场规模持续增长，竞争格局集中。"


WEB_SEARCH_TOOL = (_web_search, "联网搜索一次，参数是查询词", WEB_SEARCH_PARAMS)


def _dispatch_subagents(args: dict, shared_state=None) -> str:
    """dispatch_subagents 工具实现：每个子课题一个 agent，线程池并行。"""
    subtopics = (args.get("subtopics") or [])[:3]
    if not subtopics:
        return "未解析出子课题"
    shared_state = shared_state if shared_state is not None else {}
    shared_state.setdefault("subagents", {})

    def run_one(sid, topic):
        sub = FunctionCallingAgent(agent_name=sid,
                                   tools={"web_search": WEB_SEARCH_TOOL},
                                   max_steps=4)
        res = sub.run(topic)
        shared_state["subagents"][sid] = {"subtopic": topic, **res}
        return res

    subs = {f"sub_{uuid.uuid4().hex}": topic for topic in subtopics}
    with ThreadPoolExecutor(max_workers=len(subs)) as pool:
        futs = {pool.submit(run_one, sid, topic)
                for sid, topic in subs.items()}
        for fut in as_completed(futs):
            fut.result()

    return "并行调研完成：\n\n" + "\n\n".join(
        f"【{info['subtopic']}】\n{info['final_answer'][:500]}"
        for info in shared_state["subagents"].values())


def run_research(question: str) -> dict:
    """执行一次市场调研，返回 {final_answer, main_trace, subagents}。"""
    shared_state = {"subagents": {}}

    main = FunctionCallingAgent(
        agent_name="main",
        tools={
            "web_search": WEB_SEARCH_TOOL,
            "dispatch_subagents": (
                _dispatch_subagents,
                "派发多个子调研员并行调研，参数是子课题数组",
                DISPATCH_PARAMS,
            ),
        },
        max_steps=8,
        system_prompt=MAIN_SYSTEM,
    )
    result = main.run(question, shared_state=shared_state)
    return {
        "final_answer": result["final_answer"],
        "main_trace": result["trace"],
        "subagents": shared_state["subagents"],
    }


if __name__ == "__main__":
    r = run_research("2024年中国新能源汽车市场调研：销量规模、主要厂商竞争格局、政策趋势")
    print("主 agent:", [s["action"] for s in r["main_trace"]])
    for sid, info in r["subagents"].items():
        print(f"\n[{sid}] {info['subtopic']}")
        for s in info["trace"]:
            obs = (s.get("observation") or "")[:60].replace("\n", " ")
            print(f"  [{s['idx']}] {s['action']}: {s['thought'][:50]} | {obs}")
    print("\n报告:\n" + r["final_answer"][:200])
