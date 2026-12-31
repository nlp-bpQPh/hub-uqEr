"""
子代理派发演示：主代理把投研问题拆给子代理，子代理查完只交回结论。

用法（项目根目录）：
    python run_subagent_demo.py --live
    python run_subagent_demo.py --live --question "海康威视 2024 年营业收入和研发投入占比是多少？"
    python run_subagent_demo.py --live --json

需要环境变量（OpenAI 兼容接口）：
    LLM_API_KEY（或 DEEPSEEK_API_KEY）
    LLM_MODEL    默认 deepseek-flash
    LLM_BASE_URL 默认 https://api.deepseek.com

运行记录写到 outputs/logs/subagent_run.json。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.paths import LOGS  # noqa: E402

DEFAULT_QUESTION = ("对比太极股份与海康威视 2024 年的营业收入与研发投入占营业收入比例，"
                    "给出结论并标注出处。")


def run_demo(question: str, *, max_depth: int = 1, mode: str = "live",
             save: bool = True) -> dict:
    from multi_agent.subagent import ParentAgent, SubagentManager

    manager = SubagentManager(max_depth=max_depth)
    try:
        parent = ParentAgent(manager, mode=mode)
        record = parent.run(question)
    finally:
        manager.close()
    if save:
        record["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        LOGS.mkdir(parents=True, exist_ok=True)
        (LOGS / "subagent_run.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


def print_record(record: dict) -> None:
    print(f"问题：{record['question']}")
    print(f"状态：{record['status']}    主代理轮数：{record['parent']['rounds']}    "
          f"耗时：{record['elapsed_ms']} ms")
    print(f"\n主代理派发了 {len(record['subagents'])} 个子代理：")
    for s in record["subagents"]:
        usage = s.get("usage", {})
        print(f"  - {s['id']} [{s['agent_type']}/{s['context_mode']}] {s['status']}  "
              f"步数={s['steps']}  tokens={usage.get('prompt', 0)}+{usage.get('completion', 0)}")
        print(f"    任务：{s['task'][:100]}")
        if s["ok"]:
            first = str(s["content"]).splitlines()[0][:120]
            print(f"    结论：{first}…")
        else:
            print(f"    失败：{s['error_type']} {s['error']}")
    print(f"\n----- 最终答案 -----\n{record['final']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="harness 子代理派发演示")
    parser.add_argument("--live", action="store_true",
                        help="用真模型（必须；需要配置 LLM_API_KEY）")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="给主代理的问题")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON 记录")
    parser.add_argument("--max-depth", type=int, default=1,
                        help="最多派几层：0 禁止派发，1 主代理->子代理（默认）")
    args = parser.parse_args()
    if not args.live:
        parser.error("需要 --live（也可先用 python -m unittest discover -s tests 跑离线测试）")
    record = run_demo(args.question, max_depth=args.max_depth)
    if args.json:
        print(json.dumps(record, ensure_ascii=False, indent=1))
    else:
        print_record(record)
        print("\n记录已写入 outputs/logs/subagent_run.json")


if __name__ == "__main__":
    main()
