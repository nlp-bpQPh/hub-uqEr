"""week12 · 行程规划型 Agent（Supervisor + 4 并行子 Agent）

三种用法：
    python main.py                                   # 默认示例：12-31 上海森兰花园城 → 三亚鹿回头
    python main.py "12月31日从上海森兰花园城到三亚鹿回头风景区"
    python main.py --origin 上海森兰花园城 --destination 三亚鹿回头风景区 --date 2026-12-31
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

import config                        # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="week12 行程规划型 Agent")
    ap.add_argument("task", nargs="?", default=None, help="自然语言需求")
    ap.add_argument("--origin")
    ap.add_argument("--destination")
    ap.add_argument("--date", default=None)
    ap.add_argument("--out", default=None, help="输出目录（默认 outputs/）")
    a = ap.parse_args()

    if a.origin and a.destination:
        task = f"规划 {a.date or config.DEFAULT_DATE} 从「{a.origin}」到「{a.destination}」的行程"
    else:
        task = a.task or config.DEFAULT_TASK
    if a.date:
        config.DEFAULT_DATE = a.date

    from agents.trip_agent import TripPlanAgent

    try:
        agent = TripPlanAgent(verbose=True)
    except RuntimeError as e:
        print(f"❌ {e}")
        print("   → echo 'DEEPSEEK_API_KEY=sk-xxx' > week12/.env  然后重跑")
        return

    result = agent.run(task)

    outdir = Path(a.out) if a.out else config.OUTPUT_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    jp = outdir / f"plan_{stamp}.json"
    mp = outdir / f"plan_{stamp}.md"
    jp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    mp.write_text(result["final"], encoding="utf-8")
    (outdir / "latest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "latest.md").write_text(result["final"], encoding="utf-8")

    print("\n" + "=" * 72)
    print(result["final"])
    print("\n" + "=" * 72)
    print(f"已保存: {mp} / {jp}")
    print("LLM 调用统计:", result["llm_stats"])
    print("需求解析:", result.get("request"))


if __name__ == "__main__":
    main()
