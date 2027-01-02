"""week15 · 行程规划型 Agent（Trip Planning Agent）

一条请求的完整链路：

   自然语言 → ① 意图解析(TripRequest) → ② 主 Agent 拆解 →
   ③ 4 个子 Agent 并行 → ④ 主 Agent 汇总 → 行程方案

它不绑定「上海→三亚」这个例子：任意 origin/destination/date 都能走这套流程。
"""
from __future__ import annotations

import time

from agents.llm import DeepSeek
from agents.request_parser import TripRequest, parse_request
from agents.supervisor import Supervisor


class TripPlanAgent:
    """行程规划型 Agent 的门面：解析需求 → 交 Supervisor → 返回最终行程。"""

    def __init__(self, llm=None, verbose: bool = True):
        self.llm = llm or DeepSeek()
        self.verbose = verbose
        self.supervisor = Supervisor(llm=self.llm, verbose=verbose)

    def parse(self, task: str) -> TripRequest:
        return parse_request(task, self.llm)

    def run(self, task: str) -> dict:
        t0 = time.time()
        req = self.parse(task)
        if self.verbose:
            print("[TripAgent] ① 需求解析（DeepSeek）：")
            print("   " + req.summary())

        out = self.supervisor.run(task, request=req)
        out["request"] = req.to_dict()
        out["total_elapsed_s"] = round(time.time() - t0, 1)
        return out

    # ---- 结构化快捷入口（CLI --origin 等走这里） ----
    def run_structured(self, origin: str, destination: str, date: str) -> dict:
        task = f"规划 {date} 从「{origin}」到「{destination}」的行程"
        return self.run(task)
