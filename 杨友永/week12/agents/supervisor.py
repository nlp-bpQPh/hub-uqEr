"""主 Agent（Supervisor）：接收任务 → LLM 拆解 → 并行派发子 Agent → 汇总结案。"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from agents.flight_agent import FlightAgent
from agents.ground_agent import GroundAgent
from agents.llm import DeepSeek
from agents.weather_agent import WeatherAgent
from agents.train_agent import TrainAgent


def default_plan(date: str) -> list[dict]:
    """兜底拆解（LLM 拆分失败时用）。"""
    return [
        {"id": 1, "agent": "weather", "title": f"查询 {date} 上海、三亚的天气",
         "params": {"cities": ["上海", "三亚"], "date": date}},
        {"id": 2, "agent": "ground", "title": "规划 上海森兰花园城 → 上海浦东国际机场 的地面交通",
         "params": {"origin": "上海森兰花园城", "destination": "上海浦东国际机场",
                    "city": "上海", "date": date}},
        {"id": 3, "agent": "flight", "title": "查询 上海浦东国际机场 → 三亚凤凰国际机场 的航班",
         "params": {"origin_kw": "浦东", "dest_kw": "凤凰", "date": date}},
        {"id": 4, "agent": "ground", "title": "规划 三亚凤凰国际机场 → 三亚鹿回头风景区 的地面交通",
         "params": {"origin": "三亚凤凰国际机场", "destination": "三亚鹿回头风景区",
                    "city": "三亚", "date": date}},
    ]


def _airport_keyword(airport: str, city: str) -> str:
    """「上海浦东国际机场」+ 城市「上海」 → 「浦东国际机场」→ 用到航班检索的机场关键词。"""
    name = airport or ""
    if city and name.startswith(city):
        name = name[len(city):]
    return name.strip() or airport


def build_plan(req) -> list[dict]:
    """根据 TripRequest 生成默认拆解（LLM 拆解失败 / 无 request 时兜底，也可直接用）。"""
    date = req.date or config.DEFAULT_DATE
    cities = list(dict.fromkeys([c for c in (req.origin_city, req.destination_city) if c]))
    cities = cities or ["上海", "三亚"]

    tasks = [{"agent": "weather", "title": f"查询 {date} {'、'.join(cities)} 的天气",
              "params": {"cities": cities, "date": date}}]
    cross_city = bool(req.origin_city and req.destination_city
                      and req.origin_city != req.destination_city)

    if cross_city:
        # 跨城：不是只有飞机 —— 同时查 12306 高铁/动车
        if req.need_flight and req.origin_airport and req.destination_airport:
            tasks.append({"agent": "ground",
                          "title": f"规划 {req.origin} → {req.origin_airport} 的地面交通",
                          "params": {"origin": req.origin, "destination": req.origin_airport,
                                     "city": req.origin_city, "date": date}})
            tasks.append({"agent": "flight",
                          "title": f"查询 {req.origin_airport} → {req.destination_airport} 的航班",
                          "params": {"origin_kw": _airport_keyword(req.origin_airport, req.origin_city),
                                     "dest_kw": _airport_keyword(req.destination_airport, req.destination_city),
                                     "origin_city": req.origin_city,
                                     "destination_city": req.destination_city,
                                     "date": date}})
            tasks.append({"agent": "train",
                          "title": f"查询 {req.origin_city} → {req.destination_city} 的火车/高铁",
                          "params": {"origin_city": req.origin_city,
                                     "destination_city": req.destination_city, "date": date}})
            tasks.append({"agent": "ground",
                          "title": f"规划 {req.destination_airport} → {req.destination} 的地面交通",
                          "params": {"origin": req.destination_airport, "destination": req.destination,
                                     "city": req.destination_city, "date": date}})
        else:
            # 不坐飞机或没有机场信息：仍查高铁，并给一个地面直达选项
            tasks.append({"agent": "train",
                          "title": f"查询 {req.origin_city} → {req.destination_city} 的火车/高铁",
                          "params": {"origin_city": req.origin_city,
                                     "destination_city": req.destination_city, "date": date}})
            tasks.append({"agent": "ground",
                          "title": f"规划 {req.origin} → {req.destination} 的地面交通（自驾/打车）",
                          "params": {"origin": req.origin, "destination": req.destination,
                                     "city": req.origin_city, "date": date}})
    else:
        tasks.append({"agent": "ground",
                      "title": f"规划 {req.origin} → {req.destination} 的地面交通",
                      "params": {"origin": req.origin, "destination": req.destination,
                                 "city": req.origin_city, "date": date}})
    for i, t in enumerate(tasks, 1):
        t["id"] = i
    return tasks


PLAN_PROMPT = """你是总规划 Agent（Supervisor）。用户任务：
{task}

你可以把任务并行派发给这些子 Agent：
- weather：查天气。params: {{"cities": ["上海","三亚"], "date": "YYYY-MM-DD"}}
- ground：地面交通（时长/费用/风险）。params: {{"origin": "...", "destination": "...", "city": "上海|三亚", "date": "YYYY-MM-DD"}}
- flight：航班时刻（含时间/参考票价）。params: {{"origin_kw": "浦东国际机场", "dest_kw": "凤凰国际机场", "origin_city": "上海", "destination_city": "三亚", "date": "YYYY-MM-DD"}}
- train：12306 火车/高铁时刻（含余票、参考票价估算）。params: {{"origin_city": "上海", "destination_city": "成都", "date": "YYYY-MM-DD"}}

请把任务拆成 JSON 数组（只要 JSON）：
- 跨城：共 5 个 = 1 weather（出发城市+到达城市）+ 1 ground（出发地→出发机场）+ 1 flight（出发机场→到达机场）
  + 1 train（出发城市→到达城市，12306 高铁/动车）+ 1 ground（到达机场→目的地）。
  **两个城市之间不只有飞机**，flight 和 train 都要派。
- 同城：1 weather + 1 ground（origin→destination）。

每个子任务字段：id、agent（weather|ground|flight|train）、title、params（按上面 schema）。
日期用 YYYY-MM-DD。"""


SYNTH_PROMPT = """你是总规划 Agent，请基于子 Agent 返回的信息，产出最终的出行行程方案（Markdown，中文）。

注意：**两个城市之间的城际交通不只有飞机** —— flight 子 Agent 给了航班，train 子 Agent 给了 12306 高铁/动车。
必须把两者都写进「城际交通对比」（时长、票价、出发/到达时刻、风险），并说明推荐哪一个及理由（例如 5 小时以内高铁可能更省时省事；长途高铁耗时久则飞机更优）。

用户任务：{task}

子 Agent 返回结果（JSON）：
{results}

请输出结构完整的行程方案，必须包含：

## 一、行程总览
## 二、时间线（表格：时间 | 事项 | 说明）
   - 从早上起床/出门开始：起床 → 出门 → 前往机场 → 值机安检 → 登机 → 航班 → 到达 → 前往景区
   - 国内航班提前 2 小时到机场；用子 Agent 给的交通时长倒推出出门/起床时间
   - 用推荐的城际方式（flight 的 recommended 航班 或 train 推荐车次）；若推荐坐高铁，时间线要改成去火车站/高铁站
## 三、地面交通方案对比（表格：方式 | 时长 | 费用 | 风险）
## 四、城际交通：航班 vs 高铁（对比表 + 各自候选：时刻/车次/时长/票价）
## 五、天气与穿着建议
## 六、风险与备选方案（最晚出发、改签等）
## 七、出发前 checklist

**时间算术必须严格自洽**（上次出现过 06:20 到机场却写 06:00 出门 的错误，请务必核对）：
   - 先算「到机场截止时间 = 起飞时间 − 2 小时」
   - 「出门时间 = 到机场截止时间 − 所选出交通方式的时长」；若赶不上，就整体把出门/起床提前
   - 「起床时间 = 出门时间 − 准备时长（如 1 小时）」
   - 表格里写的「最晚出门时间」也必须是 到机场截止时间 − 路程时长，且不得晚于计划出门时间
   - 在时间线开头用一行写清算式（例：08:20 起飞 → 06:20 到机场 → 打车 50 分钟 → 05:30 出门 → 04:30 起床）
   - 全文所有时间数字必须与这套算式一致，不得前后矛盾

其他要求：
- **数字只能来自上面的子 Agent 结果**，不要编造；缺失就写「未获取」
- 参考票价要标注「参考价、非实时」"""


class Supervisor:
    def __init__(self, llm=None, verbose: bool = True):
        self.llm = llm or DeepSeek()
        self.verbose = verbose
        self.weather = WeatherAgent()
        self.ground = GroundAgent(self.llm)
        self.flight = FlightAgent()
        self.train = TrainAgent()

    # ------------------------------------------------------------------ #
    def plan(self, task: str, request=None) -> list[dict]:
        """LLM 拆解任务 → 校验 → 失败则用基于 TripRequest 的默认拆解。"""
        prompt = PLAN_PROMPT.format(task=task)
        if request is not None:
            prompt += ("\n\n【结构化需求（已解析，请据此拆解）】\n" + request.summary()
                       + "\n若 need_flight=false，不要 flight 子任务：weather + 1 个 ground"
                         "（origin→destination）即可。")
        plan = None
        try:
            plan = self.llm.json_call("你是任务拆解专家，只输出 JSON 数组。",
                                      prompt, max_tokens=1500)
        except Exception as e:
            print(f"[Supervisor] LLM 拆解失败: {e}")
        if not isinstance(plan, list) or not self._valid(plan, request):
            print("[Supervisor] 拆解结果不合法 → 使用默认拆解")
            plan = build_plan(request) if request is not None else default_plan(config.DEFAULT_DATE)
        for i, t in enumerate(plan):
            t.setdefault("id", i + 1)
            t.setdefault("params", {})
            # LLM 拆解可能漏掉城市 → 从 TripRequest 补齐（flight 需要城市来搜时刻表）
            if request is not None and t.get("agent") == "flight":
                t["params"].setdefault("origin_city", request.origin_city)
                t["params"].setdefault("destination_city", request.destination_city)
        return plan

    @staticmethod
    def _valid(plan: list, request=None) -> bool:
        kinds = [t.get("agent") for t in plan if isinstance(t, dict)]
        if request is None:
            return ("weather" in kinds and "flight" in kinds
                    and kinds.count("ground") >= 2 and len(plan) >= 4)
        cross_city = bool(request.origin_city and request.destination_city
                          and request.origin_city != request.destination_city)
        if cross_city:
            # 跨城：必须同时考虑 飞机 and 火车（不能只派 flight）
            return ("weather" in kinds and "train" in kinds
                    and (("flight" in kinds and kinds.count("ground") >= 2)
                         or kinds.count("ground") >= 1))
        return "weather" in kinds and kinds.count("ground") >= 1

    # ------------------------------------------------------------------ #
    def _worker(self, task: dict) -> dict:
        t0 = time.time()
        kind = task.get("agent")
        try:
            if kind == "weather":
                res = self.weather.run(task.get("params", {}))
            elif kind == "flight":
                res = self.flight.run(task.get("params", {}))
            elif kind == "train":
                res = self.train.run(task.get("params", {}))
            elif kind == "ground":
                res = self.ground.run(task.get("params", {}))
            else:
                res = {"ok": False, "error": f"未知 agent 类型: {kind}"}
        except Exception as e:                      # noqa: BLE001
            res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return {"id": task.get("id"), "agent": kind, "title": task.get("title", ""),
                "params": task.get("params", {}), "ok": bool(res.get("ok")),
                "elapsed_s": round(time.time() - t0, 2), "result": res}

    def dispatch(self, tasks: list[dict]) -> list[dict]:
        """并行派发子 Agent，等待全部返回。"""
        results: list[dict | None] = [None] * len(tasks)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=config.SUBAGENT_WORKERS) as ex:
            futs = {ex.submit(self._worker, t): i for i, t in enumerate(tasks)}
            for fut in as_completed(futs):
                i = futs[fut]
                r = fut.result()
                results[i] = r
                if self.verbose:
                    print(f"  ✓ [{r['id']}] {r['agent']:<8} {r['title'][:30]:<34} "
                          f"{r['elapsed_s']:>5.1f}s  {'ok' if r['ok'] else 'FAIL'}")
        if self.verbose:
            print(f"[Supervisor] {len(results)} 个子 Agent 并行完成，总耗时 {time.time() - t0:.1f}s "
                  f"(相当于串行合计 {sum(x['elapsed_s'] for x in results):.1f}s)")
        return results

    # ------------------------------------------------------------------ #
    def synthesize(self, task: str, results: list[dict]) -> str:
        compact = []
        for r in results:
            res = r["result"]
            d = res
            if r["agent"] == "flight":
                d = {**res, "flights": [
                    {k: f.get(k) for k in ("flight_no", "airline", "dep", "arr",
                                           "dep_airport", "arr_airport", "aircraft")}
                    for f in res.get("flights", [])]}
            compact.append({"id": r["id"], "agent": r["agent"], "title": r["title"],
                            "ok": r["ok"], "result": d})
        text = json.dumps(compact, ensure_ascii=False)[:12000]
        return self.llm.complete("你是行程规划专家。", SYNTH_PROMPT.format(task=task, results=text),
                                 max_tokens=3500)

    # ------------------------------------------------------------------ #
    def run(self, task: str, request=None) -> dict:
        t0 = time.time()
        if self.verbose:
            print("=" * 72)
            print(f"[Supervisor] 收到任务：{task}")
            print("[Supervisor] ① 用 DeepSeek 拆解子任务…")
        plan = self.plan(task, request)
        if self.verbose:
            for t in plan:
                print(f"   {t['id']}. [{t['agent']}] {t.get('title','')}")
            print(f"[Supervisor] ② 并行派发 {len(plan)} 个子 Agent…")
        results = self.dispatch(plan)
        if self.verbose:
            print("[Supervisor] ③ 汇总子 Agent 的结果 → 用 DeepSeek 生成最终行程…")
        final = self.synthesize(task, results)

        out = {"task": task,
               "date": (request.date if request is not None else config.DEFAULT_DATE),
               "request": request.to_dict() if request is not None else None,
               "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "elapsed_s": round(time.time() - t0, 1),
               "plan": plan, "subtasks": results, "final": final,
               "llm_stats": self.llm.stats()}
        if self.verbose:
            print(f"[Supervisor] 完成，总耗时 {out['elapsed_s']}s")
        return out
