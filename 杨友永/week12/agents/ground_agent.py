"""Agent2 / Agent4 · 地面交通规划：OSRM 距离 + DeepSeek 生成几种交通方式。"""
from __future__ import annotations

import json
import time

import config
from tools.geo import find_place, geocode_city
from tools.route import route


class GroundAgent:
    kind = "ground"
    name = "Agent · 地面交通"

    def __init__(self, llm=None):
        self.llm = llm

    # ------------------------------------------------------------------ #
    def _resolve(self, name: str, city_hint: str | None = None):
        from tools.geo import geocode
        return geocode(name, city_hint, self.llm)

    def run(self, params: dict) -> dict:
        t0 = time.time()
        origin_name = params.get("origin", "")
        dest_name = params.get("destination", "")
        date = params.get("date") or config.DEFAULT_DATE
        city = params.get("city") or ""

        a = self._resolve(origin_name, city)
        b = self._resolve(dest_name, city)
        if not a or not b:
            return {"ok": False, "kind": self.kind, "error": f"地点未识别：{origin_name} → {dest_name}",
                    "elapsed_s": round(time.time() - t0, 2)}

        r = route(a, b, "driving")
        if not r.get("ok"):
            return {"ok": False, "kind": self.kind, "error": r.get("error"),
                    "elapsed_s": round(time.time() - t0, 2)}

        options = self._options_with_llm(a, b, r, date) or self._fallback(a, b, r)
        return {"ok": True, "kind": self.kind, "date": date,
                "origin": a["name"], "destination": b["name"],
                "origin_address": a.get("address", ""),
                "destination_address": b.get("address", ""),
                "distance_km": r["distance_km"], "drive_min": r["duration_min"],
                "osrm_source": r["source"], "options": options,
                "elapsed_s": round(time.time() - t0, 2)}

    # ------------------------------------------------------------------ #
    def _options_with_llm(self, a, b, r, date) -> list[dict] | None:
        if self.llm is None:
            return None
        prompt = f"""你是地面交通规划子 Agent。请规划从「{a['name']}」到「{b['name']}」的几种交通方式。

已知（OSRM 驾车路线，OpenStreetMap 数据）：
- 距离：{r['distance_km']} km
- 驾车时长：{r['duration_min']} 分钟（不拥堵）
- 出发地：{a.get('address','')}
- 目的地：{b.get('address','')}
- 日期：{date}

请给出 3~4 种可选方案（按推荐顺序），每条:
- mode：如「地铁」「打车/网约车」「自驾」「地铁+磁浮」
- duration_min：整数，门到门的预计分钟数
- cost_cny：字符串，如 "7元" 或 "120~150元"
- risk：一句话（拥堵 / 换乘 / 天气 / 班次 / 行李）
- description：一句话，怎么走
- confidence："高" / "中" / "低"（该估算的可靠度）

只输出 JSON 数组，不要解释：
[{{"mode":"...","duration_min":80,"cost_cny":"7元","risk":"...","description":"...","confidence":"中"}}]
"""
        try:
            data = self.llm.json_call("你是交通规划专家，只输出 JSON。", prompt, max_tokens=1200)
        except Exception as e:
            print(f"[{self.name}] LLM 交通方案失败: {e}")
            return None

        if isinstance(data, dict):
            data = data.get("options") or data.get("options_list")
        if not isinstance(data, list):
            return None

        out = []
        for o in data:
            if not isinstance(o, dict) or "mode" not in o:
                continue
            out.append({
                "mode": str(o.get("mode", "")),
                "duration_min": o.get("duration_min"),
                "cost_cny": str(o.get("cost_cny", "")),
                "risk": str(o.get("risk", "")),
                "description": str(o.get("description", "")),
                "confidence": str(o.get("confidence", "中")),
            })
        return out or None

    @staticmethod
    def _fallback(a, b, r) -> list[dict]:
        """LLM 不可用时的兜底（只有驾车时间做依据）。"""
        km = r["distance_km"]
        mins = r["duration_min"]
        city = a.get("city", "")
        if city == "上海":
            return [
                {"mode": "地铁", "duration_min": round(mins * 2.3), "cost_cny": "7元",
                 "risk": "换乘多、早高峰拥挤、带大件行李不便",
                 "description": "地铁 6 号线 → 2 号线 → 浦东机场", "confidence": "中"},
                {"mode": "打车/网约车", "duration_min": round(mins * 1.4), "cost_cny": "120~160元",
                 "risk": "早高峰拥堵、约车等待", "description": f"约 {km} km 直达",
                 "confidence": "中"},
            ]
        return [
            {"mode": "打车/网约车", "duration_min": round(mins * 1.3), "cost_cny": "40~60元",
             "risk": "排队等车", "description": f"约 {km} km 直达", "confidence": "中"},
            {"mode": "公交", "duration_min": round(mins * 2.5), "cost_cny": "3~5元",
             "risk": "班次间隔、停站多", "description": "市区公交", "confidence": "低"},
        ]
