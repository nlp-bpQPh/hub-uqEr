"""Agent1 · 天气：查上海 / 三亚 12-31 的天气（Open-Meteo 开放 API）。"""
from __future__ import annotations

import time

import config
from tools.weather import get_weather


class WeatherAgent:
    kind = "weather"
    name = "Agent1 · 天气"

    def run(self, params: dict) -> dict:
        t0 = time.time()
        cities = params.get("cities") or ["上海", "三亚"]
        date = params.get("date") or config.DEFAULT_DATE

        rows, errors = [], []
        for c in cities:
            w = get_weather(c, date)
            if w.get("ok"):
                rows.append(w)
            else:
                errors.append(w)

        advice = []
        for w in rows:
            tip = []
            if (w.get("precip_prob") or 0) >= 50:
                tip.append("降水概率高，带伞")
            if (w.get("tmin") or 0) <= 5:
                tip.append("气温低，带外套")
            if (w.get("tmax") or 0) >= 25:
                tip.append("短袖/防晒")
            if (w.get("wind_max") or 0) >= 30:
                tip.append("风大注意航班")
            advice.append(f"{w['city']}: {'、'.join(tip) or '天气平稳'}")

        summary_parts = []
        for w in rows:
            summary_parts.append(
                f"{w['city']} {date}：{w['weather']}，{w['tmin']}~{w['tmax']}°C，"
                f"降水概率 {w['precip_prob']}%，最大风速 {w['wind_max']} km/h")
        return {"ok": bool(rows), "kind": self.kind, "date": date,
                "weather": rows, "errors": errors,
                "advice": advice, "summary": "；".join(summary_parts),
                "elapsed_s": round(time.time() - t0, 2)}
