"""Agent · 城际铁路：12306 高铁/动车时刻 + 余票 + 参考票价估算。

补上「两个城市之间不只是飞机」这条腿：
  - 火车票来自 12306（需要 session cookie）
  - 票价 12306 只对登录态开放，用 直线距离 × 0.46 元/km 估「二等座参考价」
"""
from __future__ import annotations

import time

import config
from tools.trains import get_trains


class TrainAgent:
    kind = "train"
    name = "Agent · 城际铁路"

    def run(self, params: dict) -> dict:
        t0 = time.time()
        date = params.get("date") or config.DEFAULT_DATE
        from_city = params.get("origin_city") or ""
        to_city = params.get("destination_city") or ""

        if not from_city or not to_city:
            return {"ok": False, "kind": self.kind,
                    "error": "train 子 Agent 需要 origin_city / destination_city"}

        res = get_trains(from_city, to_city, date)
        if not res.get("ok"):
            return {"ok": False, "kind": self.kind, "error": res.get("error")}

        # 只保留目的地为「目标城市」车票（12306 有时会返回路过重庆西/沙坪坝等其他城市的车）
        trains = [t for t in res.get("trains", []) if to_city in t.get("to_station", "")]
        if not trains:
            return {"ok": False, "kind": self.kind,
                    "error": f"12306 没找到 {from_city} → {to_city} 的车次"}

        # 参考票价（直线距离 × 0.46 元/km，二等座）
        km = None
        try:
            from tools.geo import geocode_city, haversine_km
            a, b = geocode_city(from_city), geocode_city(to_city)
            if a and b:
                km = haversine_km(a, b)
        except Exception:
            pass
        price_note = (f"二等座参考估算约 {km * 0.46:.0f} 元（直线距离 {km:.0f} km × 0.46 元/km，非实时）"
                      if km else "票价请以 12306 为准")

        fast = [t for t in trains if t["code"][0] in "GDC"]
        top = fast[:8] or trains[:8]
        summary = "；".join(
            f"{t['code']} {t['from_station']} {t['dep']}→{t['to_station']} {t['arr']} "
            f"{t['duration']} 二等座:{t['seats'].get('二等座','') or '—'}" for t in top[:4])

        return {"ok": True, "kind": self.kind, "date": date,
                "from_city": from_city, "to_city": to_city,
                "total": len(trains), "trains": top,
                "distance_km": round(km, 1) if km else None,
                "price_note": price_note,
                "summary": summary,
                "source": res.get("source"), "note": res.get("note"),
                "elapsed_s": round(time.time() - t0, 2)}
