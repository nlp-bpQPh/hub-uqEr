"""Agent3 · 机票：浦东机场 → 三亚凤凰机场 的航班时刻 + 参考票价。"""
from __future__ import annotations

import time

import config
from tools.flights import PRICE_REF, get_flights


class FlightAgent:
    kind = "flight"
    name = "Agent3 · 机票"

    def run(self, params: dict) -> dict:
        t0 = time.time()
        date = params.get("date") or config.DEFAULT_DATE
        origin_kw = params.get("origin_kw") or "浦东"
        dest_kw = params.get("dest_kw") or "凤凰"
        origin_city = params.get("origin_city") or ""
        destination_city = params.get("destination_city") or ""

        res = get_flights(origin_kw, dest_kw, origin_city, destination_city)
        flights = res.get("flights") or []
        if not flights:
            return {"ok": False, "kind": self.kind, "error": res.get("error", "无航班")}

        # 推荐：上午出发、到达最早的那班
        morning = [f for f in flights if int(f["dep"][:2]) < 12]
        rec = morning[0] if morning else flights[0]

        for f in flights:
            f["price_ref"] = PRICE_REF

        return {"ok": True, "kind": self.kind, "date": date,
                "origin": "上海浦东国际机场", "destination": "三亚凤凰国际机场",
                "flights": flights, "recommended": rec["flight_no"],
                "recommended_detail": rec, "price_note": PRICE_REF,
                "source": res.get("source", ""),
                "elapsed_s": round(time.time() - t0, 2)}
