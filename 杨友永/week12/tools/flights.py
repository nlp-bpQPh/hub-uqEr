"""航班时刻查询（免 key）。

路线：多引擎搜索 → 找到携程「上海到三亚航班时刻表」页 → 抓正文 → 正则解析
文本形如：`08:20->11:45 东方航空/MU426 浦东国际机场T1 凤凰国际机场T1 波音737 - -`

说明：
  * 时刻表是**固定班期**的公开时刻表页，不含当天实时价格。
  * 票价另从公开搜索结果里取「参考区间」，界面上标注为「参考价（非实时）」。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import config

CACHE = config.OUTPUT_DIR / "flights_cache.json"

_PAT = re.compile(
    r"(\d{1,2}:\d{2})->(\d{1,2}:\d{2})\s+"
    r"([^\s/]+)/([A-Z0-9]+)\s+"
    r"([^\s]*机场[^\s]*)\s+([^\s]*机场[^\s]*)\s+"
    r"(\S+)\s+(\S+)\s+(\S+)")


def parse_schedule(text: str) -> list[dict]:
    out = []
    for m in _PAT.finditer(text):
        dep, arr, airline, flno, dep_air, arr_air, aircraft, stops, days = m.groups()
        out.append({"dep": dep, "arr": arr, "airline": airline, "flight_no": flno,
                    "dep_airport": dep_air, "arr_airport": arr_air,
                    "aircraft": aircraft, "stops": stops, "days": days})
    return out


def _plausible(e: dict) -> bool:
    """过滤解析噪声：到达必须晚于起飞、时长 1~5 小时、航班号正常。"""
    try:
        dm = int(e["dep"][:2]) * 60 + int(e["dep"][3:])
        am = int(e["arr"][:2]) * 60 + int(e["arr"][3:])
        if not (60 <= am - dm <= 300):
            return False
        if "->" in e.get("days", "") or "->" in e.get("stops", ""):
            return False
        if not re.fullmatch(r"[A-Z0-9]{2,6}", e.get("flight_no", "")):
            return False
        return True
    except Exception:
        return False


def _load_cache() -> dict:
    """缓存结构：{"routes": {route_key: data}}（旧版单航线格式作废）。"""
    if CACHE.exists():
        try:
            d = json.loads(CACHE.read_text(encoding="utf-8"))
            if isinstance(d, dict) and "routes" in d:
                return d
        except Exception:
            pass
    return {"routes": {}}


def _save_cache(d: dict) -> None:
    CACHE.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def _queries(origin_kw: str, dest_kw: str,
             origin_city: str = "", destination_city: str = "") -> list[str]:
    qs = []
    if origin_city and destination_city:
        qs.append(f"{origin_city}到{destination_city}航班时刻表")
        qs.append(f"{origin_city}到{destination_city}机票 航班时刻表")
    qs.append(f"{origin_kw}到{dest_kw}航班时刻表")
    return qs


def _dedupe_flights(ents: list[dict]) -> list[dict]:
    seen, flights = set(), []
    for e in ents:
        key = (e["dep"], e["arr"])
        if key in seen:
            continue
        seen.add(key)
        flights.append(e)
    flights.sort(key=lambda x: x["dep"])
    return flights


def get_flights(origin_kw: str = "浦东", dest_kw: str = "凤凰",
                origin_city: str = "", destination_city: str = "",
                use_cache: bool = True) -> dict:
    """按航线查航班时刻。

    缓存按 (出发城市, 到达城市, 出发机场, 到达机场) 分 key ——
    之前是全局单文件缓存，换个目的地会直接拿到上一条航线的数据（这就是 bug）。
    """
    key = f"{origin_city}|{destination_city}|{origin_kw}|{dest_kw}"
    cache = _load_cache()
    if use_cache and key in cache.get("routes", {}):
        return cache["routes"][key]

    from tools.fetcher import fetch_url
    from tools.websearch import web_search

    seen_urls: set[str] = set()
    for q in _queries(origin_kw, dest_kw, origin_city, destination_city):
        try:
            res = web_search(q, 5)
        except Exception as e:                       # noqa: BLE001
            print(f"[flights] search 失败 ({q}): {e}")
            continue
        for r in (res.get("results") or []):
            url = r.get("url", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            page = fetch_url(url)
            if not page.get("ok"):
                continue
            text = page["text"]
            if "->" not in text or "机场" not in text:
                continue
            ents = parse_schedule(text)
            ents = [e for e in ents
                    if origin_kw in e["dep_airport"] and dest_kw in e["arr_airport"]
                    and _plausible(e)]
            if not ents:
                continue

            flights = _dedupe_flights(ents)
            data = {"ok": True, "flights": flights,
                    "origin_city": origin_city, "destination_city": destination_city,
                    "origin_kw": origin_kw, "dest_kw": dest_kw,
                    "source": "携程航班时刻表（via search）",
                    "source_url": url,
                    "note": "时刻为公开时刻表（班期以航司为准）；价格见 price_note"}
            cache.setdefault("routes", {})[key] = data
            _save_cache(cache)
            return data

    return {"ok": False,
            "error": f"未找到 {origin_city or origin_kw} → {destination_city or dest_kw} 的航班时刻表"}


# 公开检索得到的票价参考区间（12 月，淡季）
PRICE_REF = "参考价：约 500~1200 元（淡季公开报价区间；特价可低至 300 元起）；非实时票价，以购票平台为准"
