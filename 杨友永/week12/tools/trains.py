"""12306 火车票时刻查询（免 key，用 session cookie）。

流程：
  1. GET /otn/leftTicket/init 拿 JSESSIONID 等 cookie
  2. GET /otn/leftTicket/queryZ?leftTicketDTO.train_date=...&from_station=...&to_station=...
  3. 解析 result 里的 "|" 串：车次、出发/到达站、时间、历时、余票
  4. 城市名 → 站点电报码：从 station_name.js 里取（上海→SHH，成都→CDW）

说明：12306 的票价接口需要额外鉴权（返回"系统忙"），本模块只返回时刻 + 余票；
票价在 Agent 层用 距离 × 0.46 元/km 给「二等座参考估算」。
"""
from __future__ import annotations

import json
import re

import config

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120 Safari/537.36")
INIT_URL = "https://kyfw.12306.cn/otn/leftTicket/init"
QUERY_URL = "https://kyfw.12306.cn/otn/leftTicket/queryZ"
STATION_URL = "https://kyfw.12306.cn/otn/resources/js/framework/station_name.js"

_stations_cache: dict | None = None


def _parse_stations(js_text: str) -> dict:
    """station_name.js → {"name_to_code": {站名: 电报码}, "code_to_name": {...}, "city_main": {城市: 电报码}}"""
    name2code, code2name = {}, {}
    city_entries: dict[str, list[str]] = {}
    for chunk in js_text.split("@")[1:]:
        p = chunk.split("|")
        if len(p) < 8:
            continue
        name, code, city = p[1], p[2], p[7]
        name2code[name] = code
        code2name[code] = name
        city_entries.setdefault(city, []).append(name)
    city_main = {}
    for city, names in city_entries.items():
        # 优先和城市同名的站（上海→上海 SHH，成都→成都 CDW），否则取第一个
        city_main[city] = name2code.get(city) or name2code.get(names[0])
    return {"name_to_code": name2code, "code_to_name": code2name, "city_main": city_main}


def load_stations() -> dict:
    global _stations_cache
    if _stations_cache is not None:
        return _stations_cache
    cache_file = config.OUTPUT_DIR / "rail_stations_cache.json"
    if cache_file.exists():
        try:
            _stations_cache = json.loads(cache_file.read_text(encoding="utf-8"))
            return _stations_cache
        except Exception:
            pass
    import httpx
    try:
        r = httpx.get(STATION_URL, timeout=config.HTTP_TIMEOUT, headers={"User-Agent": UA})
        r.raise_for_status()
        _stations_cache = _parse_stations(r.text)
        try:
            cache_file.write_text(json.dumps(_stations_cache, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        return _stations_cache
    except Exception as e:                        # noqa: BLE001
        print(f"[trains] 站点表加载失败: {e}")
        return {"name_to_code": {}, "code_to_name": {}, "city_main": {}}


def _tt_code(city: str, st: dict) -> str | None:
    """城市名 → 12306 电报码（上海→SHH）。"""
    city = (city or "").strip().replace("市", "")
    main = st.get("city_main", {})
    if city in main:
        return main[city]
    if city in st.get("name_to_code", {}):
        return st["name_to_code"][city]
    for nm, code in st.get("name_to_code", {}).items():
        if nm.startswith(city):
            return code
    return None


def _dur_to_min(s: str) -> int:
    try:
        h, m = s.split(":")[:2]
        return int(h) * 60 + int(m)
    except Exception:
        return 0


def _seat(p: list, idx: int) -> str:
    return (p[idx] if len(p) > idx else "") or ""


def get_trains(from_city: str, to_city: str, date: str) -> dict:
    """查 12306 火车票。返回 {ok, trains:[...], source}"""
    import httpx

    st = load_stations()
    from_code = _tt_code(from_city, st)
    to_code = _tt_code(to_city, st)
    if not from_code or not to_code:
        return {"ok": False, "error": f"找不到火车站代码：{from_city} → {to_city}"}

    try:
        c = httpx.Client(headers={"User-Agent": UA}, follow_redirects=True,
                         timeout=config.HTTP_TIMEOUT)
        c.get(INIT_URL)
        r = c.get(QUERY_URL, params={
            "leftTicketDTO.train_date": date,
            "leftTicketDTO.from_station": from_code,
            "leftTicketDTO.to_station": to_code,
            "purpose_codes": "ADULT",
        })
        r.raise_for_status()
        js = r.json()
        rez = ((js.get("data") or {}).get("result") or [])
    except Exception as e:                        # noqa: BLE001
        return {"ok": False, "error": f"12306 查询失败：{type(e).__name__}: {e}"}

    if not rez:
        return {"ok": False, "error": "12306 没有返回车次"}

    trains = []
    code2name = st.get("code_to_name", {})
    for row in rez:
        p = row.split("|")
        if len(p) < 35:
            continue
        code = p[3]
        if not re.match(r"^[GDCZTK]\d+", code):      # 过滤奇怪车次（如 V351）
            continue
        # 12306 字段：p[4]/p[5] = 列车始发/终到站，p[6]/p[7] = 你上/下车的站
        trains.append({
            "code": code,
            "from_station": code2name.get(p[6], p[6]),
            "to_station": code2name.get(p[7], p[7]),
            "start_station": code2name.get(p[4], p[4]),
            "terminal_station": code2name.get(p[5], p[5]),
            "dep": p[8], "arr": p[9], "duration": p[10],
            "duration_min": _dur_to_min(p[10]),
            "can_buy": p[11],
            "seats": {"二等座": _seat(p, 30), "一等座": _seat(p, 31),
                      "商务座": _seat(p, 32), "无座": _seat(p, 26)},
        })

    # 排序：G/D/C 优先（高铁/动车），再看出发时间
    def _rank(t):
        fast = 0 if t["code"][0] in "GDC" else 1
        return (fast, t["dep"])

    trains.sort(key=_rank)
    return {"ok": True, "date": date, "from_city": from_city, "to_city": to_city,
            "from_code": from_code, "to_code": to_code,
            "trains": trains, "total": len(trains),
            "source": QUERY_URL,
            "note": "12306 时刻 + 余票；票价用距离×0.46 元/km 估算(二等座, 仅供参考)"}


if __name__ == "__main__":
    d = get_trains("上海", "成都", "2026-12-26")
    print("ok", d.get("ok"), "total", d.get("total"))
    for t in d.get("trains", [])[:8]:
        print(f"  {t['code']:<6} {t['from_station']:<8} {t['dep']} -> {t['to_station']:<8} {t['arr']}  {t['duration']}  "
              f"二等:{t['seats']['二等座']} 一等:{t['seats']['一等座']}")
