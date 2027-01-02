"""地理编码：内置 4 个目标点坐标 + Open-Meteo 城市级 geocoding 兜底。"""
from __future__ import annotations

import math

import config

# 4 个目标点（公开地图信息，近似到 ~100m 足够算路程）
PLACES = {
    "上海森兰花园城": {"lat": 31.3138, "lon": 121.5862, "city": "上海",
                       "address": "上海市浦东新区启帆路517号（地铁6号线洲海路站旁）",
                       "kind": "商场"},
    "上海浦东国际机场": {"lat": 31.1443, "lon": 121.8083, "city": "上海",
                          "address": "上海市浦东新区迎宾大道6000号", "kind": "机场"},
    "三亚凤凰国际机场": {"lat": 18.3029, "lon": 109.4123, "city": "三亚",
                         "address": "海南省三亚市天涯区凤凰路", "kind": "机场"},
    "三亚鹿回头风景区": {"lat": 18.2147, "lon": 109.5105, "city": "三亚",
                          "address": "海南省三亚市吉阳区鹿回头半岛", "kind": "景区"},
}

# 城市中心（Open-Meteo geocoding 的返回）
CITY_CENTERS = {"上海": (31.22222, 121.45806), "三亚": (18.25435, 109.50947)}


def find_place(name: str) -> dict | None:
    """按名字在 PLACES 里找（支持包含关系）。"""
    name = (name or "").strip()
    if not name:
        return None
    for k, v in PLACES.items():
        if name == k or name in k or k in name:
            return {"name": k, **v, "source": "内置坐标表"}
    return None


def geocode_city(city: str) -> dict | None:
    """城市名 → 坐标。先查内置，再调 Open-Meteo geocoding。"""
    city = (city or "").replace("市", "").strip()
    for k, (lat, lon) in CITY_CENTERS.items():
        if city == k:
            return {"name": city, "lat": lat, "lon": lon, "source": "内置城市坐标"}
    try:
        import httpx
        r = httpx.get(config.OPEN_METEO_GEOCODING,
                      params={"name": city, "count": 3, "language": "zh"},
                      timeout=config.HTTP_TIMEOUT)
        res = (r.json().get("results") or [])
        if res:
            x = res[0]
            return {"name": x.get("name", city), "lat": x["latitude"],
                    "lon": x["longitude"], "admin1": x.get("admin1", ""),
                    "source": "Open-Meteo geocoding"}
    except Exception as e:
        print(f"[geo] geocoding 失败 {city}: {e}")
    return None


def haversine_km(a: dict, b: dict) -> float:
    """两点直线距离（km），用于合理性校验。"""
    ra, rb = math.radians(a["lat"]), math.radians(b["lat"])
    dla, dlo = rb - ra, math.radians(b["lon"] - a["lon"])
    h = math.sin(dla / 2) ** 2 + math.cos(ra) * math.cos(rb) * math.sin(dlo / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def geocode(name: str, city_hint: str | None = None, llm=None) -> dict | None:
    """通用地理编码：内置表 → Open-Meteo → Photon → LLM 估算（兜底）。"""
    p = find_place(name)
    if p:
        return p

    # 1) Open-Meteo geocoding（城市、机场等标准地名效果好）
    try:
        import httpx
        r = httpx.get(config.OPEN_METEO_GEOCODING,
                      params={"name": name, "count": 2, "language": "zh"},
                      timeout=config.HTTP_TIMEOUT)
        res = r.json().get("results") or []
        if res:
            x = res[0]
            return {"name": x.get("name", name), "lat": x["latitude"], "lon": x["longitude"],
                    "city": city_hint or x.get("admin1", ""), "address": x.get("admin1", ""),
                    "source": "Open-Meteo geocoding"}
    except Exception:
        pass

    # 2) Photon (OSM 的 POI 搜索，可能被限流 → 只试一次)
    try:
        import httpx
        r = httpx.get("https://photon.komoot.io/api/",
                      params={"q": name, "limit": 1}, timeout=8)
        fs = r.json().get("features") or []
        if fs:
            co = fs[0]["geometry"]["coordinates"]
            pr = fs[0].get("properties", {})
            return {"name": pr.get("name") or name, "lat": co[1], "lon": co[0],
                    "city": city_hint or pr.get("city", ""),
                    "address": pr.get("street", ""), "source": "Photon (OSM)"}
    except Exception:
        pass

    # 3) LLM 估算（最后的兜底，标注来源）
    if llm is not None:
        try:
            js = llm.json_call(
                "你是地理坐标助手，只输出 JSON。",
                f"给出地点「{name}」（{city_hint or ''}）的近似经纬度（WGS84）。"
                '只输出 {"lat": 数字, "lon": 数字}；不知道就输出 {"lat": null, "lon": null}')
            if isinstance(js, dict) and js.get("lat") is not None:
                return {"name": name, "lat": float(js["lat"]), "lon": float(js["lon"]),
                        "city": city_hint or "", "address": "",
                        "source": "LLM 估算（仅供参考）"}
        except Exception:
            pass
    return None
