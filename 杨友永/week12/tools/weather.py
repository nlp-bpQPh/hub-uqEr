"""天气：Open-Meteo forecast（免费、无需 key）。"""
from __future__ import annotations

import config

# WMO weather code → 中文
WMO = {0: "晴", 1: "晴间少云", 2: "多云", 3: "阴", 45: "雾", 48: "雾凇",
       51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨", 56: "冻毛毛雨", 57: "冻毛毛雨",
       61: "小雨", 63: "中雨", 65: "大雨", 66: "冻雨", 67: "冻雨",
       71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
       80: "小阵雨", 81: "中阵雨", 82: "大阵雨", 85: "小阵雪", 86: "大阵雪",
       95: "雷暴", 96: "雷暴+小冰雹", 99: "雷暴+大冰雹"}


def get_weather(city: str, date_str: str) -> dict:
    """某城市某一天的天气。返回 dict（含 source URL）。"""
    import httpx

    from tools.geo import geocode_city

    loc = geocode_city(city)
    if not loc:
        return {"ok": False, "city": city, "error": f"找不到城市 {city}"}

    params = {
        "latitude": loc["lat"], "longitude": loc["lon"],
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,"
                 "weather_code,wind_speed_10m_max,precipitation_sum",
        "timezone": "Asia/Shanghai",
        "start_date": date_str, "end_date": date_str,
    }
    try:
        r = httpx.get(config.OPEN_METEO_FORECAST, params=params,
                      timeout=config.HTTP_TIMEOUT)
        r.raise_for_status()
        d = r.json()["daily"]
    except Exception as e:
        return {"ok": False, "city": city, "error": f"{type(e).__name__}: {e}"}

    try:
        code = int(d["weather_code"][0])
        return {
            "ok": True, "city": loc.get("name", city), "date": date_str,
            "tmax": d["temperature_2m_max"][0], "tmin": d["temperature_2m_min"][0],
            "precip_prob": d["precipitation_probability_max"][0],
            "precip_sum": (d.get("precipitation_sum") or [None])[0],
            "weather": WMO.get(code, f"WMO {code}"), "weather_code": code,
            "wind_max": d["wind_speed_10m_max"][0],
            "lat": loc["lat"], "lon": loc["lon"],
            "source": f"{config.OPEN_METEO_FORECAST}?latitude={loc['lat']}&longitude={loc['lon']}"
                      f"&start_date={date_str}&end_date={date_str}",
        }
    except Exception as e:
        return {"ok": False, "city": city, "error": f"解析失败: {e}"}
