"""路径规划：OSRM 公共路由服务（OpenStreetMap 数据，免 key）。"""
from __future__ import annotations

import config


def route(origin: dict, dest: dict, profile: str = "driving") -> dict:
    """两点之间的驾车路线。返回 distance_km / duration_min / source。"""
    import httpx

    url = (f"{config.OSRM_BASE}/route/v1/{profile}/"
           f"{origin['lon']},{origin['lat']};{dest['lon']},{dest['lat']}")
    try:
        r = httpx.get(url, params={"overview": "false", "alternatives": "false"},
                      timeout=config.HTTP_TIMEOUT)
        r.raise_for_status()
        js = r.json()
        if js.get("code") != "Ok" or not js.get("routes"):
            return {"ok": False, "error": f"OSRM: {js.get('code')}"}
        rt = js["routes"][0]
        return {"ok": True, "distance_km": round(rt["distance"] / 1000, 1),
                "duration_min": round(rt["duration"] / 60, 1),
                "profile": profile, "source": url}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
