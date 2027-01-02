"""week12 环境自检：python check_env.py"""
from __future__ import annotations

import importlib
import sys


def main() -> int:
    print(f"{sys.executable}\n{sys.version.split()[0]}\n")
    missing = []
    for m in ["openai", "httpx", "bs4", "trafilatura", "ddgs", "lxml"]:
        try:
            mod = importlib.import_module(m)
            print(f"  ✓ {m:<12}{getattr(mod, '__version__', 'ok')}")
        except ImportError:
            print(f"  ✗ {m:<12}缺失")
            missing.append(m)

    try:
        import config
        config.api_key()
        print(f"  ✓ DEEPSEEK_API_KEY（{config.model()}）")
    except Exception as e:
        print(f"  ✗ DEEPSEEK_API_KEY：{str(e).splitlines()[0]}")
        missing.append("KEY")

    try:
        from tools.weather import get_weather
        from tools.route import route
        from tools.geo import find_place
        w = get_weather("三亚", "2026-12-31")
        print("  ✓ Open-Meteo 天气:", w.get("weather"), w.get("tmin"), "~", w.get("tmax"))
        r = route(find_place("上海森兰花园城"), find_place("上海浦东国际机场"))
        print("  ✓ OSRM 路径:", r.get("distance_km"), "km", r.get("duration_min"), "min")
    except Exception as e:
        print("  ✗ 开放 API:", e)

    if missing:
        print("\n需要处理：", missing)
        if "KEY" in missing:
            print("  echo 'DEEPSEEK_API_KEY=sk-xxx' > .env")
        pkgs = [x for x in missing if x != "KEY"]
        if pkgs:
            print(f"  pip install {' '.join(pkgs)}")
        return 1
    print("\n环境完整，运行：python main.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
