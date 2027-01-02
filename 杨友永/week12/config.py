"""week12 配置：多 Agent 出行规划。

外部服务（全部免 key）：
  - 天气     Open-Meteo forecast
  - 地理编码 Open-Meteo geocoding
  - 路径     OSRM（OpenStreetMap routing）公共服务器
  - 航班时刻 携程「航班时刻表」页（通过搜索定位后抓取）
  - LLM      DeepSeek（OpenAI 兼容）
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
OUTPUT_DIR = ROOT / "outputs"

# ---- LLM ----
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
TEMPERATURE = 0.0

# ---- 默认任务 ----
DEFAULT_DATE = "2026-12-31"
DEFAULT_TASK = ("规划 2026 年 12 月 31 日从「上海森兰花园城」到「三亚鹿回头风景区」的行程："
                "当天出发、时间安排要具体（包含几点起床/出门/到机场等），并给出交通方式、航班、"
                "天气与风险提示。")

# ---- HTTP ----
HTTP_TIMEOUT = 20.0
USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
              "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36")
MIN_PAGE_CHARS = 200

# ---- 外部 API ----
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODING = "https://geocoding-api.open-meteo.com/v1/search"
OSRM_BASE = "https://router.project-osrm.org"

# ---- Agent ----
MAX_SUBAGENT_RETRIES = 1
SUBAGENT_WORKERS = 4


def _load_env_file() -> None:
    for p in (ENV_FILE, ROOT.parent / "week14" / ".env"):
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def api_key() -> str:
    _load_env_file()
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError(
            f"未找到 DeepSeek API Key。写入 {ENV_FILE}：DEEPSEEK_API_KEY=sk-xxx")
    return key


def base_url() -> str:
    _load_env_file()
    return os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)


def model() -> str:
    _load_env_file()
    return os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)
