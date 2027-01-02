"""请求解析：把自然语言出行需求 → 结构化的 TripRequest。

例：「规划 12 月 31 日从上海森兰花园城到三亚鹿回头风景区的行程」
→ origin=上海森兰花园城, destination=三亚鹿回头风景区, date=2026-12-31,
  origin_city=上海, destination_city=三亚,
  origin_airport=上海浦东国际机场, destination_airport=三亚凤凰国际机场, need_flight=true
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date as _date, timedelta


@dataclass
class TripRequest:
    origin: str
    destination: str
    date: str
    origin_city: str = ""
    destination_city: str = ""
    origin_airport: str = ""
    destination_airport: str = ""
    need_flight: bool = True
    travelers: int = 1
    preferences: list = field(default_factory=list)
    raw: str = ""

    def summary(self) -> str:
        return (f"origin={self.origin} | destination={self.destination} | date={self.date} | "
                f"cities={self.origin_city}→{self.destination_city} | "
                f"airports={self.origin_airport or '-'}→{self.destination_airport or '-'} | "
                f"need_flight={self.need_flight} | travelers={self.travelers}")

    def to_dict(self) -> dict:
        return asdict(self)


PARSE_PROMPT = """你是行程规划任务的「意图解析器」。请从用户输入里抽取结构化字段，只输出 JSON 对象。

字段：
- origin：出发地（保留用户给的具体地名）
- destination：目的地（具体景点/地址）
- date：出发日期，YYYY-MM-DD；今天={today}。用户说「明天」等相对日期时换算。没写就填 null。
- origin_city / destination_city：出发地/目的地所属城市
- origin_airport / destination_airport：如果跨城要坐飞机，填最合适的机场全名（如 上海浦东国际机场、三亚凤凰国际机场）；
  同城或不需要坐飞机就填 null
- need_flight：true / false
- travelers：人数（默认 1）
- preferences：字符串数组（如 ["当天出发","上午到达"]，可空）

用户输入：
{task}

只输出 JSON，例如：
{{"origin":"上海森兰花园城","destination":"三亚鹿回头风景区","date":"2026-12-31",
  "origin_city":"上海","destination_city":"三亚","origin_airport":"上海浦东国际机场",
  "destination_airport":"三亚凤凰国际机场","need_flight":true,"travelers":1,"preferences":[]}}
"""


def parse_request(task: str, llm) -> TripRequest:
    """LLM 解析 + 校验 + 补默认值。解析失败抛 ValueError（提示补充信息）。"""
    today = _date.today().isoformat()
    try:
        data = llm.json_call("你是行程意图解析器，只输出 JSON。",
                             PARSE_PROMPT.format(today=today, task=task),
                             max_tokens=800)
    except Exception as e:                       # noqa: BLE001
        raise ValueError(f"请求解析调用失败：{e}")

    if not isinstance(data, dict) or not data.get("origin") or not data.get("destination"):
        raise ValueError("没能从输入里解析出出发地/目的地，请换成「日期 + 从 X 到 Y」的说法")

    date_str = data.get("date") or (_date.today() + timedelta(days=1)).isoformat()
    try:
        _date.fromisoformat(str(date_str)[:10])
        date_str = str(date_str)[:10]
    except Exception:
        date_str = (_date.today() + timedelta(days=1)).isoformat()

    req = TripRequest(
        origin=str(data.get("origin")).strip(),
        destination=str(data.get("destination")).strip(),
        date=date_str,
        origin_city=str(data.get("origin_city") or "").strip(),
        destination_city=str(data.get("destination_city") or "").strip(),
        origin_airport=str(data.get("origin_airport") or "").strip(),
        destination_airport=str(data.get("destination_airport") or "").strip(),
        need_flight=bool(data.get("need_flight", True)),
        travelers=int(data.get("travelers") or 1),
        preferences=list(data.get("preferences") or []),
        raw=task,
    )
    # 同一城市 → 不需要飞机
    if req.origin_city and req.origin_city == req.destination_city:
        req.need_flight = False
    if req.need_flight and (not req.origin_airport or not req.destination_airport):
        # 没有机场信息就退化为地面直达
        req.need_flight = False
    return req
