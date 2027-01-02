"""DeepSeek 客户端（OpenAI 兼容协议）。"""
from __future__ import annotations

import json
import re

import config


def _extract_json(text: str):
    """从模型输出里抠出 JSON（支持 ```json 代码块）。

    先整体解析；不行就按**最先出现的括号**（{ 或 [）配对解析。
    （之前先找 [ 会导致对象里的 preferences 数组被误当成整个结果）
    """
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.startswith("json"):
            t = t[4:]
    try:
        return json.loads(t)
    except Exception:
        pass
    first = None
    for i, ch in enumerate(t):
        if ch in "[{":
            first = i
            break
    if first is None:
        return None
    close = "]" if t[first] == "[" else "}"
    j = t.rfind(close)
    if j <= first:
        return None
    try:
        return json.loads(t[first:j + 1])
    except Exception:
        return None


class DeepSeek:
    def __init__(self, model: str | None = None, temperature: float | None = None):
        from openai import OpenAI

        self.client = OpenAI(api_key=config.api_key(), base_url=config.base_url())
        self.model = model or config.model()
        self.temperature = config.TEMPERATURE if temperature is None else temperature
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def chat(self, messages: list[dict], temperature: float | None = None,
             max_tokens: int | None = None) -> dict:
        kw = {"model": self.model, "messages": messages,
              "temperature": self.temperature if temperature is None else temperature}
        if max_tokens:
            kw["max_tokens"] = max_tokens
        resp = self.client.chat.completions.create(**kw)
        self.calls += 1
        try:
            u = resp.usage
            self.prompt_tokens += getattr(u, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(u, "completion_tokens", 0) or 0
        except Exception:
            pass
        return resp.choices[0].message.model_dump()

    def complete(self, system: str, user: str, max_tokens: int = 1200,
                 temperature: float | None = None) -> str:
        m = self.chat([{"role": "system", "content": system},
                       {"role": "user", "content": user}],
                      temperature=temperature, max_tokens=max_tokens)
        return (m.get("content") or "").strip()

    def json_call(self, system: str, user: str, max_tokens: int = 2000):
        text = self.complete(system, user, max_tokens=max_tokens)
        return _extract_json(text)

    def stats(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}
