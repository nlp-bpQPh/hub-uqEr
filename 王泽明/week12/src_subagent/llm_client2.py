"""LLM 客户端"""
from openai import OpenAI

DEEPSEEK_URL = "http://192.168.13.58:3000/v1"
DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_API_KEY = "sk-PA85j1e6Jpv16fy1QUV6rGUnVuuv49DqKI7mE6abCmFPqjrY"


# 模块加载时创建一次，全局复用
_client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_URL)


def llm_chat(messages, *, tools=None):
    kwargs = {"model": DEEPSEEK_MODEL, "messages": messages,
              "temperature": 0.0, "max_tokens": 8192}
    if tools:
        kwargs["tools"] = tools
    return _client.chat.completions.create(**kwargs).choices[0].message
