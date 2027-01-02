"""市场调研联网搜索。独立测试：python -m tools.web_search"""
import argparse
import json
import os
import socket
import ssl
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


class SearchError(RuntimeError):
    """可写入报告的诊断信息。"""


def _network_hint(reason):
    if isinstance(reason, ssl.SSLCertVerificationError):
        return "TLS 证书校验失败，请检查当前 Python 的可信 CA 或网络代理证书"
    if isinstance(reason, socket.gaierror):
        return "DNS 解析失败，请检查 api.tavily.com 及代理主机的域名解析"
    if isinstance(reason, TimeoutError):
        return "连接或读取超时，请检查当前网络和代理后再试"
    if isinstance(reason, ConnectionRefusedError):
        return "连接被拒绝，请检查代理程序是否启动、地址和端口是否正确"
    if isinstance(reason, ConnectionResetError):
        return "连接被重置，请检查当前网络和代理的连通性"
    if isinstance(reason, ssl.SSLError):
        detail = getattr(reason, "reason", None) or str(reason)
        return f"TLS 握手失败（{detail}），请检查当前 Python 和代理的 HTTPS 配置"
    if "tunnel connection failed" in str(reason).lower():
        return "代理隧道建立失败，请检查代理的认证和访问规则"
    code = getattr(reason, "winerror", None) or getattr(reason, "errno", None)
    return f"网络请求失败（{type(reason).__name__}，错误码 {code}），请检查代理和网络"


def search_web(query):
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        raise SearchError("当前终端缺少 TAVILY_API_KEY")
    body = json.dumps({"query": query, "search_depth": "basic", "max_results": 4, "include_published_date": True}).encode()
    request = Request("https://api.tavily.com/search", data=body, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
    })
    direct = os.getenv("TAVILY_DIRECT") == "1"
    opener = build_opener(ProxyHandler({})) if direct else build_opener()
    route = "直连" if direct else "默认网络设置"
    try:
        with opener.open(request, timeout=25) as response:
            hits = json.load(response)["results"]
    except HTTPError as exc:
        hints = {401: "密钥无效，请检查当前终端的 TAVILY_API_KEY",
                 403: "访问被拒绝，请检查账号权限或代理规则",
                 407: "代理需要认证", 429: "请求过于频繁，请稍后重试",
                 432: "账户方案额度已用尽", 433: "按量付费额度已用尽"}
        raise SearchError(f"Tavily（{route}）HTTP {exc.code}："
                          + hints.get(exc.code, "搜索服务返回错误")) from exc
    except (URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise SearchError(f"Tavily（{route}）：{_network_hint(reason)}") from exc
    sources = []
    seen = set()
    for hit in hits:
        url = hit.get("url", "")
        parsed = urlsplit(url)
        excerpt = (hit.get("content") or "").strip()
        if parsed.scheme in {"https", "http"} and parsed.netloc and excerpt and url not in seen:
            source = {"url": url, "title": hit.get("title") or url, "excerpt": excerpt[:1800]}
            if hit.get("published_date"):
                source["published_date"] = hit["published_date"]
            sources.append(source)
            seen.add(url)
    return sources


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="单独测试项目使用的 Tavily 搜索")
    parser.add_argument("query", nargs="?", default="中国扫地机器人 市场 零售额")
    args = parser.parse_args()
    try:
        result = search_web(args.query)
    except SearchError as exc:
        sys.exit(str(exc))
    print(f"返回 {len(result)} 条来源")
    for source in result:
        print(source["title"], source["url"])
