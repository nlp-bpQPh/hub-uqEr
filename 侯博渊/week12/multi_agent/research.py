"""
检索结果的「只留结论与出处」规则。

旧的并行检索节点（nodes.py）和新的检索子代理（subagent_workers.py）共用这里的
best_line 与 MAX_EVIDENCE，保证两条路径交回的证据质量一致：
    - 每段原文按行/句拆开，数问句词组命中几个；
    - 命中少于 2 个词组、或覆盖率不到三成，就不把这一行当证据；
    - 留下的行截到 90 字，避免把整张年报表塞进主上下文。
"""

from __future__ import annotations

import re

from common import corpus

MAX_EVIDENCE = 12      # 每路检索最多留几条


def best_line(text: str, query: str) -> str:
    """
    从一段原文里挑出最能回答 query 的那一行。

    检索回来的片段是整张表的流水（几百字），直接塞进状态就失去了「只回结论」的意义。
    这里按行拆开、数每个词组命中几个，取命中最多的一行——所以证据是「结论 + 出处」，
    不是「原文 + 出处」。没有哪一行真的在回答这个子问题时返回空（命中少于 2 个词组，
    或覆盖不到问句词组的三成），宁可少给一条，也不给一句不相干的话。
    典型例子：子问题「两家公司是什么关系」在年报里只能命中「公司」「司是」这类词，
    会被丢掉——这个问题本来就该由图谱那一路回答。
    """
    q = {t for t in corpus.tokenize(query) if len(t) >= 2}
    lines = [l.strip() for part in text.split("\n")
             for l in re.split(r"(?<=[。；])", part) if l.strip()]
    best, hits = "", 0
    for l in lines:
        n = sum(1 for t in q if t in corpus.tokenize(l))
        if n > hits or (n == hits and n and len(l) < len(best)):
            best, hits = l, n
    if hits < 2 or hits / max(1, len(q)) < 0.3:
        return ""
    return best[:90] + ("…" if len(best) > 90 else "")
