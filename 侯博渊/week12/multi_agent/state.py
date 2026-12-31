"""
共享状态。

LangGraph 的核心就两样：状态（大家往同一份字典里写）和图（谁读完谁接着跑）。
每个节点只返回「自己改了哪些字段」，框架负责合并——所以节点之间不用互相调用。

evidence 和 log 用 Annotated[list, operator.add]：
   两路检索并行跑，各写各的；合并时不是互相覆盖，而是拼接。
   不写这个注解的话，后完成的那一路会把先完成的那一路整个盖掉。

numbers / analysis / scope 是普通字典，只有分析节点（和规划节点）会写，
   所以用默认的「后者覆盖前者」就够了。

第十二周新增三个字段：
    run_id        本次运行的编号，用来隔离子代理台账、通知队列与名额；
    delegations   派发回执（event=started 或拒绝原因），用 operator.add 拼接；
    notifications 子代理完成通知（只含最终结果与用量，不含内部工具轨迹），也用拼接。
    父级后续节点只读 evidence，不读子代理的 context / tool_calls。
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class TeamState(TypedDict):
    question: str                                   # 原始问题（真模型模式下可以是任意问题）
    run_id: str                                     # 本次运行的编号：子代理台账与完成通知按它隔离
    scope: dict                                     # {"companies": [...], "years": [...]}：问题里提到的公司与年份
    plan: list[str]                                 # 规划者拆出的子问题
    delegations: Annotated[list[dict], operator.add]   # 派发回执（只表示「已启动/被拒绝」，不含结果）
    notifications: Annotated[list[dict], operator.add] # 子代理完成通知（只含最终结果与用量，不含内部轨迹）
    evidence: Annotated[list[dict], operator.add]   # 证据：检索两路 + 分析取数，合并
    analysis: dict                                  # 实际执行的取数与计算计划
    numbers: dict                                   # 取到的数字与算出的派生值，id -> {...}
    draft: str                                      # 撰稿人的稿子
    review: dict                                    # 审查结果 {"passed": bool, "issues": [...]}
    loop_count: int                                 # 退回次数（防死循环）
    log: Annotated[list[str], operator.add]         # 每个节点一句话，方便回看
