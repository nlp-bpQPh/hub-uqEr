# 第十二周课下作业：在 harness 中派发 subagent

> 作业对象：本文件夹里的 `harness_lab`（LangGraph 投研小组）。
> 课堂依据：`week12_开源Harness对比.pptx` 第 18–22 页“子代理：六个问题”，第 23、39 页的取舍与设计清单。
> 完成状态：默认离线流程、旧基线对照、网页演示、自动化测试均已跑通；本文件记录设计、用法与实测结果。
> 目录边界：本 `week12/` 是课下作业的独立完整实现；工作区里的 `../code/` 是课上原始项目，保持原样，用于对照。

## 1. 这次作业做了什么

原来的小组是六个节点共用一份状态：规划 → 年报检索 ∥ 图谱检索 → 分析 → 撰稿 → 审查。检索节点和主流程在同一张图里，由 LangGraph 的并行边调度。

第十二周把它改成**主代理派发子代理**的默认流程：

```
START → planner → dispatcher ──立刻返回“已启动”回执──→ collector → analyst → writer → reviewer ─通过→ END
                       │                                      ▲                    │
                       │ 后台线程启动研究子代理                │ 完成通知队列        └─退回→ writer（最多 2 次）
                       ├─ sa-001 年报检索子代理（快照上下文，仅 search_report）
                       ├─ sa-002 年报检索子代理（快照上下文，仅 search_report）
                       ├─ sa-003 年报检索子代理（快照上下文，仅 search_report）
                       └─ sa-004 图谱检索子代理（空白上下文，仅 query_graph）
```

- `dispatcher` 只负责**派发**：调用 `runtime.spawn(...)` 后立刻拿到每个子代理的 `event="started"` 回执，不等待结果。
- 子代理在**后台线程**里用自己的上下文、工具权限、步数与超时预算干活。
- 干完后由 runtime 生成**完成通知**放进队列；`collector` 等这些通知，只把最终结论里的 `findings` 合并成父级 `evidence`。
- 子代理内部的 `tool_calls` 轨迹、任务上下文副本不进入父级共享状态；完整台账只放在运行记录的顶层 `subagent_runs` 里供审计。
- 分析、撰稿、审查、拒答和退回边全部保持原样。旧的并行检索基线保留为 `--legacy`，方便和课堂对照。

一句话对应课堂：**父代理拿到的不是子代理的全部记忆，只是子代理最后说出口的那段结论。**

## 2. 对照 PPT“子代理：六个问题”

| 课堂问题 | 本项目的落地 | 代码 / 测试证据 |
|---|---|---|
| **初始上下文**：空对话、父级已完成轮次快照，还是只给任务说明？ | 两种模式都实现。`blank`：不带任何父级对话，任务说明 + 显式 `payload` 写全前因后果。`snapshot`：复制规划节点完成后的 `question / scope / plan`，再深拷贝一份，子代理改自己的副本不影响父级。默认题里 3 个年报检索代理用 snapshot，1 个图谱代理用 blank。 | `multi_agent/delegation.py` 的 `CONTEXT_BLANK / CONTEXT_SNAPSHOT`、`spawn()`；`multi_agent/subagent_workers.py` 的 `build_research_specs()`；测试 `test_snapshot_is_deep_copied_and_blank_strips_context` |
| **生命周期**：谁等结果？同步返回还是“已启动 + 完成通知”？ | 派出去立刻返回 `{event: "started", status: "running", agent_id, ...}`；真正的结果由 `collect()` 从完成通知队列里取，通知含 `type="subagent.completed"`、最终结果和用量。父图里“派发”和“回收”是两个独立节点。 | `delegation.py` 的 `spawn()` / `collect()` / `_finish()`；`delegation_nodes.py` 的 `dispatcher` / `collector`；测试 `test_spawn_returns_started_then_result_arrives_as_notification` |
| **预算与深度**：能嵌套几层、同时几个、超时与迭代次数怎么兜底？ | 默认 `max_depth=1`（设 0 禁止派发）；每支最多 8 个名额；同时最多 4 个；每个子代理最多 6 步工具调用、10 秒超时；父级等待通知的 `join_timeout_s=30`。内核在 `spawn` 用 `parent_depth` 再校验一次，即使绕过工具层直接调内核也派不出第二层。 | `delegation.py` 的 `RuntimeLimits`、`spawn()` 深度/名额检查、`SubagentToolbox` 步数与截止时间、`_on_timeout()`、`collect()` 超时收口；测试 `test_depth_zero_disallows_dispatch_and_nested_depth_is_blocked`、`test_per_branch_agent_quota`、`test_concurrency_cap`、`test_step_budget`、`test_timeout_is_closed_by_parent` |
| **工具与权限**：子代理拿哪一套工具，能不能比父级更大？ | 按预设给最小集合：年报代理只有 `search_report`，图谱代理只有 `query_graph`。`ToolPolicy` 是 frozen dataclass + `frozenset`，启动时冻结；`spawn` 检查申请工具必须是父级 `parent_ceiling` 的子集；`SubagentToolbox.call()` 运行时再查一次，越权直接 `permission_denied`，不执行工具、不计步数。 | `delegation.py` 的 `ToolPolicy`、`SubagentToolbox.call()`；`subagent_workers.py` 的 `REPORT_POLICY / GRAPH_POLICY / ROOT_CEILING`；测试 `test_tool_permission_is_checked_at_spawn_and_at_call_time` |
| **产出**：交回文本、消息，还是带结构定义的结果？ | 统一结构化结果：`{status, summary, findings, truncated}`，`findings` 是带 `source/company/year/page/text` 等字段的证据列表；完成通知另带 `usage={steps, max_steps, tool_calls, elapsed_ms}`。**通知里没有 `tool_calls` 轨迹**，父状态也不接收子代理上下文。 | `delegation.py` 的 `_finish_from_worker()` / `_finish()` / `export_run()`；`delegation_nodes.py` 的 `collector`；测试 `test_spawn_returns_started_then_result_arrives_as_notification`、`test_worker_exception_and_malformed_result_are_isolated` |
| **隔离与传输**：同进程、独立进程，还是各自工作目录？ | 本实现选择**同进程线程**：每个子代理有自己的上下文副本、工具盒、预算和截止时间；共享代码目录、语料与图谱，不建独立工作树（与课堂里 DSH “团队成员共用同一份代码目录”一致）。线程无法被硬杀，所以超时由父级强制发超时通知、迟到的完成会被幂等忽略。独立进程是文档写明的扩展方向，没有冒充已实现。 | `delegation.py` 的 `threading.Thread`、`Semaphore`、`threading.Timer`、`_finish()` 幂等判断；`export_run()` 里 `"isolation": "thread"`；测试 `test_timeout_is_closed_by_parent` |

### 防失控和失败处理

- 派发请求被拒（深度、名额、权限、未知工具）返回普通结果 `{"ok": false, "error_type": ..., "error": ...}`，不会让主流程崩溃；`dispatcher` 会把拒绝原因写进日志。
- worker 抛异常、返回不合规结果、超过步数、超时，都变成一条状态为 `failed / budget_exhausted / timeout` 的完成通知；`collector` 只合并成功或部分交付的 `findings`，在日志里如实写出失败数量和原因。
- 完成收口是幂等的：超时定时器与 worker 正常完成只会认先到的那个，迟到结果不会覆盖。
- 每个 run 有自己的收件队列、名额计数和子代理记录，互不串数据。

## 3. 关键实现

### 3.1 子代理内核 `multi_agent/delegation.py`

不依赖 LangGraph 和模型，只做四件事：规格与权限对象、派发、收通知、导出台账。

派发时的核心检查（省略异常文案）：

```python
if run.limits.max_depth <= 0 or child_depth > run.limits.max_depth:
    raise DepthExceeded(...)
if len(run.agents) >= run.limits.max_agents_per_branch:
    raise AgentLimitExceeded(...)
if not requested.issubset(parent_ceiling):
    raise PermissionDenied(...)
...
threading.Thread(target=self._run_agent, ..., daemon=True).start()
return {"ok": True, "event": "started", "status": "running", "agent_id": agent_id, ...}
```

工具盒里的三道闸：

```python
if name not in rec.allowed_tools:
    raise PermissionDenied(...)
if time.monotonic() > rec.deadline:
    raise DeadlineExceeded(...)
if rec.steps_used >= rec.max_steps:
    raise BudgetExceeded(...)
```

子代理看到的 `SubagentTask` 只有 `agent_id / role / instruction / context / payload`；`context` 在 blank 模式下为 `None`，snapshot 模式下是深拷贝。worker 返回的 dict 经过状态/字段/长度检查后才会进入完成通知；通知中只有 `summary` 和清洗后的 `findings`，工具轨迹留在 `_AgentRecord.tool_calls`。

### 3.2 两个研究子代理 `multi_agent/subagent_workers.py`

- `rag_researcher`：只回答分给它的那一个子问题；对范围内每个公司、年份调一次 `search_report`，再用与旧节点共用的 `best_line` 筛成“结论 + 出处”。默认题里 sa-001/002/003 分别拿到 2/3/0 条片段，合计 5 条。
- `kg_researcher`：blank 模式，问题、公司、年份都在显式 `payload` 里；每个年份调一次 `query_graph`，默认题拿到 9 条关系边。
- 两者都只通过 `SubagentToolbox` 调工具；步数用完时返回 `status="budget_exhausted"` 和已经拿到的部分结果，不伪造没查到的证据。

`multi_agent/research.py` 把原来的 `_best_line` 和 `MAX_EVIDENCE` 抽出来，旧检索节点和子代理 worker 共用，避免两条路径的过滤规则漂移。

### 3.3 接进 LangGraph `multi_agent/delegation_nodes.py`

- `dispatcher`：根据 `plan` 生成规格 —— 每个子问题一个年报检索代理（snapshot），再加一个图谱检索代理（blank）；把 `delegations` 回执和 `log` 写回状态。回执只写“已启动/被拒绝”，不写结果。
- `collector`：从回执里取 `agent_id` 列表，调 `runtime.collect()` 等通知；按派发序号排序后合并 `findings`，按来源分别去重并封顶 12 条，写入 `notifications` 与 `evidence`。
- 状态新增三个字段：`run_id`、`delegations`、`notifications`；后两者用 `Annotated[list, operator.add]`，和 `evidence/log` 一样是拼接合并。
- 图仍是六个节点、同一条退回边；默认离线题仍是 8 步（退回 1 次），拒答仍是 6 步。

### 3.4 入口、页面与接口

- `run_team()` 默认 `delegation=True`；返回记录新增 `flow` 与 `subagent_runs`。`delegation=False` 时返回旧的 `flow="legacy"`，不产生子代理台账。
- 命令行新增 `--legacy` 与 `--max-depth / --max-agents / --max-concurrency / --max-steps / --timeout`。
- 网页回放新增“派发子代理 / 收集通知”节点；右栏“共享状态”新增“子代理派发（回执）”和“完成通知”；页面底部“子代理台账”展示每个子代理的上下文模式、工具权限、预算用量与仅留档的工具轨迹。
- `POST /api/team/run` 的 `delegation` 可省略（默认 `true`），传 `false` 可跑旧基线。

## 4. 怎么运行

以下命令都在 `week12/` 目录执行（依赖：`pip install -r requirements.txt`）。

```bash
# 默认：离线 + 子代理派发，打印子代理台账与逐节点日志
python multi_agent/run_team.py

# 输出完整 JSON 记录（含 subagent_runs）
python multi_agent/run_team.py --json

# 旧基线对照：不派发子代理，仍是两路检索并行
python multi_agent/run_team.py --legacy

# 演示预算上限（比如每代理只许 1 步，会看到部分交付）
python multi_agent/run_team.py --max-steps 1

# 自动化测试
python -m unittest discover -s tests -v

# 网页演示
python serve.py --port 8010
# 然后打开 http://127.0.0.1:8010/team/
```

真模型模式仍然可用（`--live` 或页面切“真模型”），此时规划 / 挑行项目 / 撰稿由模型完成；研究子代理本身是确定性的工具代理，不额外调用语言模型。这是机制验证型实现，不是模型能力评测。

示例记录里怎么看：

```text
record["flow"]                 -> "subagent"
record["updates"][1]["node"]   -> "dispatcher"，delta 里有 4 条 event="started" 回执
record["updates"][2]["node"]   -> "collector"，delta 里有 4 份完成通知 + 合并后的 evidence
record["subagent_runs"]["agents"][i]["tool_calls"]  -> 仅留档的内部工具轨迹
record["final"]["notifications"][i]["result"]       -> 父级真正拿到的结构化结果
```

## 5. 实测结果

环境：Windows 11，Python 3.12.7，langgraph 1.3.6，openai 3.77.0（本次安装版本）；离线模式。

### 5.1 默认离线题

问题：`对比太极股份与海康威视 2024 年的营业收入与研发投入占营业收入比例，给出结论并标注出处。`

| 指标 | 实测值 |
|---|---|
| `flow` / 节点执行次数 | `subagent` / 8 步（退回 1 次） |
| 节点顺序 | planner → dispatcher → collector → analyst → writer → reviewer → writer → reviewer |
| 派发回执 / 完成通知 | 4 / 4，全部 `started` / `completed` |
| 子代理台账 `spawned` | 4（3 个年报检索 + 1 个图谱检索） |
| 上下文模式 | 3 个 `snapshot`，1 个 `blank` |
| 工具权限 | 年报代理仅 `["search_report"]`，图谱代理仅 `["query_graph"]` |
| 步数用量 | 年报代理各 2/6 步，图谱代理 1/6 步 |
| 单次运行峰值并发 | 实测两次分别为 2、3（上限 4），随线程调度变化 |
| 完成通知合并后的证据 | 年报 5 条 + 图谱 9 条；分析再补取数证据 6 条，共 20 条 |
| 取数 / 派生值 | 6 / 5 |
| `loop_count` / 最终审查 | 1 / `passed=True` |
| 最终稿关键数字 | 研发投入占比 7.53% / 12.83%，与披露值交叉验证一致 |

单次运行的子代理台账（耗时随机器负载变化）：

| 子代理 | 角色 | 上下文 | 工具 | 步数 | 耗时 | 结构化结果 |
|---|---|---|---|---|---:|---:|---:|
| sa-001 | 年报检索子代理 | snapshot | search_report | 2/6 | 78 ms | 2 条 |
| sa-002 | 年报检索子代理 | snapshot | search_report | 2/6 | 78 ms | 3 条 |
| sa-003 | 年报检索子代理 | snapshot | search_report | 2/6 | 77 ms | 0 条 |
| sa-004 | 图谱检索子代理 | blank | query_graph | 1/6 | 30 ms | 9 条 |

### 5.2 回归对照

| 用例 | 结果 |
|---|---|
| 旧基线 `--legacy` / `delegation=False` | `flow="legacy"`，8 步，两路检索并行（先后顺序可能互换），证据 5+9+6=20，取数 6、派生 5、退回 1 次、审查通过；记录里没有 `subagent_runs` |
| 拒答题“太极股份 2025 年的营业收入是多少？” | 6 步，最终稿以“无法回答”开头，审查通过；离线只拆出 1 个子问题，因此派发 2 个子代理（1 年报 + 1 图谱），2 份通知均完成 |
| 单家公司问题“海康威视 2024 年的总资产是多少？”（HTTP） | 默认子代理流程 8 步，派发 2 个子代理，返回完整 `subagent_runs` |
| 接口 `delegation=false`（HTTP） | 返回 `flow="legacy"`，仍可正常作答 |

七个预设示例也全部按原预期跑通（离线、默认子代理流程；证据按“年报 / 图谱 / 取数”列出）：

| 示例 | 预期 | 步数 | 子代理 | 证据（年报/图谱/取数） | 取数/派生 | 退回 | 结果 |
|---|---|---:|---:|---|---:|---:|---|
| 营收与研发占比 | 答 | 8 | 4 | 5 / 9 / 6 | 6 / 5 | 1 | 第 2 稿通过 |
| 跨年研发投入 | 答 | 8 | 4 | 12 / 12 / 8 | 8 / 8 | 1 | 第 2 稿通过 |
| 单家资产与每股收益 | 答 | 8 | 3 | 0 / 7 / 3 | 3 / 0 | 1 | 第 2 稿通过 |
| 研发资本化 | 答 | 8 | 3 | 6 / 9 / 6 | 6 / 4 | 1 | 第 2 稿通过 |
| 应拒答：2025 年 | 拒 | 6 | 2 | 1 / 2 / 0 | 0 / 0 | 0 | 拒答，审查通过 |
| 应拒答：预测明年 | 拒 | 6 | 3 | 2 / 9 / 0 | 0 / 0 | 0 | 拒答，审查通过 |
| 应拒答：市盈率 | 拒 | 6 | 1 | 0 / 7 / 0 | 0 / 0 | 0 | 拒答，审查通过 |

这组数字与 `ARCHITECTURE.md` 里旧并行基线的实测表逐项一致：换成子代理派发后，证据筛选、取数、派生、审查与拒答的边界没有被改掉。

### 5.3 自动化测试

```text
python -m unittest discover -s tests -v
Ran 13 tests in 7.3s
OK
```

覆盖点：

- 派发立即返回 `started`、结果走完成通知、通知不含工具轨迹；
- snapshot 深拷贝隔离、blank 丢弃父级上下文；
- 深度 0 禁止派发、默认 1 层下第二层被拒；
- 每支 8 个名额、并发上限、步数上限、超时由父级收口；
- 启动前权限 ceiling 检查 + 调用时工具白名单检查；
- worker 异常 / 非法结果变成失败通知，不影响父流程；
- 不同 run 的通知队列与名额隔离；
- 默认子代理流程、拒答回归、旧并行基线回归。

### 5.4 页面验证

- 启动服务后实测：`GET /api/health` 为 `{"ok": true}`；`GET /team/` 返回新页面；`POST /api/team/run` 默认返回子代理流程，`delegation=false` 返回旧基线。
- 用无头 Edge 在 1440 宽度渲染页面（自动跑默认离线题）：图、右栏回执/通知、底部子代理台账均正常显示，无横向溢出。截图：[`outputs/screenshots/week12_subagent_page.png`](outputs/screenshots/week12_subagent_page.png)。

## 6. 取舍与边界（如实说明）

1. **同进程线程，不是独立进程或工作树。** 这是课堂里 DSH 支持的“进程内”那一支；线程共享代码目录与语料，靠上下文副本与权限/预算隔离。Python 线程无法硬杀，超时后父级先收口，后台线程若晚到会被幂等忽略；真正的外部进程隔离与强杀是后续扩展点。
2. **子代理是确定性工具代理，不是 LLM 循环。** 它们真的拥有独立任务、上下文、工具权限、步数/超时预算，并通过完成通知交付结构化结论；但“下一步调哪个工具”由固定研究流程决定，而不是模型临时决策。真模型模式下主流程的规划、挑项、撰稿仍由模型完成。这样离线可复现，也能单独验证 harness 机制。
3. **默认只有 1 层。** 本项目的 worker 没有 `delegate_task` 工具，等价于课堂里“到层数就把派子代理工具藏起来”；内核还在 `spawn` 用 `parent_depth` 做第二道校验。若以后要支持多层，需要给子代理装备委派工具并把 `parent_depth` 传下去，预算会沿分支累计。
4. **名额按一次运行（一支）统计。** 当前 `max_agents_per_branch=8` 实现为每个 `run_id` 总计最多 8 个子代理，不是每个父节点各自 8 个；对默认最多 4 个子代理的流程够用，也便于测试。
5. **结果有长度上限。** 单个子代理的 `summary` 最多 4000 字符，`findings` 最多 24 条、每条 `text` 最多 600 字符；超过会截断并标 `truncated=true`。这是为了防止子代理把大段原文倒回父上下文。
6. **通知里保留用量元数据。** 父级能看到步数、工具调用次数、耗时这些计数，但看不到每次调用的参数/结果轨迹；轨迹只在运行记录的 `subagent_runs` 审计区。
7. **真模型模式未在本轮重新测。** 本轮没有配 API Key，因此真模型相关的实测数字不写；离线流程、HTTP 接口与页面已验证。真模型路径沿用原有 `llm_client`，子代理机制不依赖模型密钥。

## 7. 文件清单

| 文件 | 作用 |
|---|---|
| `multi_agent/delegation.py` | 子代理内核：规格、权限、限额、派发、通知、超时收口、审计导出 |
| `multi_agent/subagent_workers.py` | 年报检索 / 图谱检索两个 worker 与规格工厂 |
| `multi_agent/delegation_nodes.py` | LangGraph 的 dispatcher / collector 节点 |
| `multi_agent/research.py` | 新旧路径共用的证据筛选 `best_line` 与 `MAX_EVIDENCE` |
| `multi_agent/state.py` | 新增 `run_id`、`delegations`、`notifications` |
| `multi_agent/graph.py` | 新增 `GRAPH_SPEC_SUBAGENT` 与 `build_delegated_graph()`；旧图保留 |
| `multi_agent/run_team.py` | 默认走子代理流程、记录 `subagent_runs`、CLI 限额参数与日志 |
| `serve.py` | 接口支持可选 `delegation` |
| `multi_agent/page/index.html` | 新节点、回执/通知状态区、子代理台账 |
| `tests/test_subagent.py` | 13 项内核与集成测试 |
| `outputs/logs/team_run.json` | 最近一次默认子代理离线运行记录 |
| `outputs/screenshots/week12_subagent_page.png` | 页面渲染截图 |
