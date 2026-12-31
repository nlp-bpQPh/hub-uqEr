# SUBAGENT_GUIDE — 在 harness 中派发 subagent

本作业在老师给的 `harness_lab`（LangGraph 投研小组）基础上，补上一块课上明确点名的能力：
**主代理通过工具派发子代理，子代理在独立上下文里干完活，只把最终结论交回来。**

原有六节点图、语料、检索/图谱/计算器、网页都不改；新能力放在 `multi_agent/subagent/`
和 `run_subagent_demo.py` 里，复用同一份 `data/` 与 `tools/`。

为什么单独做一个入口：原来的六节点图边是写死的（planner → 两路检索 → analyst → …），
「什么时候派子代理、派几个、交给谁」需要主模型自己决定，所以这里用主代理循环 + 工具调用
来实现派发；原图的固定流水线和网页演示不受影响。

---

## 1. 一句话看懂

```
用户问题
   │
   ▼
主代理 ParentAgent（只有 4 个工具：subagent / wait_subagent / list_subagents / cancel_subagent）
   │  subagent(task, agent_type, context_mode)  ──立刻返回「已启动 + id」
   ├──────────────► 子代理 A（独立 messages，只读工具，只回结论）──┐
   ├──────────────► 子代理 B（独立 messages，只读工具，只回结论）──┤
   └──────────────► 子代理 C ……                                  │
                                                                  ▼
主代理收到「完成通知」/ wait_subagent 的结果（只有 content）→ 汇总最终答案
```

主代理**没有** `search_report` / `lookup_item` 之类的工具，想查材料就必须派子代理。
子代理**没有** `subagent` 工具，所以默认只能派一层；管理器里还有 depth 检查兜底。

---

## 2. 对应课上的六个问题

| 课上问题 | 本实现 | 代码位置 |
|---|---|---|
| 初始上下文 | `fresh`：空白上下文，只给任务；`fork`：复制主代理已完成的 user/assistant 文本轮次（不含 system / tool 调用记录） | `config.py` `CONTEXT_MODES`；`runtime.py` `_snapshot()` |
| 生命周期 | `subagent` 工具立刻返回「已启动」+ `sa_xxx`；结果由 `wait_subagent` 主动取，或主代理收尾时由 harness 自动等待并注入「完成通知」 | `runtime.py` `dispatch()`/`wait()`；`parent.py` `run()` |
| 预算与深度 | 默认最多 1 层（`max_depth=0` 禁止派发）；同时最多 8 个；单个子代理最多 10 步；墙钟 90 秒；主代理最多 8 轮 | `config.py` 顶部常量；`runtime.py` `_run_loop()` |
| 工具与权限 | 按预设给只读工具：`researcher`（检索/图谱）、`analyst`（再加精确取数/计算器）、`reviewer`（无工具）；永远没有 subagent 工具；没有写文件/执行命令工具 | `tools.py` `PRESETS`；`runtime.py` `execute_tool()` 白名单 |
| 产出 | 只把最终 `content` 交回主代理；可选 `output_schema`（JSON Schema 子集），校验不过只补写一次，仍不过则 `output_invalid` | `config.py` `SubagentResult`；`runtime.py` `_validate_schema()` |
| 隔离与传输 | 同一进程内的线程池；每个子代理有自己的 `messages`，父代理拿不到中间工具记录；线程不是沙箱，工具本身都是只读的 | `runtime.py` `SubagentManager` |

和 DSH 的对应：`dispatch` 立即返回、完成通知回灌；`fresh`/`fork` 两种上下文；
默认 1 层、8 个名额；子代理工具集按预设配；启动后权限固定、运行中不能扩权；
子代理只回结论。本实现是教学用的进程内版本，不做跨进程/跨机器传输。

---

## 3. 子代理能用的工具（全部只读）

| 工具 | 作用 | 关键边界 |
|---|---|---|
| `list_corpus` | 看材料里有哪些公司、年份、行项目菜单 | 只读清单 |
| `search_report` | 按关键词检索年报切片，返回公司/年份/页码/章节 | 每次最多 3 段，结果截到 1800 字符 |
| `query_graph` | 查控股/实际控制人关系（一跳） | 图谱只读 |
| `lookup_item` | 按行项目菜单精确取数 | `item` 必须在 11 项菜单里；返回原值+页码 |
| `calculate` | 安全计算器 | 只允许数字与 `+ - * / // % **`，AST 白名单 |

工具失败统一返回 `{ok, content, error_type, latency_ms}`，不抛异常打断循环；
白名单外的工具（比如子代理试图调 `subagent`）会得到 `tool_not_allowed`。

---

## 4. 主代理的工具

| 工具 | 行为 |
|---|---|
| `subagent(task, agent_type, context_mode)` | 校验深度/并发/参数，提交线程池，立刻返回 `{ok, content: "已启动…", data: {id...}}` |
| `wait_subagent(subagent_id, timeout_s)` | 阻塞等待，返回最终 `content`（失败则返回失败原因） |
| `list_subagents()` | 看 id/状态/任务摘要 |
| `cancel_subagent(subagent_id)` | 只能取消**尚未开始**的；已开始的不会被硬杀，靠步数/超时预算自己停 |

主代理如果还想直接回答而没派过子代理，harness 会提示一次（最多两次）；
如果还有子代理在跑就收尾，harness 会先等完，再把「完成通知」作为一条 user 消息塞回对话。

---

## 5. 边界与失败模式

这是**教学用的进程内子代理**，不是安全沙箱：

- 没有文件系统/网络隔离；所有工具本身只读，但线程与主代理共享进程。
- 没有硬杀：Python 线程不能安全强杀；超时靠「每次模型调用前检查剩余时间 + 调用后再次检查 +
  步骤上限」收敛，父代理等待超时会拿到 `SubagentTimeoutError`。
- 没有跨进程持久化：子代理结果在内存里，进程退出即丢；运行记录由
  `run_subagent_demo.py` 写到 `outputs/logs/subagent_run.json`。
- 并发上限是「同时活跃数」；`SubagentManager` 关闭后会拒绝新的派发。
- `fork` 只复制已完成的文本轮次（最多最近 8 条，单条 4000 字符），不复制工具调用与结果；
  这是「前情摘要」而不是完整执行现场。
- 子代理的 token 预算只做统计，不做硬性 token 上限；防止烧钱靠步数/超时/并发。
- 模型调用失败、工具失败、JSON 结构失败都会落成明确的 `status` / `error_type`，
  父代理拿到的是失败通知，不会静默丢失。

---

## 6. 运行

```bash
# 1) 离线测试（不需要 API Key、不联网）
python -m unittest discover -s tests -v

# 2) 真模型演示（PowerShell 设置环境变量；cmd 用 set）
$env:LLM_API_KEY = "your-key"
$env:LLM_MODEL = "deepseek-flash"       # 可选，默认就是 deepseek-flash
python run_subagent_demo.py --live

# 换问题
python run_subagent_demo.py --live --question "海康威视 2024 年的营业收入、研发投入占比是多少？"
```

`LLM_BASE_URL` 默认 `https://api.deepseek.com`；密钥也接受 `DEEPSEEK_API_KEY`。

---

## 7. 实测记录

### 7.1 离线测试

`python -m unittest discover -s tests -v`：15 个用例全部通过，覆盖

- 深度 0 禁止派发、深度 2 被拒；
- 派发立即返回 started、wait 只拿 content、拿不到子代理 messages；
- fresh 不含父秘密、fork 只复制文本轮次不复制工具记录；
- 子代理工具集没有 subagent、白名单外调用被拒；
- 真实 `lookup_item` / `calculate` 工具；
- 3 个子代理并行执行（最大并发 >= 2）、超过名额被拒；
- max_steps、timeout、LLM 异常、结构化输出补写一次；
- 主代理自动等待并注入完成通知、未派发时被提示必须派发。

### 7.2 真模型（DeepSeek `deepseek-flash`）默认题

题：`对比太极股份与海康威视 2024 年的营业收入与研发投入占营业收入比例，给出结论并标注出处。`

一次实际运行：主代理 4 轮、派发 2 个 `researcher/fresh` 子代理（一家公司一个）、总耗时约 9 秒；
两个子代理分别用 2 步和 3 步完成，各自调用 `search_report` 查年报片段；
主代理最终给出对比表，数字与出处来自子代理结论。
完整记录见 `outputs/logs/subagent_run.json`（每次运行覆盖），命令行输出见
`outputs/logs/live_stdout.txt`。

> 也跑过 `analyst` 预设：子代理用 `list_corpus` / `lookup_item` / `calculate` 精确取数，
> 同样完成；角色和工具集可以按任务替换。

> 也试过更差的模型行为：主代理把两家公司塞进一个子代理，子代理到步数上限都没收尾，
> 被 `max_steps` 判失败；主代理收到失败通知后拆成两家公司重新派发，最终仍完成。
> 失败会明确交回父代理，不会被静默当成结论。

> 记录里的 `subagents[].tool_calls` 只用于审计；主代理的 `parent.messages` 里只有子代理的最终
> `content`，没有子代理的内部对话——这就是「只回结论」。

---

## 8. 文件地图

```
week12_harness_subagent/
├── run_subagent_demo.py               # 作业入口：主代理派发子代理
├── tests/test_subagent.py             # 15 个离线单测
├── SUBAGENT_GUIDE.md                  # 本文
├── multi_agent/subagent/
│   ├── config.py                      # 上限、数据结构、异常
│   ├── prompts.py                     # 主/子代理提示词
│   ├── tools.py                       # 只读工具 + 预设 + 白名单执行
│   ├── runtime.py                     # SubagentManager + 子代理循环
│   └── parent.py                      # 主代理循环 + 4 个父工具
├── common/llm_client.py               # OpenAI 兼容客户端（默认模型改为 deepseek-flash）
├── common/corpus.py、tools/、data/    # 复用老师给的材料与工具
└── multi_agent/{state,nodes,graph,run_team}.py  # 原六节点图，未改
```
