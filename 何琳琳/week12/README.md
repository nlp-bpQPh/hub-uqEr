# week12 作业 · 给 Agent 加一个子 Agent（先读这一页）

> 交付物：`code/tools/subagent.py` + `code/tools/registry.py` 里新增的 `delegate_task` 工具
> 底座：我自己 week10 那版 ReAct Agent（同一套 harness，不是老师 week12 的 LangGraph 包）
> 环境：Windows 10/11 + PowerShell 7.6.4 + Conda `py312`（Python 3.12.15），纯 CPU · 2026-12-31

## 一句话结论

在我自己的 Agent 上加了一个**能派活、但只能派一层**的子 Agent：父模型调 `delegate_task` 把一段查证任务交出去，子 Agent 在**独立的上下文**里用 `web_search` / `fetch_page` / `query_graph` 自己跑一条小 ReAct 循环，父模型只拿回**结论文字 + 步数 + 用了哪些工具**，拿不到它的中间过程。

实测（本机，非重放）：父级 3 步、失败 0 次、26.7 秒完成任务；其中第 1 步就是 `delegate_task`，子代理在 8.98 秒内用了 4 步工具调用，把 LangGraph 与 AutoGen 的版本号查回来并带回出处——**这 4 步过程一滴都没进父级对话**，父级只看到一行结论，然后自己又抓了 2 次原文复核。轨迹在 `code/outputs/trace_子agent.json`。

## 老师看什么（按你有的时间选）

| 你有多少时间       | 打开                                  | 看这几节                                                     |
| ------------------ | ------------------------------------- | ------------------------------------------------------------ |
| **2 分钟**         | `code/tools/subagent.py`（约 110 行） | `CHILD_TOOLS`（白名单里没有 `delegate_task`＝防套娃）、`delegate_task()` 开头的深度闸、`if not answer:` 那段收尾 |
| **5 分钟**         | `code/tools/registry.py`              | 文件头注释（一处定义 schema、三处接入共用）、`TOOL_IMPLS` 与 `TOOL_SPECS` 的对应关系、文件末尾的 `delegate_task` schema 描述 |
| **想验证它真跑过** | `code/outputs/trace_子agent.json`     | `steps` 里第 1 步的 `tool` / `observation` / `latency_ms`；`final_answer` 里"我复核过 vs 子代理声称"的分段 |
| **想自己跑一遍**   | 本页「怎么跑」                        | 三条命令，第三条是端到端；无 Key 会直接打印配置错误而不是 traceback |

## 提交文件清单

| 路径                                           | 一句话职责                                                   |
| ---------------------------------------------- | ------------------------------------------------------------ |
| `README.md`                                    | 本页：导航、实测数字、口径与边界                             |
| `code/tools/subagent.py`                       | **本周新增的主体**：子 Agent 实现（独立消息、工具白名单、一层深度闸、步数用尽后的收尾） |
| `code/tools/registry.py`                       | 三处改动：import 加 `subagent`、`TOOL_IMPLS` 加 `delegate_task`、`TOOL_SPECS` 追加 schema（模型全靠 description 决定要不要派活） |
| `code/harness/react.py`                        | 未改动（week10 原版主循环：`run_agent` / `ToolProvider` / `NoToolProvider` 基线） |
| `code/main.py`                                 | 未改动入口：`--mode function_call/cli/mcp`、`--max-steps`、`--mock`、`--out` |
| `code/common/llm_client.py`                    | 未改动：`chat(messages, tools=None, temperature=0.0)` → `(message, {prompt, completion})`，子代理复用同一个客户端 |
| `code/tools/{rag,kg,web_search,fetch_page}.py` | 未改动：原有四个工具实现；子代理通过白名单复用其中三个       |
| `code/outputs/trace_子agent.json`              | 实测轨迹（父级 3 步）：`delegate_task` 那一步的完整 observation 在这里 |
| `code/requirements.txt`                        | 未改动：仍三类混装（Agent 必需 / 服务协议 / 知识层），见「口径声明」第 3 条 |

> 层级提醒：`code/` 必须保持完整目录结构提交。如果把 `code/` 压平成一层，`from tools import registry` 会全部失败。

## 关于 `code/` 里还剩哪些不属于本次改动的文件

`code/` 以我 week10 那版 Agent 为底座。复制时目标目录里混进了老师 week12 课件包的部分文件，我已删掉会干扰判断的大块：`multi_agent/`、`serve.py`、`common/corpus.py`、`common/paths.py`、`data/corpus/`、`data/graph/`，以及老师那套包的四份原版文档（`README.md` 16 KB、`ARCHITECTURE.md` 25 KB、`USAGE_GUIDE.md`、`RESUME_GUIDE.md`）。

仍留在包里的是下面几类，**都不参与本周运行**：

| 路径                                                         | 身份                                                         | 参与运行吗                                                   |
| ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| `tools/base.py`、`calc_tool.py`、`graph_tools.py`、`report_tools.py` | 老师那套工具写法：`base.py` 是 `ok()`/`err()` 返回助手，另三个是计算器、图查询、报告检索 | **不参与**。`registry.py` 没 import 其中任何一个。附带说明：`graph_tools.py` 与 `report_tools.py` 开头都有 `from common import corpus`，而 `common/corpus.py` 已删，所以**单独 import 这两个会报 `ModuleNotFoundError`**——它们是遗留死代码，不影响 `TOOL_IMPLS` |
| `tools/market.py`、`news.py`、`messages.py` 等               | 我 week10 的旧工具（行情、新闻已下线）                       | 不参与。`registry.py` 顶部注释已写明「文件保留备查」         |
| `data/build_slice.py`                                        | 老师的语料切片脚本                                           | 不参与，且依赖已删的 `data/corpus/`                          |
| `data/cetc/graph/`（`nodes.jsonl`、`edges.jsonl`、`graph.cypher`、`manifest.json`） | 图谱数据，0.1 MB                                             | **参与**。实测 `query_graph` 在裁剪后的包里能真跑：`chain 萤石网络` 返回 4 条走法最长 3 跳，`exists 萤石网络↔海康威视` 返回 12 条关联交易（含页码与金额） |
| `tools/kg.py` 里的 `query_graph`                             | 我自己的图查询实现                                           | **参与**。容易混的一点：`TOOL_IMPLS` 里写的是 `"query_graph": kg.query_graph`，指向 `kg.py`，**不是**老师的 `graph_tools.py` |

为什么不删到一干二净：这周的目标是**在已有 harness 上加一个功能**，不是重构代码库。保留这些能让我随时对照「老师的写法」与「我的写法」；代价是目录看着杂，所以用这张表把每个文件的身份写清，而不是靠目录名猜。



## 子 Agent 是怎么做的（四个判断，每个都有理由）

| 判断                           | 怎么做的                                                     | 为什么这么做                                                 |
| ------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **只拿结论，不拿过程**         | 子代理的 `messages` 只有一条 system + 一条 user(task)，**不带父级聊天记录**；返回给父模型的 `content` 截到 1200 字符 | 子代理存在的意义就是"把长过程折成一句话"。如果把它的 4 步 observation 都塞回父级，上下文反而更脏，等于没派活 |
| **防无限套娃靠白名单，不靠嘴** | `CHILD_TOOLS = ("web_search", "fetch_page", "query_graph")`，里面**没有** `delegate_task` | 子代理能看见的工具是父级 schema 过滤出来的子集。它连"派活"这个选项都看不到，就无从递归——这比在提示词里写"不要递归"可靠 |
| **第二道闸是深度变量**         | `SUBAGENT_DEPTH` 环境变量：进子循环前设 `"1"`，`finally` 里还原；`depth >= 1` 直接返回失败 | 白名单只过滤"模型可见的工具"，挡不住代码里直接调用。两道闸是"模型层 + 代码层"各一道 |
| **步数用尽必须能开口**         | 循环退出后若 `answer` 为空，**再要一次不带工具的收尾调用**   | 这是本次实测发现的真 bug，见下一节                           |

## 实测记录（两轮对照，都是本机真跑）

### 对照 1：为什么必须加"收尾总结"

同一个问题（FastAPI 最新版本号）、同样 `max_steps=3`，只差有没有收尾那一步：

|             | 3 步全花在调工具上                         | 加一次收尾调用                     |
| ----------- | ------------------------------------------ | ---------------------------------- |
| 返回值      | `ok: False` / `error_type: timeout`        | `ok: True`                         |
| 结论        | 空，只剩一句"步数内没得出结论"             | 给出结论 + 3 条出处 URL            |
| 步数 / 工具 | 3 步（fetch_page, web_search, fetch_page） | 4 步（同上 + 1 次收尾）            |
| token       | prompt 3,392 / completion 221              | prompt 5,116 / completion 764      |
| 耗时        | 84,791 ms                                  | 96,723 ms                          |
| 判断        | **84.8 秒全白费**                          | 多花 11.9 秒，换来一份带出处的答案 |

原因很直白：`while steps < max_steps` 里 `steps` 只在**调工具**时加 1，模型自己想事情不计数。所以 `max_steps=3` 的真实含义是"最多调 3 次工具、**永远轮不到第 4 次开口**"——于是每次都必然以 timeout 收场。工具用满的那一刻，恰恰是最需要它总结的时候。

### 对照 2：父级端到端（这是本周的主证据）

问题：让父级派子代理去查 LangGraph 与 AutoGen 的版本号，然后自己复核。

```
[模式] function_call    [工具] query_graph, web_search, fetch_page, delegate_task

  → 第 1 步  delegate_task   {'task': '...查 Releases 页面正文，读不到就写未核实...', 'max_steps': 5}
    [OK ]  8983ms  子代理用了 4 步，结论：已核实（通过官方 GitHub releases.atom 读取正文）…
  → 第 2 步  fetch_page      {'url': 'https://github.com/langchain-ai/langgraph/releases.atom', 'max_chars': 3000}
    [OK ]   112ms  【网页正文】…tag:…/1.3.6 … 2026-12-22T18:54:43Z
  → 第 3 步  fetch_page      {'url': 'https://github.com/microsoft/autogen/releases.atom', 'max_chars': 3000}
    [OK ]   119ms  【网页正文】…tag:…/python-v0.7.5 … 2025-09-30T06:18:26Z

[统计] 3 步 / 失败 0 次 / 26681ms / token {'prompt': 4956, 'completion': 978}
[墙钟] 26978ms
```

三个值得指出的细节：

1. **子代理 8,983 ms、4 步，父级这 4 步一步都没看见**——父级 `steps` 里第 1 步的 observation 只有一行结论。
2. **父级没有盲信**：拿到结论后又花 232 ms 自己抓了两个 atom 源复核，最终答案里明确分成"我已亲自复核"与"子代理声称、我复核一致"两段。这是我在 schema 的 description 里写了"结论只当线索，关键数字自己复核"的结果。
3. **子代理的错误类型也走统一格式**：查不到时返回 `ok: False` + `error_type: "timeout"`，用的是 `common/trajectory.py` 里已定义的三种错误类型之一，没有自造新字段。

## 怎么跑（三条命令，复制即用）

先确认 Key（没配的话 `main.py` 会直接打印配置错误并返回 2，不会给你一堆 traceback）：

```powershell
# 只检查有没有 Key，不打印 Key 内容
if ($env:LLM_API_KEY) { "已配置，长度 $($env:LLM_API_KEY.Length)" } else { "未配置" }
```

**① 看工具清单对不对**（预期输出四个名字，含 `delegate_task`）：

```powershell
Set-Location 'D:\NLPEIGHT\homework\week12\code'
D:\software\Anaconda3\envs\py312\python.exe -c "from tools import registry; print([s['function']['name'] for s in registry.get_python_schema()])"
```

**② 只测子代理本身**（不经过父级，最快确认它不会返回 `None`）：

```powershell
D:\software\Anaconda3\envs\py312\python.exe -c "import sys; sys.path.insert(0,'.'); from tools import subagent; r=subagent.delegate_task('查 FastAPI 文档首页最新版本号，给出 URL', max_steps=3); print(r['ok'], r['data']['steps'], r['data']['tools_used'])"
```

**③ 端到端**（会写一份轨迹到 `outputs/`）：

```powershell
D:\software\Anaconda3\envs\py312\python.exe main.py "请用 delegate_task 派一个子代理去查：LangGraph 与 AutoGen 各自官方仓库当前的最新发布版本号。拿到结论后你自己复核一次，并说明哪些复核过、哪些没复核到。" --mode function_call --max-steps 6 --out outputs/trace_子agent.json
```

## 三条口径声明

1. **数字全部是本机实测**，不是课件口径也不是重放：两次 `delegate_task` 单测 + 一次父级端到端，时间戳 2026-12-31，模型走 `LLM_API_KEY` 指向的接口。轨迹文件 `outputs/trace_子agent.json` 可复核。
2. **父级统计里的 token 不含子代理。** `[统计] token {'prompt': 4956, 'completion': 978}` 只累加父级自己的 3 次 `chat` 调用；子代理那 4 次调用的消耗记在 `delegate_task` 返回值的 `data.tokens` 里，没进 `trajectory.total_tokens`。**换句话说：现在的成本统计低估了派活的真实开销**——这是实现限制，不是设计选择，下表列了。
3. **`requirements.txt` 仍是三类混装**（Agent 必需 `openai`/`requests`、服务协议 `fastapi`/`uvicorn`/`mcp`、知识层 `faiss-cpu`/`sentence-transformers`/...）。本周没有拆分，只想跑 `--mode function_call` 的人其实只需要 `openai` + `requests`；知识层的重依赖是函数内 import，不装也能 import 整个项目。这条属于主动不做的取舍，不是遗漏。

## 它现在还不能做什么（诚实边界）

- **子代理只能往下一层，而且只能有一个。** 没有并行派多个子代理、没有结果汇总去重——`delegate_task` 一次只处理一件事，父级要两个结论就得调两次，串行。
- **子代理看不到父级聊天记录。** 任务描述必须自包含（"查什么、判据是什么、输出什么格式"）。父级如果把"上面说的那个公司"这种指代直接传下去，子代理会无从下手——这是刻意的信息隔离，不是缺陷，但用起来要记得。
- **子代理的 token 不计入父级统计**（见口径声明 2）。
- **父级不会自动复核。** 我在 description 里写了"关键数字自己复核"，实测那次它确实复核了；但这是提示词引导，不是代码强制——换个模型或换个问法，它可能直接采信子代理。
- **`query_graph` 只能查我提交的那份小图谱**（`data/cetc/graph`，0.1 MB）。原始的 `index_qwen3`（84 MB 向量索引）、`raw_pdf`（94 MB）等没有提交，所以 `search_report` 在这个包里不可用（`registry.py` 里它的 schema 是注释掉的）。子代理的白名单里也就没有它。
- **没有做层数 > 1 的实测。** 深度闸的代码路径（`depth >= 1` 直接返回失败）写好了，但没有构造过"子代理试图再派一层"的用例来跑——白名单已经让它看不见 `delegate_task`，正常情况下走不到那条分支。

## 建议阅读顺序

本页 → `code/tools/subagent.py`（主体，约 110 行）→ `code/tools/registry.py` 末尾的 schema → `code/outputs/trace_子agent.json` 第 1 步 → 想复现就照「怎么跑」的三条命令。
