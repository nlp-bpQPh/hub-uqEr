# harness_lab — LangGraph 投研小组（第十二周：主代理派发子代理）

一个打开就能跑的多智能体演示，配一个单文件网页。第十二周作业在本项目里实现了**在 harness 中派发 subagent**：主代理规划后派发研究子代理，立刻拿到“已启动”回执；子代理干完只通过完成通知交回结论与出处，主上下文看不到它们内部的原段与工具轨迹。分析、撰稿、规则审查、拒答和退回边保持原样，离线与真模型两种模式都保留。

完整的作业说明、六个设计问题对照、实测数字与边界见 [`HOMEWORK_WEEK12.md`](HOMEWORK_WEEK12.md)。

> 目录说明：本 `week12/` 是**课下作业**的独立完整实现；工作区里的 `../code/` 是**课上原始项目**，保持未修改，用来对照。

在项目根目录（本作业目录 `week12/`）下执行：

```bash
pip install -r requirements.txt
python multi_agent/run_team.py      # 离线默认题：派发子代理，打印台账与逐节点日志
python multi_agent/run_team.py --legacy   # 旧基线：两路检索并行，不派发子代理
python multi_agent/run_team.py --json     # 输出完整记录（含 subagent_runs）
python -m unittest discover -s tests -v   # 13 项子代理内核与集成测试
python serve.py --port 8010               # 网页：http://127.0.0.1:8010/team/
```

离线模式不需要 API Key；真模型模式设置 `LLM_API_KEY`（或在 `DEEPSEEK_API_KEY` 里设置）并在页面切到「真模型」，详见 `USAGE_GUIDE.md`。

## 它演示什么

- **派发是异步生命周期**：`dispatcher` 调 `runtime.spawn()` 立刻返回 `event="started"` 回执，不傻等；子代理在后台线程跑完，通过队列送来 `subagent.completed` 完成通知，`collector` 才合并结果。
- **初始上下文两种模式**：年报检索子代理用 `snapshot`（深拷贝规划节点完成的 `question/scope/plan`），图谱子代理用 `blank`（不带父对话，问题/公司/年份全写在任务里）。
- **预算与权限有硬上限**：默认最多 1 层（0 禁止派发）、每支 8 个名额、并发 4、每个子代理 6 步 / 10 秒；工具按预设冻结，只能取父级权限的子集，运行中越权会被拒绝。
- **只交结论**：子代理返回 `{status, summary, findings}` 结构化结果；完成通知不含工具轨迹，完整 `tool_calls` 只留在运行记录的 `subagent_runs` 审计区。
- **数字不由模型写**：模型只能从 11 项行项目菜单里挑名字，数值由代码按表头从年报里取、派生值由安全计算器算。
- **规则审查 + 拒答**：审查不通过退回重写，最多退回 2 次（最多 10 步）；材料答不了就拒答并说明原因。
- **旧基线可对照**：`--legacy` 仍是原来的两路检索并行图；默认子代理流程的默认题仍是 8 步、退回 1 次、20 条证据、6 个取数、5 个派生值。

## 目录

```
week12/
├── common/        路径、LLM 客户端（OpenAI 兼容）、语料检索 / 图谱查询 / 行项目取数
├── multi_agent/   LangGraph 投研小组与第十二周子代理层
│   ├── delegation.py          子代理内核：规格、权限、限额、派发、完成通知、超时收口
│   ├── subagent_workers.py    年报检索 / 图谱检索两个 worker 与规格工厂
│   ├── delegation_nodes.py    dispatcher / collector 两个 LangGraph 节点
│   ├── research.py            新旧路径共用的证据筛选规则
│   ├── state.py               共享状态（新增 run_id / delegations / notifications）
│   ├── nodes.py               规划、分析、撰稿、审查与旧检索节点
│   ├── graph.py               旧并行图 + 第十二周默认子代理图
│   ├── run_team.py            CLI 入口、示例问题、run_team()
│   └── page/index.html        单文件网页（含子代理台账）
├── tools/         检索、图谱、安全计算器（统一 {ok, content, error_type, latency_ms} 返回）
├── tests/         13 项自动化测试
├── data/          演示语料（4 份年报切片，571 块）与本地图谱（26 节点、110 边）
├── outputs/logs/  最近一次运行记录 team_run.json（每次运行覆盖）
├── outputs/screenshots/  页面渲染截图（第十二周）
├── serve.py       页面服务（Python 标准库，只监听 127.0.0.1）
├── requirements.txt
├── HOMEWORK_WEEK12.md  第十二周作业报告
├── README.md / ARCHITECTURE.md / USAGE_GUIDE.md / RESUME_GUIDE.md
```

## 从哪里读起

1. `HOMEWORK_WEEK12.md`：作业做了什么、对应 PPT 的六个问题、怎么运行、实测与边界。
2. `multi_agent/delegation.py`：`spawn()` 为何立刻返回、工具权限/步数/超时在哪里拦、完成通知为什么只有最终结果。
3. `multi_agent/subagent_workers.py`：两种上下文模式分别怎么用、两个研究子代理各自能调什么工具。
4. `multi_agent/delegation_nodes.py` 与 `graph.py`：派发和回收如何成为两个图节点，主流程怎么等通知。
5. `multi_agent/nodes.py`：分析、撰稿、审查、拒答与退回条件边（第十二周未改其逻辑）。
6. `tests/test_subagent.py`：直接可跑的 13 项机制验证。
