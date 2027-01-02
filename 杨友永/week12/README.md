# week12 · 行程规划型 Agent（Trip Planning Agent）

一句自然语言出行需求 → **需求解析 → 主 Agent 拆解 → 5 个子 Agent 并行 → 主 Agent 汇总** → 一份完整行程（时间线 / 交通 / 航班 / 天气 / 风险 / checklist）。

> 示例（默认任务）：2026-12-31 上海森兰花园城 → 三亚鹿回头风景区。
> LLM = DeepSeek；天气 / 路径 / 航班 用免 key 的开放 API。

```bash
cd week12
python check_env.py
python main.py                                         # 默认示例任务
python main.py "12月31日从上海森兰花园城到三亚鹿回头风景区"
python main.py --origin 上海森兰花园城 --destination 三亚鹿回头风景区 --date 2026-12-31
```

## 五步流程

```
用户一句话
   │
   ▼ ① 需求解析（DeepSeek）→ TripRequest
   │    origin / destination / date / origin_city / destination_city
   │    origin_airport / destination_airport / need_flight / travelers / preferences
   ▼ ② 主 Agent 拆解（DeepSeek → JSON，校验不合法回退 build_plan(request)）
   │    weather（上海+三亚）· ground（森兰花园城→浦东机场）· flight（浦东→成都）
   │    train（12306 高铁/动车）· ground（凤凰机场→鹿回头）
   ▼ ③ 5 个子 Agent 并行（ThreadPoolExecutor）
   │    Agent1 天气 · Agent2 地面 · Agent3 航班 · Agent4 高铁 · Agent5 地面
   ▼ ④ 主 Agent 汇总（DeepSeek，带「时间算术必须自洽」硬约束）
   │    时间线：起床→出门→到机场→值机→航班→到达→景区
   ▼ ⑤ 保存 outputs/plan_*.md / .json
```

## TripRequest（结构化需求）

`agents/request_parser.py` 用 DeepSeek 从自然语言里抽取：

| 字段 | 例 |
|---|---|
| `origin` / `destination` | 上海森兰花园城 / 三亚鹿回头风景区 |
| `date` | 2026-12-31（相对日期「明天」会换算） |
| `origin_city` / `destination_city` | 上海 / 三亚 |
| `origin_airport` / `destination_airport` | 上海浦东国际机场 / 三亚凤凰国际机场 |
| `need_flight` | true（同城或「不需要坐飞机」→ false，就只规划地面直达） |
| `travelers` · `preferences` | 1 · ["当天出发", …] |

`need_flight=false` 时，`build_plan()` 自动改成 `weather + 1 个 ground`（不再要 flight）。

## 目录

```
week12/
├── main.py                    入口（自然语言 / --origin --destination --date）
├── config.py                  key / 默认日期 / API URL / 并行数
├── agents/
│   ├── trip_agent.py          ★ TripPlanAgent：解析 → Supervisor → 行程
│   ├── train_agent.py         ★ 城际铁路（12306）
│   ├── request_parser.py      ★ 自然语言 → TripRequest（DeepSeek JSON）
│   ├── supervisor.py          主 Agent：拆解 → 并行派发 → 汇总
│   ├── weather_agent.py       Agent1 天气（Open-Meteo）
│   ├── ground_agent.py        Agent2 & Agent4 地面（OSRM + DeepSeek）
│   ├── flight_agent.py        Agent3 航班（携程时刻表）
│   └── llm.py                 DeepSeek 客户端（json_call / 用量统计）
├── tools/  geo · weather · route · flights · **trains** · websearch · fetcher
├── outputs/  plan_*.md/json · latest.md/json · subagent_data.json · flights_cache.json
├── tests/mock_demo.py         无 Key 干跑（FakeLLM）
└── check_env.py  requirements.txt
```

## 子 Agent 和外部 API

| 子 Agent | 数据源 | 说明 |
|---|---|---|
| Agent1 天气 | Open-Meteo forecast | 出发地+目的地当日 tmax/tmin/降水概率/风速 |
| Agent2 / 4 地面 | OSRM（OSM 路由）+ DeepSeek | 距离/驾车时长来自 OSRM；3~4 种方式（时长/费用/风险）由 DeepSeek 基于距离生成 |
| Agent3 航班 | 携程航班时刻表（搜索抓取） | 浦东→凤凰 8 班 + 参考票价（非实时） |
| **新：城际铁路 Agent** | **12306**（session cookie 查询） | 高铁/动车 车次、时刻、余量、参考票价（距离×0.46 元/km） |
| 地理编码 | 内置表 → Open-Meteo → Photon → LLM 估算 | `tools/geo.geocode()` 支持任意地点 |

## 本次实跑数据（2026-12-31）

- 天气：上海 毛毛雨 2.1~8.7°C 降水 86%；三亚 阴 20.2~27.6°C 降水 4%
- 地面：森兰花园城→浦东机场 43.5 km；凤凰机场→鹿回头 20.3 km
- 航班：MU426 08:20→11:45（推荐）、MU5373 09:55→13:40 … 共 8 班
- 需求解析：origin_city 上海 → destination_city 三亚，airports 浦东国际 → 凤凰国际
- 运行：5 次 LLM 调用（解析1 + 拆解1 + 地面选项2 + 汇总1），25.5s；
  4 个子 Agent 并行 5.3s（串行合计 11.2s）

## 关键设计

- **不绑定例子**：任意 origin/destination/date 都能走；同城/不需要飞机自动降级为地面直达
- **并行**：`ThreadPoolExecutor(max_workers=4)`；单个子 Agent 异常只返回 `ok:false`，不影响其他
- **拆解校验**：`Supervisor._valid(plan, request)`；不合法→`build_plan(request)` 兜底
- **数字不编造**：synthesis prompt 限定数字只能来自子 Agent 结果
- **时间算术自洽**：到机场=起飞−2h，出门=到机场−交通时长，起床=出门−准备时长
- **费用是估算**：GroundAgent 的 `cost_cny` 由 DeepSeek 基于 OSRM 距离估算（带 confidence）；
  航班票价为公开区间参考价（非实时）
- **无 key API**：Open-Meteo / OSRM / 携程时刻表（搜索）

## Key

`week12/.env` 里写 `DEEPSEEK_API_KEY=sk-xxx`（当前已填）。
没有 Key 时 `python tests/mock_demo.py` 可以看编排结构。
