"""网页工作台的项目版本、单方向补研和决策摘要。"""
import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from multi_agent import run_research as core
from tools.web_search import search_web

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "outputs/research_workspace.sqlite3"
SAMPLE = ROOT / "robot_market_report_retry.json"
BRIEF_FIELDS = {"template": "研究类型", "decision": "业务决策", "product": "产品及价格带",
                "region": "目标市场", "period": "研究周期", "channels": "候选渠道或品牌",
                "focus": "研究维度", "evidence": "证据要求"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect():
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DATABASE, timeout=15)
    db.row_factory = sqlite3.Row
    return db


def initialize():
    with closing(connect()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS revisions (
            project TEXT, version INTEGER, title TEXT, label TEXT, created TEXT, data TEXT,
            PRIMARY KEY(project,version))""")
        if SAMPLE.exists() and not db.execute("SELECT 1 FROM revisions WHERE project='example'").fetchone():
            report = json.loads(SAMPLE.read_bytes())
            report["brief"] = {"template": "市场概览", "decision": report["question"], "region": "中国大陆"}
            db.execute("INSERT OR IGNORE INTO revisions VALUES(?,?,?,?,?,?)",
                       ("example", 1, "中国扫地机器人市场", "导入课堂实跑报告", now(), json.dumps(report, ensure_ascii=False)))


def projects():
    with closing(connect()) as db:
        return [dict(r) for r in db.execute("""SELECT project,title,version,created FROM revisions r
            WHERE version=(SELECT MAX(version) FROM revisions WHERE project=r.project) ORDER BY created DESC,rowid DESC""")]


def history(project):
    with closing(connect()) as db:
        return [dict(r) for r in db.execute("SELECT version,label,created FROM revisions WHERE project=? ORDER BY version DESC", (project,))]


def read(project, version=0):
    with closing(connect()) as db:
        row = db.execute("""SELECT version,data FROM revisions WHERE project=? AND (?=0 OR version=?)
                            ORDER BY version DESC LIMIT 1""", (project, version, version)).fetchone()
    if not row:
        raise KeyError("找不到项目或版本")
    return {"project": project, "version": row["version"], "report": json.loads(row["data"])}


class Conflict(ValueError):
    pass


def save(project, base, report, label):
    project = project or uuid.uuid4().hex
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        last = db.execute("SELECT version,title FROM revisions WHERE project=? ORDER BY version DESC LIMIT 1", (project,)).fetchone()
        if base != (last["version"] if last else 0):
            raise Conflict("项目已有新版本，请重新打开最新版本后再操作")
        title = last["title"] if last else report["brief"]["decision"][:75]
        db.execute("INSERT INTO revisions VALUES(?,?,?,?,?,?)", (project, base+1, title, label, now(), json.dumps(report, ensure_ascii=False)))
    return {"project": project, "version": base+1, "report": report}


def brief_question(brief):
    if not isinstance(brief, dict) or not str(brief.get("decision","")).strip():
        raise ValueError("请填写业务决策")
    return "\n".join(f"{label}：{str(brief[key]).strip()}" for key,label in BRIEF_FIELDS.items() if brief.get(key))


def ask(role, data):
    try:
        return core.ask_json(role, data)
    except json.JSONDecodeError:
        return core.ask_json(role+"\n请缩短回答，输出完整合法 JSON。", data)


def gaps(report):
    return [f"{s['angle']}：{s['gap']}" for s in report.get("sections", []) if s.get("gap")]


def revise_section(report, index, operation, note):
    sections = report.get("sections", [])
    if not isinstance(index,int) or not 0 <= index < len(sections):
        raise ValueError("研究方向无效")
    section = sections[index]
    sources = section["sources"]
    if operation not in ("reanalyze","search","follow"):
        raise ValueError("补研方式无效")
    if operation == "search":
        seen = {s["url"] for s in sources.values()}
        query = note.strip() or section["query"]
        for hit in search_web(query):
            if hit["url"] not in seen:
                number = max([int(k.split(".")[-1]) for k in sources] or [0])+1
                sources[f"S{index+1}.{number}"] = hit
                seen.add(hit["url"])
    if operation == "follow" and not note.strip():
        raise ValueError("请填写追问")
    if not sources:
        raise ValueError("本方向还没有来源，请先补充搜索")
    reply = ask(core.WORKER, {"question": report["question"], "angle": section["angle"],
                              "instruction": note, "previous_findings": section["findings"], "sources":sources})
    findings = core.cited_findings(reply, sources)
    if not findings and operation != "search":
        raise ValueError("未生成带有效来源的发现。上一版本已保留。")
    if operation == "reanalyze" and findings:
        section["findings"] = findings
    else:
        texts = {f["text"] for f in section["findings"]}
        section["findings"].extend(f for f in findings if f["text"] not in texts)
    section["gap"] = reply.get("gap") or ("" if findings else "新增搜索未产生可引用的发现")
    section.setdefault("research_log", []).append({"operation":operation,"instruction":note,"at":now()})
    report["gaps"] = gaps(report)
    report["summary_pending"] = True


DECISION = """你是为业务负责人写决策摘要的主 Agent。输入含研究简报、各方向发现、缺口和人工核验。
仅使用提供的来源编号，尊重标记为有争议的证据，区分事实和建议。
返回 JSON：findings 数组（每项 text 和 source_ids）；implications 数组（同格式，说明对业务的含义）；
actions 数组（每项 text 和 source_ids，text 同时说明建议行动和成立条件）；assumptions 字符串数组（待确认假设）。"""


def summarize(report):
    evidence = [{k:s[k] for k in ("angle","findings","gap")} for s in report.get("sections",[])]
    ids = {i for s in evidence for f in s["findings"] for i in f["source_ids"]}
    if not ids:
        raise ValueError("请先取得至少一条带来源的发现")
    reply = ask(DECISION, {"brief":report["brief"],"sections":evidence,"reviews":report.get("reviews",{})})
    summary = core.cited_findings(reply,ids)
    if not summary:
        raise ValueError("新摘要缺少有效引用，已保留原摘要")
    report.update(summary=summary, summary_pending=False, gaps=gaps(report))
    report["decision_view"] = {key:core.cited_findings({"findings":reply.get(key)},ids) for key in ("implications","actions")}
    report["decision_view"]["assumptions"] = [v for v in reply.get("assumptions",[]) if isinstance(v,str) and v.strip()]


def handle(action, payload):
    if action in ("plan","run"):
        brief = payload["brief"]
        question = brief_question(brief)
        if action == "plan":
            plan = ask(core.PLANNER, {"question":question,"today":now()[:10]})
            plan["tasks"] = core.task_plan(plan)
            return plan
        report = core.run_research(question, ask=ask, plan=payload["plan"])
        report["brief"] = brief
        if report.get("summary"):
            try:
                summarize(report)
            except Exception as exc:
                report["gaps"].append(f"业务摘要尚待更新（{type(exc).__name__}）")
        return save(payload.get("project"), int(payload.get("base",0)),report,"运行研究计划")
    project, base = payload["project"], int(payload["base"])
    snapshot = read(project)
    if snapshot["version"] != base:
        raise Conflict("请打开项目的最新版本后再保存")
    report = snapshot["report"]
    if action == "refine":
        mode = payload["operation"]
        revise_section(report,payload["index"],mode,str(payload.get("note","")))
        label = {"reanalyze":"重新分析已有来源","search":"补充搜索","follow":"追问研究员"}[mode]
    elif action == "summary":
        summarize(report)
        label = "更新决策摘要"
    elif action == "review":
        claim, source = payload["claim"], payload["source"]
        claims = list(report.get("summary",[])) + [f for s in report.get("sections",[]) for f in s["findings"]]
        if not any(f["text"] == claim and source in f["source_ids"] for f in claims):
            raise ValueError("该来源不属于选定结论")
        item = {k:str(payload.get(k,"")).strip() for k in ("status","date","period","scope","metric","kind","quote","note")}
        if item["status"] not in ("待核实","已核对","有争议"):
            raise ValueError("核验状态无效")
        report.setdefault("reviews",{}).setdefault(claim,{})[source] = item
        report["summary_pending"] = True
        label = "保存证据核验"
    else:
        raise ValueError("未知操作")
    return save(project, base,report,label)
