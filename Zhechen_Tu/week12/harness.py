"""Two role-scoped model agents and a deterministic parent harness."""
import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

REPO = "nlp-bpQPh/hub-uqEr"
MODEL = "qwen2.5:1.5b"
ROLES = {"directory": ("主分支目录核查员", "list_folders"),
         "reviews": ("作业 PR 核查员", "list_prs")}


def gh(*args):
    return json.loads(subprocess.check_output(["gh", *args], text=True,
                                              timeout=45, stderr=subprocess.PIPE))


def folders():
    items = gh("api", f"repos/{REPO}/contents/Zhechen_Tu?ref=main")
    if not isinstance(items, list) or len(items) >= 1000:
        raise ValueError("incomplete directory listing")
    return sorted(x["name"] for x in items if x["type"] == "dir"
                  and re.fullmatch(r"week\d{2}", x["name"]))


def reviews():
    prs = gh("pr", "list", "-R", REPO, "--author", "tuzhechen2005",
             "--state", "all", "--base", "main", "--limit", "200",
             "--json", "number,state,files,changedFiles")
    if not isinstance(prs, list) or len(prs) >= 200:
        raise ValueError("incomplete PR listing")
    rows = []
    for pr in prs:
        if len(pr["files"]) != pr["changedFiles"]:
            raise ValueError("incomplete PR files")
        weeks = set()
        for f in pr["files"]:
            m = re.match(r"^Zhechen_Tu/(week\d{2})/", f["path"])
            if m:
                weeks.add(m[1])
        for week in sorted(weeks):
            rows.append(dict(week=week, number=pr["number"], state=pr["state"]))
    return rows


def chat(messages):
    if len(messages) == 2:
        fields = {"action": {"type": "string", "enum": ["list_prs", "list_folders"]}}
    else:
        fields = {"missing": {"type": "array", "items": {"type": "string"}}}
    schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    body = dict(model=MODEL, messages=messages, stream=False, format=schema,
                options=dict(temperature=0, seed=12, num_predict=160))
    req = Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=60) as response:
        return json.load(response)["message"]["content"]


def worker(role, weeks, tool, llm):
    title, allowed = ROLES[role]
    log = dict(role=role, started=time.monotonic(), allowed_tool=allowed)
    messages = [
        dict(role="system", content=f"你是{title}。你的唯一可用工具是 {allowed}。"
             '选择工具查询后再分析。现在只返回 JSON，字段 action 的值为工具英文名。'),
        dict(role="user", content="核查目标周次 " + json.dumps(weeks))]
    log["messages"] = messages
    try:
        action = llm(messages)
        messages.append(dict(role="assistant", content=action))
        if json.loads(action) != {"action": allowed}:
            raise ValueError("unauthorized tool or invalid plan")
        data = tool()
        log["observation"] = data
        messages.append(dict(role="user", content="工具数据 " + json.dumps(data) +
                             '。查询完成。仅列出目标范围内未出现的周目录名，返回 JSON，全部出现时返回 {"missing":[]}。' ))
        reply = llm(messages)
        messages.append(dict(role="assistant", content=reply))
        seen = set(data) if role == "directory" else {p["week"] for p in data}
        log["missing"] = sorted(set(weeks)-seen)
        log["model_agrees"] = json.loads(reply) == {"missing": log["missing"]}
        log["status"] = "ok"
    except Exception as exc:
        log.update(status="error", error=type(exc).__name__)
    log["finished"] = time.monotonic()
    return log


def reconcile(weeks, children):
    dirs, prs = children["directory"], children["reviews"]
    rows = []
    for week in weeks:
        found = week in dirs["observation"] if dirs["status"] == "ok" else None
        matches = [p for p in prs["observation"] if p["week"] == week] if prs["status"] == "ok" else None
        states = {p["state"] for p in matches or []}
        if found is None or matches is None:
            status = "数据不完整"
        elif found and "MERGED" in states:
            status = "已合并"
        elif "OPEN" in states:
            status = "待审批"
        elif found or matches:
            status = "需复查"
        else:
            status = "未找到"
        rows.append(dict(week=week, in_main=found, prs=matches, status=status))
    return rows


def dispatch(through, llm=chat, tools=None):
    if not 1 <= through <= 99:
        raise ValueError("through must be 1..99")
    weeks = [f"week{i:02}" for i in range(1, through+1)]
    tools = tools or {"directory": folders, "reviews": reviews}
    start = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {role: pool.submit(worker, role, weeks, tools[role], llm) for role in ROLES}
        children = {role: job.result() for role, job in jobs.items()}
    for child in children.values():
        for key in ("started", "finished"):
            child[key] = round(child[key]-start, 4)
    return dict(utc=utc, model=MODEL, repo=REPO, through=through, children=children,
                report=reconcile(weeks, children))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, default=11)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    result = dispatch(args.through)
    if args.save:
        args.save.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    for name, child in result["children"].items():
        print(name, child["status"], child.get("error", ""), "model_agrees", child.get("model_agrees"))
    for row in result["report"]:
        print(row["week"], row["status"], [p["number"] for p in row["prs"] or []])
    if any(c["status"] != "ok" for c in result["children"].values()):
        raise SystemExit(1)
