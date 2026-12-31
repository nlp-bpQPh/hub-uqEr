"""
子代理派发内核（第十二周作业：在 harness 中派发 subagent）。

对应课堂 PPT 第 18–22 页的六个问题，这里把它们做成可检查的机制：
    1. 初始上下文：blank = 空白对话，只给任务；snapshot = 复制父级已完成的轮次。
    2. 生命周期：spawn 立刻返回「已启动」回执；真正的结果走完成通知队列。
    3. 预算与深度：默认最多 1 层（0 表示禁止派发）、每支最多 8 个名额、
       并发上限、每个子代理的步数上限与超时。
    4. 工具与权限：按预设给工具，只能是父级权限的子集；启动时冻结，运行中不能扩权。
    5. 产出：只回传结构化结果（summary + findings），不把内部对话/工具轨迹写回父状态。
    6. 隔离与传输：本实现选择同进程线程，共享代码目录与语料；独立进程是文档里的扩展方向。

这是一个「内核」，不依赖 LangGraph，也不依赖模型：谁当 worker、给什么工具，
由 SubagentSpec 决定。multi_agent/subagent_workers.py 提供本项目的两个研究 worker，
multi_agent/delegation_nodes.py 把它接进 LangGraph 的 dispatcher / collector 节点。
"""

from __future__ import annotations

import copy
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

from tools import graph_tools, report_tools

CONTEXT_BLANK = "blank"          # 空白对话：只给任务说明与显式参数
CONTEXT_SNAPSHOT = "snapshot"    # 复制父级已完成轮次（只读快照，深拷贝隔离）

DEFAULT_TOOLS: dict[str, Callable[..., dict]] = {
    "search_report": report_tools.search_report,
    "query_graph": graph_tools.query_graph,
}

_MAX_FINDINGS = 24               # 结构化结果里最多保留多少条 findings
_MAX_FINDING_CHARS = 600         # 单条 finding 的 text 上限
_MAX_ERROR_CHARS = 500


# ---------------------------------------------------------------- 异常（统一 error_type）

class DelegationError(Exception):
    error_type = "delegation_error"


class DepthExceeded(DelegationError):
    error_type = "depth_exceeded"


class AgentLimitExceeded(DelegationError):
    error_type = "agent_limit_exceeded"


class PermissionDenied(DelegationError):
    error_type = "permission_denied"


class BudgetExceeded(DelegationError):
    error_type = "budget_exhausted"


class DeadlineExceeded(DelegationError):
    error_type = "timeout"


class InvalidSubagentResult(DelegationError):
    error_type = "invalid_result"


# ---------------------------------------------------------------- 配置对象

@dataclass(frozen=True)
class ToolPolicy:
    """一个子代理启动时拿到工具集。frozenset + frozen dataclass：构造后改不了。"""

    preset: str
    allowed: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if isinstance(self.allowed, str):
            raise ValueError("allowed 应是工具名集合，不是字符串")
        object.__setattr__(self, "allowed", frozenset(self.allowed))


@dataclass(frozen=True)
class RuntimeLimits:
    """一次运行（一支子代理树）的硬上限。默认值对齐课堂里 DSH 的 1 层 / 8 个名额。"""

    max_depth: int = 1
    max_agents_per_branch: int = 8
    max_concurrency: int = 4
    default_max_steps: int = 6
    default_timeout_s: float = 10.0
    join_timeout_s: float = 30.0

    def __post_init__(self) -> None:
        if self.max_depth < 0:
            raise ValueError("max_depth 不能为负")
        if self.max_agents_per_branch < 0:
            raise ValueError("max_agents_per_branch 不能为负")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency 至少为 1")
        if self.default_max_steps < 1:
            raise ValueError("default_max_steps 至少为 1")
        if self.default_timeout_s <= 0:
            raise ValueError("default_timeout_s 必须大于 0")
        if self.join_timeout_s < 0:
            raise ValueError("join_timeout_s 不能为负")


@dataclass(frozen=True)
class SubagentSpec:
    """
    派发一个子代理所需的全部信息。启动时一次性给全：
      - task 是任务说明（两种上下文模式都有）；
      - payload 是任务需要的显式参数（blank 模式靠它把前因后果写全）；
      - context_mode 决定是否额外复制父级的已完成轮次；
      - tools 决定可用工具，只能是父级 ceiling 的子集；
      - max_steps / timeout_s / max_result_chars 是这一个子代理的预算。
    """

    role: str
    task: str
    worker: Callable[["SubagentTask", "SubagentToolbox"], dict]
    tools: ToolPolicy
    context_mode: str = CONTEXT_BLANK
    payload: Mapping[str, Any] = field(default_factory=dict)
    max_steps: int = 6
    timeout_s: float = 10.0
    max_result_chars: int = 4000
    isolation: str = "thread"

    def __post_init__(self) -> None:
        if not callable(self.worker):
            raise ValueError("worker 必须可调用")
        if self.context_mode not in (CONTEXT_BLANK, CONTEXT_SNAPSHOT):
            raise ValueError(f"未知上下文模式：{self.context_mode}")
        if self.isolation != "thread":
            raise ValueError("本实现只支持进程内线程隔离（isolation='thread'）")
        if self.max_steps < 1:
            raise ValueError("max_steps 至少为 1")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s 必须大于 0")
        if self.max_result_chars < 1:
            raise ValueError("max_result_chars 必须大于 0")
        if not isinstance(self.payload, Mapping):
            raise ValueError("payload 必须是映射")
        # 显式参数归子代理所有：每次派发深拷贝一份，父级以后怎么改都不影响它。
        object.__setattr__(self, "payload", MappingProxyType(copy.deepcopy(dict(self.payload))))


@dataclass(frozen=True)
class SubagentTask:
    """worker 收到的东西：任务说明 + 可选的前情快照 + 显式参数。"""

    agent_id: str
    role: str
    instruction: str
    context: dict | None
    payload: dict


# ---------------------------------------------------------------- 内部记录

@dataclass
class _AgentRecord:
    agent_id: str
    seq: int
    run_id: str
    role: str
    worker_name: str
    depth: int
    context_mode: str
    context_keys: tuple[str, ...]
    context_chars: int
    task: str
    preset: str
    allowed_tools: tuple[str, ...]
    max_steps: int
    timeout_s: float
    max_result_chars: int
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_wall: float | None = None
    started_at: float | None = None
    finished_at: float | None = None
    deadline: float | None = None
    elapsed_ms: int | None = None
    steps_used: int = 0
    tool_calls: list[dict] = field(default_factory=list)
    result: dict | None = None
    error_type: str | None = None
    error: str | None = None
    finished: bool = False
    timer: threading.Timer | None = None


@dataclass
class _Run:
    run_id: str
    limits: RuntimeLimits
    lock: threading.Lock = field(default_factory=threading.Lock)
    agents: dict[str, _AgentRecord] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    inbox: queue.Queue = field(default_factory=queue.Queue)
    seq: int = 0
    semaphore: threading.Semaphore | None = None
    active: int = 0
    peak_active: int = 0

    def __post_init__(self) -> None:
        self.semaphore = threading.Semaphore(self.limits.max_concurrency)


def _brief_args(args: dict) -> dict:
    """工具调用参数只留短摘要，供审计；不把长原文塞进日志。"""
    out = {}
    for key, value in args.items():
        text = str(value)
        out[key] = text[:120] + ("…" if len(text) > 120 else "")
    return out


class SubagentToolbox:
    """
    子代理唯一的工具入口。权限、步数、超时都在这里拦，而不是靠 worker 自觉：
      - 不在 allowed_tools 里 -> PermissionDenied（记一条拒绝尝试，不计步数）；
      - 超过 max_steps -> BudgetExceeded；
      - 超过截止时间 -> DeadlineExceeded；
      - 正常执行后把 {name, ok, latency_ms, args} 记入内部轨迹。
    轨迹只用于本次运行的审计导出，不会出现在完成通知里。
    """

    def __init__(self, runtime: "DelegationRuntime", run: _Run, rec: _AgentRecord) -> None:
        self._runtime = runtime
        self._run = run
        self._rec = rec
        self.agent_id = rec.agent_id
        self.allowed_tools = tuple(rec.allowed_tools)
        self.max_steps = rec.max_steps

    @property
    def steps_used(self) -> int:
        with self._run.lock:
            return self._rec.steps_used

    @property
    def steps_left(self) -> int:
        return max(0, self.max_steps - self.steps_used)

    def call(self, name: str, **kwargs) -> dict:
        run, rec = self._run, self._rec
        t0 = time.perf_counter()
        with run.lock:
            if name not in rec.allowed_tools:
                rec.tool_calls.append({
                    "name": name, "ok": False, "error_type": "permission_denied",
                    "latency_ms": 0, "args": _brief_args(kwargs),
                })
                raise PermissionDenied(f"工具 {name} 不在子代理 {rec.agent_id} 的允许清单里")
            if rec.finished:
                raise DeadlineExceeded(f"子代理 {rec.agent_id} 已结束，不能再调用工具")
            if rec.deadline is not None and time.monotonic() > rec.deadline:
                raise DeadlineExceeded(f"子代理 {rec.agent_id} 已超过 {rec.timeout_s:g} 秒")
            if rec.steps_used >= rec.max_steps:
                raise BudgetExceeded(f"子代理 {rec.agent_id} 已达到步数上限 {rec.max_steps}")
            fn = self._runtime.tools.get(name)
            if fn is None:
                raise PermissionDenied(f"工具 {name} 未注册")
            rec.steps_used += 1
        try:
            result = fn(**kwargs)
        except Exception as e:                    # 工具自己崩了：留痕，交给运行时统一报失败
            with run.lock:
                rec.tool_calls.append({
                    "name": name, "ok": False, "error_type": "tool_error",
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                    "error": f"{type(e).__name__}: {e}"[:300], "args": _brief_args(kwargs),
                })
            raise
        entry = {
            "name": name,
            "ok": bool(result.get("ok")) if isinstance(result, dict) else True,
            "error_type": result.get("error_type") if isinstance(result, dict) else None,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "args": _brief_args(kwargs),
            "content_chars": len(str(result.get("content", ""))) if isinstance(result, dict) else 0,
        }
        with run.lock:
            rec.tool_calls.append(entry)
        return result


class DelegationRuntime:
    """
    管一次运行里所有子代理的启动、限额、完成通知与审计导出。

    关键点：父节点只从 collect() 拿到「完成通知」，通知里只有最终结果与用量；
    子代理内部的 task.context、tool_calls、原始对话都留在 runtime 的台账里，
    不会写进父级共享状态。这就是课堂里说的「父代理拿到的只是子代理最后说出口的结论」。
    """

    def __init__(self, limits: RuntimeLimits | None = None,
                 tools: Mapping[str, Callable[..., dict]] | None = None) -> None:
        self._limits = limits or RuntimeLimits()
        self.tools: dict[str, Callable[..., dict]] = dict(tools or DEFAULT_TOOLS)
        self._runs: dict[str, _Run] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------- 运行生命周期
    def begin_run(self, run_id: str) -> None:
        if not run_id:
            raise ValueError("run_id 不能为空")
        with self._lock:
            if run_id not in self._runs:
                self._runs[run_id] = _Run(run_id=run_id, limits=self._limits)

    def limits_for(self, run_id: str) -> RuntimeLimits:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise KeyError(run_id)
            return run.limits

    # ---------------------------------------------------------- 派发
    def spawn(self, run_id: str, spec: SubagentSpec, *, parent_depth: int = 0,
              parent_ceiling: Mapping[str, Any] | set[str] | frozenset[str] | None = None,
              context: dict | None = None) -> dict:
        """
        派发一个子代理，立刻返回启动回执（或拒绝原因）。不等待 worker 跑完。

        父级把「自己允许的工具集合」作为 parent_ceiling 传进来；子代理只能要它的子集。
        context 只在 snapshot 模式生效；blank 模式即使传了也会被忽略。
        """
        if not isinstance(spec, SubagentSpec):
            return self._rejected("bad_spec", "spec 必须是 SubagentSpec")
        if not isinstance(parent_depth, int) or parent_depth < 0:
            return self._rejected("bad_spec", "parent_depth 必须是非负整数")
        try:
            self.begin_run(run_id)
        except ValueError as e:
            return self._rejected("bad_spec", str(e))
        run = self._runs[run_id]
        child_depth = parent_depth + 1
        requested = frozenset(spec.tools.allowed)
        try:
            if run.limits.max_depth <= 0 or child_depth > run.limits.max_depth:
                raise DepthExceeded(
                    f"当前 max_depth={run.limits.max_depth}，再派一层会到第 {child_depth} 层，已拒绝")
            if spec.context_mode == CONTEXT_SNAPSHOT and not isinstance(context, dict):
                raise DelegationError("snapshot 模式需要传入父级已完成轮次的快照 dict")
            ceiling = frozenset(parent_ceiling or ())
            if not requested.issubset(ceiling):
                extra = "、".join(sorted(requested - ceiling)) or "（空）"
                raise PermissionDenied(f"申请的工具超出父级权限：{extra}")
            unknown = requested - set(self.tools)
            if unknown:
                raise PermissionDenied(f"申请了未注册的工具：{'、'.join(sorted(unknown))}")

            ctx_copy = copy.deepcopy(context) if spec.context_mode == CONTEXT_SNAPSHOT else None
            context_keys = tuple(sorted(ctx_copy)) if isinstance(ctx_copy, dict) else ()
            context_chars = len(json.dumps(ctx_copy, ensure_ascii=False)) if ctx_copy is not None else 0
            with run.lock:
                if len(run.agents) >= run.limits.max_agents_per_branch:
                    raise AgentLimitExceeded(
                        f"本支子代理名额已用完（上限 {run.limits.max_agents_per_branch} 个）")
                run.seq += 1
                agent_id = f"sa-{run.seq:03d}"
                rec = _AgentRecord(
                    agent_id=agent_id, seq=run.seq, run_id=run_id, role=spec.role,
                    worker_name=getattr(spec.worker, "__name__", "worker"), depth=child_depth,
                    context_mode=spec.context_mode, context_keys=context_keys,
                    context_chars=context_chars, task=spec.task, preset=spec.tools.preset,
                    allowed_tools=tuple(sorted(requested)), max_steps=spec.max_steps,
                    timeout_s=spec.timeout_s, max_result_chars=spec.max_result_chars,
                )
                run.agents[agent_id] = rec
                run.order.append(agent_id)
        except DelegationError as e:
            return self._rejected(e.error_type, str(e))

        receipt = {
            "ok": True, "event": "started", "status": "running", "run_id": run_id,
            "agent_id": agent_id, "seq": rec.seq, "role": rec.role,
            "context_mode": rec.context_mode, "context_keys": list(rec.context_keys),
            "context_chars": rec.context_chars, "depth": rec.depth,
            "preset": rec.preset, "allowed_tools": list(rec.allowed_tools),
            "max_steps": rec.max_steps, "timeout_s": rec.timeout_s,
            "isolation": spec.isolation,
        }
        threading.Thread(
            target=self._run_agent, args=(run, rec, spec, ctx_copy),
            name=f"subagent-{agent_id}", daemon=True,
        ).start()
        return receipt

    @staticmethod
    def _rejected(error_type: str, message: str) -> dict:
        return {"ok": False, "event": "rejected", "status": "rejected",
                "error_type": error_type, "error": message}

    # ---------------------------------------------------------- worker 执行
    def _run_agent(self, run: _Run, rec: _AgentRecord, spec: SubagentSpec,
                   ctx_copy: dict | None) -> None:
        acquired = entered = False
        timer: threading.Timer | None = None
        try:
            run.semaphore.acquire()              # type: ignore[union-attr]
            acquired = True
            with run.lock:
                if rec.finished:                 # 还在排队时已被等待方判超时
                    return
                run.active += 1
                entered = True
                run.peak_active = max(run.peak_active, run.active)
                rec.status = "running"
                rec.started_at = time.monotonic()
                rec.started_wall = time.time()
                rec.deadline = rec.started_at + rec.timeout_s
            timer = threading.Timer(rec.timeout_s, self._on_timeout, args=(run, rec))
            timer.daemon = True
            with run.lock:
                rec.timer = timer
            timer.start()
            task = SubagentTask(
                agent_id=rec.agent_id, role=rec.role, instruction=spec.task,
                context=copy.deepcopy(ctx_copy) if ctx_copy is not None else None,
                payload=copy.deepcopy(dict(spec.payload)),
            )
            toolbox = SubagentToolbox(self, run, rec)
            result = spec.worker(task, toolbox)
            self._finish_from_worker(run, rec, result)
        except BudgetExceeded as e:
            self._finish_failure(run, rec, "budget_exhausted", e.error_type, str(e))
        except DeadlineExceeded as e:
            self._finish_failure(run, rec, "timeout", e.error_type, str(e))
        except PermissionDenied as e:
            self._finish_failure(run, rec, "failed", e.error_type, str(e))
        except Exception as e:                   # worker 自身异常：不拖垮父流程，变成失败通知
            self._finish_failure(run, rec, "failed", "worker_error", f"{type(e).__name__}: {e}")
        finally:
            if timer is not None:
                timer.cancel()
            if acquired:
                run.semaphore.release()          # type: ignore[union-attr]
            if entered:
                with run.lock:
                    run.active -= 1

    def _on_timeout(self, run: _Run, rec: _AgentRecord) -> None:
        self._finish_failure(run, rec, "timeout", "timeout",
                             f"子代理运行超过 {rec.timeout_s:g} 秒，已被父级按超时收口")

    def _finish_from_worker(self, run: _Run, rec: _AgentRecord, result: Any) -> None:
        try:
            if not isinstance(result, dict):
                raise InvalidSubagentResult("worker 必须返回 dict")
            status = result.get("status", "completed")
            if status not in ("completed", "budget_exhausted", "failed"):
                raise InvalidSubagentResult(f"worker 返回了未知状态：{status}")
            summary = result.get("summary")
            if not isinstance(summary, str):
                raise InvalidSubagentResult("worker 结果的 summary 必须是字符串")
            findings = result.get("findings", [])
            if not isinstance(findings, list):
                raise InvalidSubagentResult("worker 结果的 findings 必须是列表")
        except InvalidSubagentResult as e:
            self._finish_failure(run, rec, "failed", e.error_type, str(e))
            return

        truncated = bool(result.get("truncated"))
        if len(summary) > rec.max_result_chars:
            summary = summary[:rec.max_result_chars - 1] + "…"
            truncated = True
        if len(findings) > _MAX_FINDINGS:
            truncated = True
        clean_findings = []
        for item in findings[:_MAX_FINDINGS]:
            if not isinstance(item, dict):
                truncated = True
                continue
            clean = copy.deepcopy(item)
            text = clean.get("text")
            if isinstance(text, str) and len(text) > _MAX_FINDING_CHARS:
                clean["text"] = text[:_MAX_FINDING_CHARS - 1] + "…"
                truncated = True
            clean_findings.append(clean)
        error_type = result.get("error_type")
        if status == "failed" and not error_type:
            error_type = "worker_failed"
        if status == "budget_exhausted" and not error_type:
            error_type = "budget_exhausted"
        error = result.get("error")
        if error is not None:
            error = str(error)[:_MAX_ERROR_CHARS]
        self._finish(run, rec, status=status, error_type=error_type, error=error,
                     result={"summary": summary, "findings": clean_findings, "truncated": truncated})

    def _finish_failure(self, run: _Run, rec: _AgentRecord, status: str,
                        error_type: str, error: str) -> None:
        self._finish(run, rec, status=status, error_type=error_type, error=error,
                     result={"summary": "", "findings": [], "truncated": False})

    def _finish(self, run: _Run, rec: _AgentRecord, *, status: str,
                result: dict | None, error_type: str | None, error: str | None) -> bool:
        timer = None
        with run.lock:
            if rec.finished:                     # 幂等：超时与 worker 完成只认第一个
                return False
            rec.finished = True
            rec.status = status
            rec.error_type = error_type
            rec.error = error[:_MAX_ERROR_CHARS] if error else None
            rec.result = result if result is not None else {
                "summary": "", "findings": [], "truncated": False}
            rec.finished_at = time.monotonic()
            if rec.started_at is not None:
                rec.elapsed_ms = int((rec.finished_at - rec.started_at) * 1000)
            else:
                rec.elapsed_ms = 0
            timer = rec.timer
            rec.timer = None
            notification = {
                "type": "subagent.completed", "event": "completed", "run_id": run.run_id,
                "agent_id": rec.agent_id, "seq": rec.seq, "role": rec.role,
                "status": rec.status,
                "result": copy.deepcopy(rec.result),
                "usage": {
                    "steps": rec.steps_used, "max_steps": rec.max_steps,
                    "tool_calls": len(rec.tool_calls), "elapsed_ms": rec.elapsed_ms,
                },
                "error_type": rec.error_type, "error": rec.error,
            }
        if timer is not None:
            timer.cancel()
        run.inbox.put(notification)
        return True

    # ---------------------------------------------------------- 父级收通知
    def collect(self, run_id: str, agent_ids: list[str], timeout: float | None = None) -> list[dict]:
        """
        等这些子代理的完成通知。返回按派发序号排好的通知列表。
        超时还没交作业的，由父级强制收口为 status=timeout 的通知——父流程不会无限等。
        """
        run = self._runs.get(run_id)
        if run is None:
            return []
        expected = list(dict.fromkeys(agent_ids))
        expected_set = set(expected)
        limit = run.limits.join_timeout_s if timeout is None else timeout
        deadline = time.monotonic() + max(0.0, limit)
        notifications: dict[str, dict] = {}

        def accept(item: dict) -> None:
            agent_id = item.get("agent_id")
            if agent_id in expected_set and agent_id not in notifications:
                notifications[agent_id] = item

        while len(notifications) < len(expected_set):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                accept(run.inbox.get(timeout=remaining))
            except queue.Empty:
                break

        missing = [agent_id for agent_id in expected if agent_id not in notifications]
        for agent_id in missing:
            rec = run.agents.get(agent_id)
            if rec is not None:
                self._finish_failure(run, rec, "timeout", "timeout",
                                     "等待完成通知超时，父级已停止等待")
        while len(notifications) < len(expected_set):
            try:
                accept(run.inbox.get_nowait())
            except queue.Empty:
                break

        # 理论上不会走到这里；若回执与运行时记录对不上，也给父级一份明确的失败通知。
        for agent_id in expected:
            if agent_id not in notifications:
                rec = run.agents.get(agent_id)
                notifications[agent_id] = {
                    "type": "subagent.completed", "event": "completed", "run_id": run_id,
                    "agent_id": agent_id, "seq": rec.seq if rec else 0,
                    "role": rec.role if rec else "unknown", "status": "failed",
                    "result": {"summary": "", "findings": [], "truncated": False},
                    "usage": {"steps": 0, "max_steps": 0, "tool_calls": 0, "elapsed_ms": 0},
                    "error_type": "missing_agent", "error": "运行时没有这个子代理的记录",
                }
        return sorted(notifications.values(),
                      key=lambda n: (n.get("seq", 0), str(n.get("agent_id", ""))))

    # ---------------------------------------------------------- 审计导出
    def export_run(self, run_id: str) -> dict:
        """给命令行/页面留档用的完整台账；与父状态分开，不进入父模型上下文。"""
        run = self._runs.get(run_id)
        if run is None:
            return {"run_id": run_id, "spawned": 0, "agents": []}
        with run.lock:
            agents = []
            for agent_id in run.order:
                rec = run.agents[agent_id]
                agents.append({
                    "agent_id": rec.agent_id, "seq": rec.seq, "role": rec.role,
                    "worker": rec.worker_name, "depth": rec.depth, "status": rec.status,
                    "context_mode": rec.context_mode, "context_keys": list(rec.context_keys),
                    "context_chars": rec.context_chars, "task": rec.task,
                    "preset": rec.preset, "allowed_tools": list(rec.allowed_tools),
                    "max_steps": rec.max_steps, "steps_used": rec.steps_used,
                    "timeout_s": rec.timeout_s, "elapsed_ms": rec.elapsed_ms,
                    "result": copy.deepcopy(rec.result), "error_type": rec.error_type,
                    "error": rec.error, "tool_calls": copy.deepcopy(rec.tool_calls),
                })
            limits = run.limits
            return {
                "run_id": run_id, "isolation": "thread", "spawned": len(agents),
                "peak_concurrency": run.peak_active,
                "limits": {
                    "max_depth": limits.max_depth,
                    "max_agents_per_branch": limits.max_agents_per_branch,
                    "max_concurrency": limits.max_concurrency,
                    "default_max_steps": limits.default_max_steps,
                    "default_timeout_s": limits.default_timeout_s,
                    "join_timeout_s": limits.join_timeout_s,
                },
                "agents": agents,
            }
