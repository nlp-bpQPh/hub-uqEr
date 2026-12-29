import json
from typing import Optional

from llm_client2 import llm_chat

FC_SYSTEM = "你是市场调研助手。可以调用工具联网收集资料，最后给出带来源的报告。"


def build_tool_schema(tools: dict) -> list:
    """把 {name: (fn, desc, parameters)} 转成 OpenAI tools 格式参数。"""
    return [
        {"type": "function",
         "function": {"name": name, "description": desc, "parameters": params}}
        for name, (fn, desc, params) in tools.items()
    ]


def _assistant_message(msg) -> dict:
    """把 assistant message 转回 messages 可用的 dict，必须原样带回 tool_calls。"""
    out = {"role": "assistant", "content": msg.content or ""}
    tool_calls = getattr(msg, "tool_calls", None) or []
    if tool_calls:
        out["tool_calls"] = [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name,
                          "arguments": tc.function.arguments or "{}"}}
            for tc in tool_calls
        ]
    return out


class FunctionCallingAgent:
    """主 agent 和 subagent 共用的循环，区别只在 tools 字典。"""

    def __init__(self, agent_name: str, tools: dict, max_steps: int = 6,
                 system_prompt: Optional[str] = None):
        self.agent_name = agent_name
        self.tools = tools
        self.max_steps = max_steps
        self.system_prompt = system_prompt or FC_SYSTEM
        self.tool_schemas = build_tool_schema(tools)
        self.trace = []

    def run(self, question: str, shared_state: dict = None) -> dict:

        self.trace = []
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]
        final_answer = ""

        for step_idx in range(self.max_steps):
            msg = llm_chat(messages, tools=self.tool_schemas)

            tool_calls = getattr(msg, "tool_calls", None) or []
            thought = (msg.content or "").strip()
            messages.append(_assistant_message(msg))

            if not tool_calls:
                final_answer = thought
                self.trace.append({
                    "idx": step_idx, "agent": self.agent_name,
                    "thought": thought, "action": "Final Answer",
                    "action_input": final_answer, "observation": None})
                break

            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                observation = self._exec_tool(name, args, shared_state)
                self.trace.append({
                    "idx": step_idx, "agent": self.agent_name,
                    "thought": thought, "action": name,
                    "action_input": json.dumps(args, ensure_ascii=False),
                    "observation": observation})

                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": observation})
        else:
            # 超过 max_steps，强制收尾
            last_obs = self.trace[-1]["observation"] if self.trace else ""
            final_answer = "（已达最大步数）" + (last_obs or "")
            self.trace.append({
                "idx": self.max_steps, "agent": self.agent_name,
                "thought": "达到步数上限", "action": "Final Answer",
                "action_input": final_answer, "observation": None})

        return {"final_answer": final_answer, "trace": self.trace}

    def _exec_tool(self, name: str, args: dict, shared_state: dict) -> str:
        try:
            return str(self.tools[name][0](args, shared_state=shared_state))
        except Exception as e:
            return f"工具执行出错: {type(e).__name__}: {str(e)[:120]}"
