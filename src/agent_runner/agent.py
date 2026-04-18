"""Agent loop: iteratively calls Ollama and executes tool calls."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .ollama import OllamaClient
from .tools import BUILTIN_TOOLS, dispatch


@dataclass
class AgentConfig:
    model: str = "llama3.2"
    max_iterations: int = 10
    base_url: str = "http://localhost:11434"
    system_prompt: str = (
        "You are a helpful assistant with access to tools. "
        "Use tools when necessary to answer the user's request. "
        "When you have completed the task, provide a final answer without calling any tools."
    )
    extra_tools: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    answer: str
    iterations: int
    tool_calls_made: list[dict[str, Any]]
    stopped_reason: str  # "done", "max_iterations"


class Agent:
    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()
        self.client = OllamaClient(base_url=self.config.base_url)
        self.tool_registry: dict[str, Any] = {**BUILTIN_TOOLS, **self.config.extra_tools}

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        return [entry["schema"] for entry in self.tool_registry.values()]

    def run(self, prompt: str, on_step: Any = None) -> AgentResult:
        """Run the agent loop until completion or max_iterations."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": prompt},
        ]
        all_tool_calls: list[dict[str, Any]] = []

        for iteration in range(self.config.max_iterations):
            response = self.client.chat(
                model=self.config.model,
                messages=messages,
                tools=self.tool_schemas,
            )
            message = response.get("message", {})
            tool_calls = message.get("tool_calls") or []

            if on_step:
                on_step(iteration=iteration + 1, message=message, tool_calls=tool_calls)

            if not tool_calls:
                return AgentResult(
                    answer=message.get("content", ""),
                    iterations=iteration + 1,
                    tool_calls_made=all_tool_calls,
                    stopped_reason="done",
                )

            messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls})

            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                raw_args = fn.get("arguments", {})
                args = raw_args if isinstance(raw_args, dict) else json.loads(raw_args)

                result = dispatch(name, args, self.tool_registry)
                all_tool_calls.append({"name": name, "args": args, "result": result})

                messages.append({
                    "role": "tool",
                    "content": result,
                })

        final_response = self.client.chat(
            model=self.config.model,
            messages=messages,
            tools=None,
        )
        final_message = final_response.get("message", {})
        return AgentResult(
            answer=final_message.get("content", ""),
            iterations=self.config.max_iterations,
            tool_calls_made=all_tool_calls,
            stopped_reason="max_iterations",
        )
