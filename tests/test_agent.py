"""Tests for agent_runner.agent."""

from unittest.mock import MagicMock, patch

import pytest

from agent_runner.agent import Agent, AgentConfig, AgentResult


def make_chat_response(content: str, tool_calls: list | None = None) -> dict:
    msg: dict = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"message": msg}


class TestAgentConfig:
    def test_defaults(self):
        cfg = AgentConfig()
        assert cfg.model == "llama3.2"
        assert cfg.max_iterations == 10
        assert cfg.base_url == "http://localhost:11434"

    def test_custom_values(self):
        cfg = AgentConfig(model="mistral", max_iterations=5)
        assert cfg.model == "mistral"
        assert cfg.max_iterations == 5


class TestAgent:
    def _make_agent(self, **kwargs) -> Agent:
        return Agent(AgentConfig(**kwargs))

    def test_tool_schemas_includes_builtins(self):
        agent = self._make_agent()
        names = [s["function"]["name"] for s in agent.tool_schemas]
        assert "shell_exec" in names
        assert "read_file" in names
        assert "write_file" in names

    def test_extra_tools_merged(self):
        extra = {
            "my_tool": {
                "fn": lambda: "ok",
                "schema": {
                    "type": "function",
                    "function": {"name": "my_tool", "description": "", "parameters": {}},
                },
            }
        }
        agent = self._make_agent(extra_tools=extra)
        names = [s["function"]["name"] for s in agent.tool_schemas]
        assert "my_tool" in names

    @patch("agent_runner.agent.OllamaClient")
    def test_run_no_tool_calls(self, MockClient):
        mock_client = MagicMock()
        mock_client.chat.return_value = make_chat_response("The answer is 42.")
        MockClient.return_value = mock_client

        agent = Agent(AgentConfig())
        result = agent.run("What is 6*7?")

        assert isinstance(result, AgentResult)
        assert result.answer == "The answer is 42."
        assert result.iterations == 1
        assert result.stopped_reason == "done"
        assert result.tool_calls_made == []

    @patch("agent_runner.agent.OllamaClient")
    def test_run_with_tool_call_then_done(self, MockClient):
        mock_client = MagicMock()
        mock_client.chat.side_effect = [
            make_chat_response(
                "",
                tool_calls=[
                    {"function": {"name": "shell_exec", "arguments": {"command": "echo hi"}}}
                ],
            ),
            make_chat_response("Output was: hi"),
        ]
        MockClient.return_value = mock_client

        agent = Agent(AgentConfig())
        result = agent.run("Run echo hi")

        assert result.stopped_reason == "done"
        assert len(result.tool_calls_made) == 1
        assert result.tool_calls_made[0]["name"] == "shell_exec"

    @patch("agent_runner.agent.OllamaClient")
    def test_run_max_iterations_reached(self, MockClient):
        mock_client = MagicMock()
        tool_response = make_chat_response(
            "",
            tool_calls=[
                {"function": {"name": "shell_exec", "arguments": {"command": "echo loop"}}}
            ],
        )
        final_response = make_chat_response("giving up")
        mock_client.chat.side_effect = [tool_response] * 3 + [final_response]
        MockClient.return_value = mock_client

        agent = Agent(AgentConfig(max_iterations=3))
        result = agent.run("loop forever")

        assert result.stopped_reason == "max_iterations"
        assert result.iterations == 3
        assert result.answer == "giving up"

    @patch("agent_runner.agent.OllamaClient")
    def test_on_step_callback_called(self, MockClient):
        mock_client = MagicMock()
        mock_client.chat.side_effect = [
            make_chat_response(
                "",
                tool_calls=[
                    {"function": {"name": "read_file", "arguments": {"path": "/tmp/x"}}}
                ],
            ),
            make_chat_response("done"),
        ]
        MockClient.return_value = mock_client

        steps = []
        agent = Agent(AgentConfig())
        agent.run("test", on_step=lambda **kw: steps.append(kw))

        assert len(steps) == 2
        assert steps[0]["iteration"] == 1
        assert steps[0]["tool_calls"]

    @patch("agent_runner.agent.OllamaClient")
    def test_tool_call_with_json_string_args(self, MockClient):
        """Arguments passed as JSON string (some Ollama versions do this)."""
        import json

        mock_client = MagicMock()
        mock_client.chat.side_effect = [
            make_chat_response(
                "",
                tool_calls=[
                    {
                        "function": {
                            "name": "shell_exec",
                            "arguments": json.dumps({"command": "echo json"}),
                        }
                    }
                ],
            ),
            make_chat_response("ok"),
        ]
        MockClient.return_value = mock_client

        agent = Agent(AgentConfig())
        result = agent.run("test json args")
        assert result.stopped_reason == "done"
        assert result.tool_calls_made[0]["args"]["command"] == "echo json"

    @patch("agent_runner.agent.OllamaClient")
    def test_unknown_tool_in_response(self, MockClient):
        mock_client = MagicMock()
        mock_client.chat.side_effect = [
            make_chat_response(
                "",
                tool_calls=[
                    {"function": {"name": "nonexistent_tool", "arguments": {}}}
                ],
            ),
            make_chat_response("done despite error"),
        ]
        MockClient.return_value = mock_client

        agent = Agent(AgentConfig())
        result = agent.run("call bad tool")
        assert result.tool_calls_made[0]["result"].startswith("[error]")

    @patch("agent_runner.agent.OllamaClient")
    def test_empty_message_content_on_done(self, MockClient):
        mock_client = MagicMock()
        mock_client.chat.return_value = {"message": {}}
        MockClient.return_value = mock_client

        agent = Agent(AgentConfig())
        result = agent.run("empty")
        assert result.answer == ""
        assert result.stopped_reason == "done"
