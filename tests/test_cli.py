"""Tests for agent_runner.cli."""

import json
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from agent_runner.agent import AgentResult
from agent_runner.cli import main


@pytest.fixture
def runner():
    return CliRunner()


def make_result(answer="Answer.", iterations=1, tool_calls=None, stopped="done"):
    return AgentResult(
        answer=answer,
        iterations=iterations,
        tool_calls_made=tool_calls or [],
        stopped_reason=stopped,
    )


class TestRunCommand:
    @patch("agent_runner.cli.Agent")
    def test_basic_run(self, MockAgent, runner):
        mock_agent = MagicMock()
        mock_agent.run.return_value = make_result("Hello!")
        MockAgent.return_value = mock_agent

        result = runner.invoke(main, ["run", "Say hi"])
        assert result.exit_code == 0
        assert "Hello!" in result.output

    @patch("agent_runner.cli.Agent")
    def test_verbose_flag_shows_stats(self, MockAgent, runner):
        mock_agent = MagicMock()
        mock_agent.run.return_value = make_result(iterations=3, tool_calls=[{"x": 1}])
        MockAgent.return_value = mock_agent

        result = runner.invoke(main, ["run", "--verbose", "Do something"])
        assert result.exit_code == 0
        assert "iterations" in result.output or "iter" in result.output

    @patch("agent_runner.cli.Agent")
    def test_model_option_passed(self, MockAgent, runner):
        mock_agent = MagicMock()
        mock_agent.run.return_value = make_result()
        MockAgent.return_value = mock_agent

        runner.invoke(main, ["run", "--model", "mistral", "prompt"])
        cfg = MockAgent.call_args[0][0]
        assert cfg.model == "mistral"

    @patch("agent_runner.cli.Agent")
    def test_max_iter_option(self, MockAgent, runner):
        mock_agent = MagicMock()
        mock_agent.run.return_value = make_result()
        MockAgent.return_value = mock_agent

        runner.invoke(main, ["run", "--max-iter", "5", "prompt"])
        cfg = MockAgent.call_args[0][0]
        assert cfg.max_iterations == 5

    @patch("agent_runner.cli.Agent")
    def test_base_url_option(self, MockAgent, runner):
        mock_agent = MagicMock()
        mock_agent.run.return_value = make_result()
        MockAgent.return_value = mock_agent

        runner.invoke(main, ["run", "--base-url", "http://myhost:11434", "prompt"])
        cfg = MockAgent.call_args[0][0]
        assert cfg.base_url == "http://myhost:11434"

    @patch("agent_runner.cli.Agent")
    def test_tools_file_yaml(self, MockAgent, runner, tmp_path):
        mock_agent = MagicMock()
        mock_agent.run.return_value = make_result()
        MockAgent.return_value = mock_agent

        tools_file = tmp_path / "tools.yaml"
        tools_file.write_text(
            "tools:\n  - type: function\n    function:\n      name: custom\n      description: x\n      parameters:\n        type: object\n        properties: {}\n"
        )
        result = runner.invoke(main, ["run", "--tools-file", str(tools_file), "prompt"])
        assert result.exit_code == 0

    def test_tools_file_missing_exits_1(self, runner):
        result = runner.invoke(main, ["run", "--tools-file", "/no/such/file.yaml", "prompt"])
        assert result.exit_code == 1

    @patch("agent_runner.cli.Agent")
    def test_agent_exception_exits_1(self, MockAgent, runner):
        mock_agent = MagicMock()
        mock_agent.run.side_effect = RuntimeError("boom")
        MockAgent.return_value = mock_agent

        result = runner.invoke(main, ["run", "prompt"])
        assert result.exit_code == 1
        assert "boom" in result.output

    @patch("agent_runner.cli.Agent")
    def test_on_step_verbose_tool_call(self, MockAgent, runner):
        mock_agent = MagicMock()

        def capture_run(prompt, on_step=None):
            if on_step:
                on_step(
                    iteration=1,
                    message={},
                    tool_calls=[{"function": {"name": "shell_exec", "arguments": {"command": "ls"}}}],
                )
            return make_result()

        mock_agent.run.side_effect = capture_run
        MockAgent.return_value = mock_agent

        result = runner.invoke(main, ["run", "--verbose", "do it"])
        assert "shell_exec" in result.output

    @patch("agent_runner.cli.Agent")
    def test_on_step_verbose_no_tool_call(self, MockAgent, runner):
        mock_agent = MagicMock()

        def capture_run(prompt, on_step=None):
            if on_step:
                on_step(
                    iteration=1,
                    message={"content": "thinking..."},
                    tool_calls=[],
                )
            return make_result()

        mock_agent.run.side_effect = capture_run
        MockAgent.return_value = mock_agent

        result = runner.invoke(main, ["run", "--verbose", "think"])
        assert result.exit_code == 0


class TestToolsCommand:
    def test_lists_builtin_tools(self, runner):
        result = runner.invoke(main, ["tools"])
        assert result.exit_code == 0
        assert "shell_exec" in result.output
        assert "read_file" in result.output
        assert "write_file" in result.output


class TestOllamaClient:
    def test_chat_sends_request(self):
        from unittest.mock import MagicMock, patch

        from agent_runner.ollama import OllamaClient

        client = OllamaClient()
        mock_response = MagicMock()
        mock_response.json.return_value = {"message": {"content": "hi"}}

        with patch("httpx.post", return_value=mock_response) as mock_post:
            result = client.chat("llama3.2", [{"role": "user", "content": "hello"}])
            assert result["message"]["content"] == "hi"
            mock_post.assert_called_once()

    def test_chat_with_tools(self):
        from unittest.mock import MagicMock, patch

        from agent_runner.ollama import OllamaClient

        client = OllamaClient()
        mock_response = MagicMock()
        mock_response.json.return_value = {"message": {}}

        with patch("httpx.post", return_value=mock_response) as mock_post:
            client.chat("llama3.2", [], tools=[{"type": "function"}])
            payload = mock_post.call_args.kwargs["json"]
            assert "tools" in payload

    def test_list_models(self):
        from unittest.mock import MagicMock, patch

        from agent_runner.ollama import OllamaClient

        client = OllamaClient()
        mock_response = MagicMock()
        mock_response.json.return_value = {"models": [{"name": "llama3.2"}, {"name": "mistral"}]}

        with patch("httpx.get", return_value=mock_response):
            models = client.list_models()
            assert "llama3.2" in models

    def test_base_url_trailing_slash_stripped(self):
        from agent_runner.ollama import OllamaClient

        client = OllamaClient(base_url="http://localhost:11434/")
        assert not client.base_url.endswith("/")
