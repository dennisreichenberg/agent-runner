"""Tests for agent_runner.tools."""

import json
import textwrap
from pathlib import Path

import pytest

from agent_runner.tools import (
    BUILTIN_TOOLS,
    dispatch,
    load_custom_tools,
    read_file,
    shell_exec,
    write_file,
)


class TestShellExec:
    def test_simple_command(self):
        result = shell_exec("echo hello")
        assert "hello" in result

    def test_exit_code_included_on_failure(self):
        result = shell_exec("exit 1", timeout=5)
        assert "exit code" in result

    def test_stderr_included(self):
        # Use Python to write to stderr cross-platform
        result = shell_exec('py -3.10 -c "import sys; sys.stderr.write(\'err\'); sys.exit(1)"', timeout=10)
        assert "err" in result or "exit code" in result

    def test_no_output_placeholder(self):
        result = shell_exec("true")
        assert result == "(no output)"

    def test_timeout(self):
        result = shell_exec("sleep 60", timeout=1)
        assert "timed out" in result

    def test_invalid_command_returns_error(self):
        result = shell_exec("__nonexistent_cmd_xyz__")
        assert result  # something returned, no exception raised


class TestReadFile:
    def test_reads_existing_file(self, tmp_path):
        f = tmp_path / "hello.txt"
        f.write_text("world", encoding="utf-8")
        assert read_file(str(f)) == "world"

    def test_missing_file_error(self):
        result = read_file("/nonexistent/path/file.txt")
        assert "[error]" in result
        assert "not found" in result

    def test_permission_error_returns_error(self, tmp_path, monkeypatch):
        def bad_read(*a, **kw):
            raise PermissionError("denied")

        monkeypatch.setattr(Path, "read_text", bad_read)
        result = read_file(str(tmp_path / "x.txt"))
        assert "[error]" in result


class TestWriteFile:
    def test_writes_file(self, tmp_path):
        dest = tmp_path / "out.txt"
        result = write_file(str(dest), "content")
        assert "wrote" in result
        assert dest.read_text() == "content"

    def test_creates_parent_dirs(self, tmp_path):
        dest = tmp_path / "a" / "b" / "c.txt"
        write_file(str(dest), "hi")
        assert dest.exists()

    def test_error_on_invalid_path(self, monkeypatch):
        def bad_write(*a, **kw):
            raise OSError("disk full")

        monkeypatch.setattr(Path, "write_text", bad_write)
        result = write_file("/some/path.txt", "data")
        assert "[error]" in result


class TestDispatch:
    def test_dispatches_read_file(self, tmp_path):
        f = tmp_path / "x.txt"
        f.write_text("abc")
        result = dispatch("read_file", {"path": str(f)}, BUILTIN_TOOLS)
        assert result == "abc"

    def test_unknown_tool(self):
        result = dispatch("unknown_tool", {}, BUILTIN_TOOLS)
        assert "[error]" in result and "unknown tool" in result

    def test_no_callable_fn(self):
        registry = {"mock": {"fn": None, "schema": {}}}
        result = dispatch("mock", {}, registry)
        assert "[error]" in result

    def test_bad_args_returns_error(self):
        result = dispatch("shell_exec", {"wrong_arg": "x"}, BUILTIN_TOOLS)
        assert "[error]" in result

    def test_dispatches_write_file(self, tmp_path):
        dest = tmp_path / "out.txt"
        result = dispatch("write_file", {"path": str(dest), "content": "hi"}, BUILTIN_TOOLS)
        assert "wrote" in result


class TestLoadCustomTools:
    def test_load_yaml(self, tmp_path):
        yaml_content = textwrap.dedent("""\
            tools:
              - type: function
                function:
                  name: my_tool
                  description: does something
                  parameters:
                    type: object
                    properties:
                      x:
                        type: string
                    required: [x]
        """)
        f = tmp_path / "tools.yaml"
        f.write_text(yaml_content)
        tools = load_custom_tools(str(f))
        assert "my_tool" in tools
        assert tools["my_tool"]["fn"] is None

    def test_load_json(self, tmp_path):
        data = [
            {
                "type": "function",
                "function": {
                    "name": "json_tool",
                    "description": "a json tool",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        f = tmp_path / "tools.json"
        f.write_text(json.dumps(data))
        tools = load_custom_tools(str(f))
        assert "json_tool" in tools

    def test_skips_unnamed_entries(self, tmp_path):
        yaml_content = "tools:\n  - type: function\n    function:\n      description: no name\n"
        f = tmp_path / "tools.yaml"
        f.write_text(yaml_content)
        tools = load_custom_tools(str(f))
        assert len(tools) == 0

    def test_builtin_tools_schema_structure(self):
        for name, entry in BUILTIN_TOOLS.items():
            schema = entry["schema"]
            assert schema["type"] == "function"
            assert "function" in schema
            assert schema["function"]["name"] == name
