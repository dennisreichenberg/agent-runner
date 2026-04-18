"""Built-in agent tools and tool registry."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def shell_exec(command: str, timeout: int = 30) -> str:
    """Execute a shell command and return its output."""
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = result.stdout
        if result.returncode != 0:
            output += f"\n[stderr]: {result.stderr}" if result.stderr else ""
            output += f"\n[exit code]: {result.returncode}"
        return output.strip() or "(no output)"
    except subprocess.TimeoutExpired:
        return f"[error]: command timed out after {timeout}s"
    except Exception as e:
        return f"[error]: {e}"


def read_file(path: str) -> str:
    """Read and return the contents of a file."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return f"[error]: file not found: {path}"
    except Exception as e:
        return f"[error]: {e}"


def write_file(path: str, content: str) -> str:
    """Write content to a file, creating parent directories as needed."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"[error]: {e}"


BUILTIN_TOOLS: dict[str, Any] = {
    "shell_exec": {
        "fn": shell_exec,
        "schema": {
            "type": "function",
            "function": {
                "name": "shell_exec",
                "description": "Execute a shell command and return stdout/stderr.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to run"},
                        "timeout": {
                            "type": "integer",
                            "description": "Timeout in seconds (default 30)",
                            "default": 30,
                        },
                    },
                    "required": ["command"],
                },
            },
        },
    },
    "read_file": {
        "fn": read_file,
        "schema": {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read and return the contents of a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file"}
                    },
                    "required": ["path"],
                },
            },
        },
    },
    "write_file": {
        "fn": write_file,
        "schema": {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write content to a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file"},
                        "content": {"type": "string", "description": "Content to write"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
    },
}


def load_custom_tools(path: str) -> dict[str, Any]:
    """Load custom tool definitions from a YAML or JSON file.

    Custom tools define schemas only (no Python fn). The agent will use
    shell_exec under the hood for any unrecognised function call, or the
    caller may provide custom dispatch logic.
    """
    import yaml  # optional dep, present via pyyaml

    raw = Path(path).read_text(encoding="utf-8")
    if path.endswith(".json"):
        data = json.loads(raw)
    else:
        data = yaml.safe_load(raw)

    tools: dict[str, Any] = {}
    for item in data if isinstance(data, list) else data.get("tools", []):
        name = item.get("function", {}).get("name") or item.get("name")
        if not name:
            continue
        schema = item if "function" in item else {"type": "function", "function": item}
        tools[name] = {"fn": None, "schema": schema}
    return tools


def dispatch(name: str, args: dict[str, Any], registry: dict[str, Any]) -> str:
    """Call a registered tool by name and return its string result."""
    entry = registry.get(name)
    if entry is None:
        return f"[error]: unknown tool '{name}'"
    fn = entry.get("fn")
    if fn is None:
        return f"[error]: tool '{name}' has no callable implementation"
    try:
        result = fn(**args)
        return str(result)
    except TypeError as e:
        return f"[error]: bad arguments for '{name}': {e}"
