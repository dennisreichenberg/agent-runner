"""CLI entry point for agent-runner."""

from __future__ import annotations

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .agent import Agent, AgentConfig
from .tools import BUILTIN_TOOLS, load_custom_tools

console = Console()


@click.group()
@click.version_option(package_name="agent-runner")
def main() -> None:
    """CLI-based local agent loop with tool-use via Ollama."""


@main.command()
@click.argument("prompt")
@click.option("--model", "-m", default="llama3.2", show_default=True, help="Ollama model name")
@click.option("--max-iter", "-n", default=10, show_default=True, help="Max agent iterations")
@click.option("--base-url", default="http://localhost:11434", show_default=True, help="Ollama base URL")
@click.option("--tools-file", "-t", default=None, help="Path to YAML/JSON file with custom tool definitions")
@click.option("--verbose", "-v", is_flag=True, help="Show each iteration step")
def run(
    prompt: str,
    model: str,
    max_iter: int,
    base_url: str,
    tools_file: str | None,
    verbose: bool,
) -> None:
    """Run an agent loop with PROMPT."""
    extra_tools: dict = {}
    if tools_file:
        try:
            extra_tools = load_custom_tools(tools_file)
            console.print(f"[dim]Loaded {len(extra_tools)} custom tool(s) from {tools_file}[/dim]")
        except Exception as e:
            console.print(f"[red]Failed to load tools file: {e}[/red]")
            raise SystemExit(1)

    config = AgentConfig(
        model=model,
        max_iterations=max_iter,
        base_url=base_url,
        extra_tools=extra_tools,
    )
    agent = Agent(config)

    def on_step(iteration: int, message: dict, tool_calls: list) -> None:
        if not verbose:
            return
        if tool_calls:
            for tc in tool_calls:
                fn = tc.get("function", {})
                console.print(f"[cyan]iter {iteration}[/cyan] calling [bold]{fn.get('name')}[/bold]({fn.get('arguments', {})})")
        else:
            content = (message.get("content") or "")[:80]
            console.print(f"[cyan]iter {iteration}[/cyan] final answer preview: {content!r}")

    console.print(Panel(f"[bold]{prompt}[/bold]", title="Prompt", border_style="blue"))

    try:
        result = agent.run(prompt, on_step=on_step if verbose else None)
    except Exception as e:
        console.print(f"[red]Agent error: {e}[/red]")
        raise SystemExit(1)

    console.print(Panel(result.answer or "(no answer)", title="Answer", border_style="green"))

    if verbose:
        console.print(
            f"[dim]Stopped: {result.stopped_reason} | "
            f"iterations: {result.iterations} | "
            f"tool calls: {len(result.tool_calls_made)}[/dim]"
        )


@main.command()
def tools() -> None:
    """List all built-in available tools."""
    table = Table(title="Built-in Tools", show_header=True, header_style="bold magenta")
    table.add_column("Name", style="cyan")
    table.add_column("Description")

    for name, entry in BUILTIN_TOOLS.items():
        desc = entry["schema"]["function"].get("description", "")
        table.add_row(name, desc)

    console.print(table)
