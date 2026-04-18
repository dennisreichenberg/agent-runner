# agent-runner

CLI-based local agent loop with tool-use via Ollama. Part of the [weiterentwicklung](../README.md) monorepo.

## What it does

`agent-runner` runs a multi-step LLM agent locally using any Ollama model. The agent can call built-in tools (`shell_exec`, `read_file`, `write_file`) and iteratively solve tasks until it is done or hits the maximum iteration limit.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) running locally (default: `http://localhost:11434`)

## Installation

```bash
cd agent-runner
pip install -e ".[dev]"
```

## Usage

### Run an agent task

```bash
agent-runner run "Create a summary of all .py files in the current directory"
```

With options:

```bash
agent-runner run "List all TODO comments in src/" \
  --model llama3.2 \
  --max-iter 15 \
  --verbose
```

Point to a different Ollama instance:

```bash
agent-runner run "Write a haiku about Python" \
  --base-url http://192.168.1.10:11434 \
  --model mistral
```

### Use custom tools (YAML)

```bash
agent-runner run "Use my_tool to process data" --tools-file my_tools.yaml
```

`my_tools.yaml` example:

```yaml
tools:
  - type: function
    function:
      name: my_tool
      description: Does something custom
      parameters:
        type: object
        properties:
          input:
            type: string
        required: [input]
```

### List built-in tools

```bash
agent-runner tools
```

## Built-in tools

| Tool | Description |
|------|-------------|
| `shell_exec` | Execute a shell command and return stdout/stderr |
| `read_file` | Read and return the contents of a file |
| `write_file` | Write content to a file |

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--model`, `-m` | `llama3.2` | Ollama model name |
| `--max-iter`, `-n` | `10` | Maximum agent iterations |
| `--base-url` | `http://localhost:11434` | Ollama base URL |
| `--tools-file`, `-t` | none | Path to YAML/JSON custom tools file |
| `--verbose`, `-v` | off | Show iteration steps |

## Development

```bash
pip install -e ".[dev]"
pytest
```
