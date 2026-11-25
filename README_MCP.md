# PhenoAssistant MCP Guide

This branch exposes the project's 25 registered tools through one local MCP server. The server uses the MCP Python SDK's `stdio` transport and is started as a subprocess by the assistant when a tool is called.

## Main files

- `tool_registry.py` is the source of truth for the public MCP tools.
- `server.py` imports the registry and registers each listed function with `FastMCP` at startup.
- `bridge_factory.py` creates a wrapper for each registered function. The wrapper starts `server.py` over stdio for a tool call.
- `agents.py` defines the manager and assistant agents and connects their tool functions to the MCP wrappers.
- `chat.py` is the minimal terminal chat entry point.
- `smoke_test.py` starts the server and lists its tools and schemas.
- `call_tool.py` calls one named tool directly through MCP, without asking the manager to select it.

## Setup

1. Follow the installation steps in the main [README](README.md).
2. Activate the project environment in each new terminal. On the supported Linux/CUDA setup, the environment name is `phenoassistant`; a platform-specific environment may have a different name:
   ```bash
   conda activate phenoassistant
   ```
3. Copy `.env.yaml.example` to `.env.yaml` and configure the values for your provider. Keep credentials in the ignored local file, not in source control. The current chat setup reads `API_SUPPLIER`, `MODEL_NAME`, `OPENAI_API_KEY`, and `HF_TOKEN`; Azure configurations also need `AZURE_API_URL` and `AZURE_API_VERSION`. For OpenRouter, set `API_SUPPLIER` to `openrouter` and use the provider's model name.

## Check the MCP tools

List the tools and their input schemas:

```bash
python smoke_test.py
```

The current registry contains 25 tools. The command reports the number it actually mounted, so use its output to confirm the current checkout.

To call one tool directly, use `call_tool.py` with its public name and a JSON object of arguments. For example:

```bash
python call_tool.py perform_anova '{"data_path": "data_for_eval/aracrop_phenotypes.csv", "descriptor": "average_leaf_area", "within_subject_factor": "days_after_sowing", "between_subject_factor": "ecotype", "subject_id": "plant_id"}'
```

This bypasses the manager's tool selection, but the selected tool can still require data files, model weights, or provider credentials.

## Run a chat or notebook

- Terminal chat: run `python chat.py` from the repository root. It accepts one task per process. The manager may request interactive input while handling the task.
- Notebook demos: open a notebook under `demos/` in VS Code or Jupyter, select the project's Python environment, and run cells as appropriate. Some notebooks contain saved manuscript outputs; rerunning them may require large data files, GPU resources, model weights, API credentials, or substantial time.

The pipeline notebooks are in [`demos/pipelines/`](demos/pipelines/), case studies in [`demos/cases/`](demos/cases/), and evaluations in [`demos/evaluations/`](demos/evaluations/).

## Add a tool

1. Implement the function in a module under `functions/`.
2. Import the function in `tool_registry.py` and add a `(function, public_name, description)` entry to `TOOL_REGISTRY`.
3. Ensure the public name is unique and the description clearly tells the model when the tool should be used.
4. Run `python smoke_test.py` and confirm the new tool appears with the expected schema.

The removed `@pheno_tool` auto-discovery path is not used. The server exposes only functions explicitly listed in `TOOL_REGISTRY`.

## MCP and a web interface

The current server is a local stdio subprocess. It is not a persistent network service, and it does not provide a browser UI, chat history, or multi-user session management. The existing `chat.py`/manager flow is the appropriate starting point for a natural-language chat interface; a separate web backend would need to call that flow and manage user sessions.

For a button-based client that calls individual tools remotely, the MCP server can instead be hosted over Streamable HTTP. The MCP Python SDK supports ASGI integration, including FastAPI, but this transport change has not been implemented or validated in this project. See the [project overview](docs/project_overview.md) for the architecture assessment and trade-offs.
