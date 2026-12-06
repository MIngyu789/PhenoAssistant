# PhenoAssistant MCP Guide

This branch exposes the project's 25 registered tools through one local MCP server. The server uses the MCP Python SDK's `stdio` transport and is started as a subprocess by the assistant when a tool is called.

## Main files

- `tool_registry.py` is the source of truth for the public MCP tools.
- `server.py` imports the registry and registers each listed function with `FastMCP` at startup.
- `bridge_factory.py` creates a wrapper for each registered function. The wrapper starts `server.py` over stdio for a tool call.
- `agents.py` defines the manager and assistant agents and connects their tool functions to the MCP wrappers.
- `chat.py` is the minimal terminal chat entry point.
- `api.py` provides a local FastAPI HTTP bridge for a browser client.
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

## Run the local HTTP API

Start the API from the repository root with the configured project environment:

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

The browser-facing endpoints are:

- `GET http://127.0.0.1:8000/health` — check that the API process is responding.
- `GET http://127.0.0.1:8000/api/tools` — list tool names and descriptions.
- `POST http://127.0.0.1:8000/api/chat` — send a JSON body such as `{"message":"List the available pipelines; do not run one."}` to the existing manager.
- `http://127.0.0.1:8000/docs` — inspect and try the generated API documentation.

Example request from a terminal:

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"请用中文简要介绍 PhenoAssistant 能做什么，不要调用工具。"}'
```

The response is JSON in the form `{"reply":"..."}`. The endpoint is request/response (not token-streaming), so a frontend should show a loading state while the manager and any selected tools work.

For a local React development server, the default allowed browser origins are `http://localhost:3000` and `http://127.0.0.1:3000`. Set `PHENO_API_ALLOWED_ORIGINS` to a comma-separated list to use other origins. If `PHENO_API_TOKEN` is set, `/api/tools` and `/api/chat` require `Authorization: Bearer <token>`.

The API keeps the existing MCP stdio server and calls it through the registered manager tools. It is a local development bridge. Do not bind it to a public interface or expose it on the internet as-is: some tools can execute code and write files. CORS is not authentication; a public deployment needs user authentication, authorization, and per-user isolation.

## Add a tool

1. Implement the function in a module under `functions/`.
2. Import the function in `tool_registry.py` and add a `(function, public_name, description)` entry to `TOOL_REGISTRY`.
3. Ensure the public name is unique and the description clearly tells the model when the tool should be used.
4. Run `python smoke_test.py` and confirm the new tool appears with the expected schema.

The removed `@pheno_tool` auto-discovery path is not used. The server exposes only functions explicitly listed in `TOOL_REGISTRY`.

## MCP and a web interface

The FastAPI bridge provides an HTTP entry point for a browser frontend while preserving the current MCP server and stdio transport. Each chat request creates a fresh manager conversation; it does not yet store chat history or provide user accounts. See the [project overview](docs/project_overview.md) for the architecture and deployment limitations.
