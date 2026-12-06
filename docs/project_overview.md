# PhenoAssistant Project Overview

## Purpose

PhenoAssistant is a multi-agent assistant for plant phenotyping and related data analysis. It combines a manager agent, specialist agents, and Python tools for image processing, data analysis, visualisation, and reproducible pipelines.

This document records the current repository structure and runtime flow. Notebook outputs are preserved research/demo artifacts; they do not necessarily describe the current machine, environment, or source revision.

## Ways to use the project

These entry points serve different purposes:

| Entry point | What it does |
| --- | --- |
| `python chat.py` | Starts a one-task terminal chat and passes the user's request to `user_proxy` and `manager` in `agents.py`. |
| `python -m uvicorn api:app --host 127.0.0.1 --port 8000` | Starts the local FastAPI HTTP interface for a browser frontend. |
| `demos/demo.ipynb` | Demonstrates an assistant workflow with project data and results. |
| Notebooks under `demos/cases/`, `demos/evaluations/`, and `demos/pipelines/` | Preserve case-study conversations, evaluation runs, and pipeline-reproduction experiments. They are research artifacts, not steps in the terminal chat startup. |
| `python call_tool.py <tool_name> '<json arguments>'` | Calls a single registered MCP tool directly, without manager-based tool selection. |
| `python smoke_test.py` | Starts the stdio MCP server and lists the tools and input schemas it exposes. |

Notebook runs can require project data, model checkpoints, a GPU, provider credentials, or substantial time. Saved output cells may include paths and warnings from the original execution environment. The notebook source and its saved outputs should therefore be assessed separately.

## Request and tool flow

1. `chat.py` reads one task from the terminal.
2. `agents.py` configures provider settings and defines the manager, user proxy, and specialist agents.
3. The manager chooses from the available function wrappers and asks a tool to perform part of the task.
4. `bridge_factory.py` starts `server.py` as a local subprocess over MCP stdio for that call.
5. `server.py` imports `TOOL_REGISTRY` from `tool_registry.py` and registers each entry with `FastMCP` at startup.
6. The registered function in `functions/` runs; its result returns over MCP to the agent.
7. The manager presents the response in the terminal session.

The server is started on demand by the bridge; `mcp.run()` currently uses the SDK's default stdio transport. It is not currently a persistent HTTP service.

### Browser request flow

1. A React or other browser frontend sends JSON to `POST /api/chat` on the FastAPI service.
2. `api.py` creates an isolated manager conversation for that request and returns the final text as JSON.
3. The manager selects from `TOOL_REGISTRY`; the existing wrappers in `bridge_factory.py` start `server.py` over MCP stdio and invoke the selected tool.
4. The tool result returns through the manager and FastAPI to the browser.

`GET /health` reports whether the HTTP service is running. `GET /api/tools` lists tool names and descriptions for a frontend. FastAPI's generated interactive API documentation is at `/docs` while the local service is running. Configure browser origins with `PHENO_API_ALLOWED_ORIGINS` (comma-separated); the defaults allow the common local React development URLs on port 3000.

## Repository map

- `agents.py` — agent configuration and registration of assistant-facing tool wrappers.
- `chat.py` — one-request interactive terminal entry point.
- `api.py` — FastAPI HTTP endpoints for health, tool listing, and manager chat requests.
- `bridge_factory.py` — builds synchronous wrappers around MCP stdio calls.
- `tool_registry.py` — the single list of functions and descriptions exposed through MCP (currently 25 entries).
- `server.py` — constructs a FastMCP server from that registry and redirects tool stdout away from the MCP protocol stream.
- `call_tool.py` — direct one-tool MCP client.
- `smoke_test.py` — lists available MCP tools and schemas.
- `functions/` — image, model, pipeline, search, plotting, CSV, and statistical tool implementations.
- `extracted_pipelines.py` and `pipeline_zoo.json` — saved pipeline implementation and metadata. `functions/reproducible_pipeline.py` imports the implementation, so it remains in use.
- `model_zoo.json` — metadata for available vision checkpoints.
- `demos/demo.ipynb` — general workflow demo.
- `demos/cases/` — three case-study notebooks.
- `demos/evaluations/` — evaluation notebooks.
- `demos/pipelines/` — four pipeline-reproduction notebooks.
- `data/`, `data_for_eval/` — example and evaluation inputs.
- `results/`, `results_for_eval/` — generated/demo and evaluation results.
- `README.md`, `README_MCP.md`, and this file — user setup, MCP usage, and architecture notes.

The `demos/` directory currently contains 16 notebooks: one general demo, three case studies, eight evaluation notebooks, and four pipeline notebooks.

## Cleanup and migration record

- The case, evaluation, and pipeline notebooks were moved under `demos/`; the README links now point to those locations.
- The old root-level notebook copies were removed after migration. Each notebook's saved outputs were kept, including historical output paths and experiment logs.
- The unused `client.py`, `mcp_bridge.py`, `functions/new_agents.py`, `functions/new_tools.py`, `gen_tool.py`, `gen_csv.py`, and old `utils` CLI/registry modules were removed from the active source tree.
- MCP tool discovery now goes through `tool_registry.py`; the legacy `@pheno_tool` auto-discovery mechanism is no longer active.
- The compatibility functions `compute_csv`, `coding`, and `plot_from_csv` remain in `agents.py` because `extracted_pipelines.py` imports them. Removing them would break saved pipeline code unless that dependency is refactored first.
- Cache directories, logs, bytecode, environment-specific notebook outputs, datasets, and generated results are not application source code. They were not mass-deleted as part of the source cleanup.

## Configuration and execution boundaries

`agents.py` calls `set_env_vars("./.env.yaml")` and reads provider values from the environment. The current chat setup also calls Hugging Face login using `HF_TOKEN`. OpenRouter configuration uses `API_SUPPLIER`, `MODEL_NAME`, and `OPENAI_API_KEY`; Azure configuration additionally uses `AZURE_API_URL` and `AZURE_API_VERSION`. Keep local credentials out of tracked source files and do not publish tokens in documentation or notebooks.

The checked-in `environment.yml` is a Linux x86_64/CUDA-oriented dependency lock, not a cross-platform Conda specification. A macOS checkout needs a separate environment definition, and some vision tasks may need to run on a Linux machine with a supported NVIDIA GPU.

Tool calls execute in the Python process hosting the MCP server, which the bridge launches locally. Some tools can run model inference, write to local files, make network requests, or launch nested agent/code execution. A future web service must define its file-access, execution, credential, and per-user isolation policies before exposing these tools to remote users.

## Web interface assessment

### What exists now

- The project has a terminal chat entry point and an agent manager.
- Tools can be called via a local MCP stdio subprocess.
- There is no project-owned browser frontend or persistent multi-user session store.
- `api.py` provides an initial local FastAPI bridge from browser requests to the existing manager and MCP stdio tools. This preserves MCP rather than replacing it.
- This is a local development bridge, not a production multi-user service. The registered tools include code execution and file-writing capabilities. Before exposing it beyond localhost, add proper user authentication, authorization, request limits, and per-user file/resource isolation. CORS only controls browser access; it is not authentication. `PHENO_API_TOKEN` can require a bearer token for `/api/tools` and `/api/chat`, but a token embedded in a public browser app is not a production security boundary.


### Why FastAPI?

FastAPI is the chosen HTTP layer for the initial web integration because it is already pinned in `environment.yml` and provides typed JSON endpoints and generated OpenAPI documentation. The React client calls this API over HTTP; the API continues to use the existing AutoGen manager and MCP stdio bridge. FastAPI does not replace MCP, and the API is not yet a deployed public service.

### Comparable project patterns

| Pattern | What it provides | Fit for this repository |
| Chainlit | A ready-made chat UI with chat lifecycle hooks, per-chat in-memory user sessions, and message/step streaming. The AutoGen repository includes an official Chainlit chat sample. | Likely the quickest way to prototype a chat screen. That sample uses the newer `autogen-agentchat` API, so it is a pattern to learn from, not code that can be copied into this branch's AutoGen 0.2.39 setup unchanged. Chainlit is not currently a project dependency. |


