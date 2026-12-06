# PhenoAssistant

This repository contains the code for [**A conversational multi-agent AI system for automated plant phenotyping**](https://www.nature.com/articles/s41467-026-71090-y) (*Nature Communications*, 2026), including the MCP-enabled `mcp` branch and reorganised demo notebooks.

PhenoAssistant is a multi-agent AI system designed to streamline complex plant phenotyping workflows through natural language interaction. It integrates a central manager agent with a specialised toolkit that combines modules (e.g., an extendable vision model zoo) and other LLM agents with specific roles (e.g., coding and data visualisation). Together, these components enable phenotype extraction and the subsequent data analysis tasks including statistical testing, plot creating and pipeline reproducing, allowing users to conduct image-based plant phenotyping with less technical effort.

<!-- <p align="center">
  <img src="assets/figures/design.png" alt="Design" height=300>
  <img src="assets/figures/case1.png" alt="Case1" height=300>
  <br>
  <em>Left: Design of PhenoAssistant. Right: Example Tasks (Case Study 1).</em>
</p> -->

![PhenoAssistant](assets/figures/design_case1_case2_whiteback.png)

---

## Chat logs

- **Case studies' chat logs**  
  Chat logs for the case studies presented in our manuscript are available in:
  - [case1.ipynb](demos/cases/case1.ipynb)
  - [case2.ipynb](demos/cases/case2.ipynb)
  - [case3.ipynb](demos/cases/case3.ipynb)

- **Evaluation's chat logs**  
  Chat logs and results for the evaluations presented in our manuscript are available in:
  <!-- Evaluation notebooks are stored in demos/evaluations/. -->
  - [eval_tool_selection_new.ipynb](demos/evaluations/eval_tool_selection_new.ipynb): using an LLM-based evaluator to evaluate tool selection on 20 tasks
  - [eval_tool_selection_critic.ipynb](demos/evaluations/eval_tool_selection_critic.ipynb): using an LLM-based evaluator to evaluate tool selection with a Critic agent on 20 tasks
  - [eval_tool_selection.ipynb](demos/evaluations/eval_tool_selection.ipynb)
  - [eval_vision_model_selection_new.ipynb](demos/evaluations/eval_vision_model_selection_new.ipynb): evaluation on vision model selection tasks (Vision Model Selection I)
  - [eval_vision_model_selection.ipynb](demos/evaluations/eval_vision_model_selection.ipynb)
  - [eval_granular_vision_model_selection.ipynb](demos/evaluations/eval_granular_vision_model_selection.ipynb): evaluation on selecting specific vision models for different plant phenotyping tasks (Vision Model Selection II)
  - [eval_data_analysis.ipynb](demos/evaluations/eval_data_analysis.ipynb)
  - [eval_data_analysis_new.ipynb](demos/evaluations/eval_data_analysis_new.ipynb): evaluation on 10 more data analysis tasks

- Pipeline reproduction experiments:
  <!-- Pipeline notebooks are stored in demos/pipelines/. -->
  - [case1_pipe.ipynb](demos/pipelines/case1_pipe.ipynb)
  - [case1_task2_pipe.ipynb](demos/pipelines/case1_task2_pipe.ipynb)
  - [case1_task4_pipe.ipynb](demos/pipelines/case1_task4_pipe.ipynb)
  - [case2_pipe.ipynb](demos/pipelines/case2_pipe.ipynb)
---

## Key components of PhenoAssistant

- Implementation of agents is available in [agents.py](agents.py).
- Implementations of tools are available in [functions/](functions/).

For a map of the code, the available entry points, the cleanup decisions, and the web-interface assessment, see the [project overview](docs/project_overview.md). For MCP setup and tool registration, see the [MCP guide](README_MCP.md).

### Repository layout

- `agents.py`, `chat.py`, `bridge_factory.py`, and `api.py` define the assistant, terminal chat flow, and local FastAPI interface.
- `functions/` contains tool implementations; `tool_registry.py` exposes the selected functions as MCP tools.
- `server.py`, `smoke_test.py`, and `call_tool.py` run and inspect the MCP server.
- `demos/cases/`, `demos/evaluations/`, and `demos/pipelines/` contain the case, evaluation, and pipeline notebooks; `demos/demo.ipynb` is the general demo.
- `data/`, `data_for_eval/`, `results/`, and `results_for_eval/` hold inputs and generated or evaluation outputs.

---

## Environment setup and demo

To play with a demo, you need a supported model-provider API key. Vision-model inference and training also need compatible GPU resources.

The included `environment.yml` is pinned to Linux x86_64 and CUDA dependencies. It is intended for a Linux machine with a supported NVIDIA GPU and is not a ready-to-use environment for macOS or CPU-only systems. On macOS, create a separate platform-specific environment; some vision-model features may still require a remote Linux/CUDA machine.

1. Clone this MCP branch:
   `git clone --branch mcp https://github.com/MIngyu789/PhenoAssistant.git`
2. Navigate into the project directory:
   `cd PhenoAssistant`
3. Create the conda environment (this may take ~15 minutes):
   `conda env create -f environment.yml`
4. Activate the environment:
   `conda activate phenoassistant`
5. Install requirements for Leaf-only-sam:
   - `mkdir -p ./models`
   - `pip install git+https://github.com/facebookresearch/segment-anything.git`
   - `wget -O ./models/sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth`
6. Copy `.env.yaml.example` to `.env.yaml` and add your provider settings and credentials. The chat setup reads `API_SUPPLIER`, `MODEL_NAME`, `OPENAI_API_KEY`, and `HF_TOKEN`; Azure configurations also use `AZURE_API_URL` and `AZURE_API_VERSION`. The real `.env.yaml` is ignored by Git; keep credentials private and follow your provider's key-handling guidance.
7. Run the demo at [demo.ipynb](demos/demo.ipynb). Depending on your machine, it may take ~15 minutes to complete. Example outputs are shown in the notebook and saved at [./results/demo](https://github.com/fengchen025/PhenoAssistant/tree/v2/results/demo).

### Start the local FastAPI interface

From the repository root, start the HTTP API:

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

The interactive API page is at `http://127.0.0.1:8000/docs`. The API accepts chat requests at `POST /api/chat` and lists registered tools at `GET /api/tools`. See the [MCP guide](README_MCP.md#run-the-local-http-api) for request format, CORS settings, and security limits. This is a local development interface; do not expose it publicly as-is.

---

Note: All case studies, evaluations, and demo results were generated using GPT-4o (version: 2024-08-06) via Azure OpenAI. Using a different model or provider may lead to different results.

---
## Adding a Tool on the MCP Branch

1. Implement the function in a module under `functions/`.
2. Import it in `tool_registry.py` and add it to `TOOL_REGISTRY` with a unique name and a clear description.
3. Run `python smoke_test.py` to confirm that the MCP server discovers the tool.

The MCP branch uses `tool_registry.py` as its single tool-registration path. The older `@pheno_tool` auto-discovery examples are not used here.

## Fine-tune a vision model

PhenoAssistant can train computer-vision models on an annotated dataset. See [case3.ipynb](demos/cases/case3.ipynb) for an example. The project includes LoRA and full fine-tuning options; check the selected model's requirements and available GPU memory before starting a training run.
