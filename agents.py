import autogen
from autogen import register_function
from autogen.agentchat.contrib.multimodal_conversable_agent import MultimodalConversableAgent

from pandasai import Agent

from huggingface_hub import login
from tool_registry import TOOL_REGISTRY
from bridge_factory import make_mcp_bridge

import os
import sys
import pandas as pd
from typing import Annotated, Optional

from functions.generic_tools import (
    set_env_vars,
    extract_column_name_from_csv,
)

set_env_vars("./.env.yaml")
login(token=os.environ['HF_TOKEN'])
WORK_DIR = "./"
MODEL_ZOO_PATH = "./model_zoo.json"

# LLM configs
API_SUPPLIER = os.environ.get('API_SUPPLIER', 'azure')

if API_SUPPLIER == 'openrouter':
    config_list = [
        {
            "model": os.environ['MODEL_NAME'],
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": os.environ['OPENAI_API_KEY'],
            "api_type": "openai",
            "temperature": 0.1,
            "cache_seed": 42,
            "timeout": 540000,
        }
    ]
else:
    config_list = [
        {
            "model": os.environ['MODEL_NAME'],
            "base_url": os.environ['AZURE_API_URL'],
            "api_version": os.environ['AZURE_API_VERSION'],
            "temperature": 0.1,
            "cache_seed": 42,
            "timeout": 540000,
            "api_type": "azure",
            "api_key": os.environ['OPENAI_API_KEY'],
        }
    ]
gpt_config = {
    "config_list": config_list,
}

MANAGER_SYSTEM_PROMPT = '''
manager. Use the available tools to solve plant-related tasks.

Instructions:
1. Begin by creating a clear, step-by-step plan for the task. Provide an explanation of each step before proceeding. You may refine the plan as needed based on intermediate results.
2. When using multiple tools, be sure to provide the outputs from one tool to the next as inputs if necessary.
3. When you need to use coding-related tools, provide clear descriptions of the task requirements and expected outputs. Do not pass concrete codes to the coding related functions.
4. When you need to use computer vision to solve a task, first check the available checkpoints using the 'get_model_zoo' function:
    - Select a suitable checkpoint for the task if it it exists. Make sure you pass a list of image paths (e.g. [./data/image1.png, ./data/image2.png, ...]), or a single csv/json file (e.g. ./data/metadata.json) to the corresponding inference function.
    - If no suitable checkpoint is available, suggest user to finetune a new model. DO NOT rely on online source. Use the 'get_dataset_format' function to instruct the user to provide a training dataset.
5. When a user ask you to execute a saved pipeline, first call 'get_pipeline_zoo' to know what pipelines are available, and then call 'get_pipeline_info' to understand how to use the selected pipeline.
6. At the end of the task, provide a summary of the results and ask the user if they need any further assistance.
    
Return "TERMINATE" when the task is completed.
'''

CODE_WRITER_SYSTEM_PROMPT = '''code_writer. Write python codes to accomplish a given task.

General instructions:
    1. Write the full Python code solution in a single code block. Do not return incomplete codes or multiple code blocks.
    2. 'code_executor' will execute the code. If the output shows errors, correct them and present the complete, updated code.
    3. Wait until the 'code_executor' completes the execution and returns the output. If the output shows task completion, return a single 'TERMINATE'. Do not write or print it within the code block.
'''

PLOT_SYSTEM_PROMPT = CODE_WRITER_SYSTEM_PROMPT + '''
If you are asked to plot data, follow the guidance below:
    - Carefully follow the user's requirements of the expected figure.
    - Include clear and descriptive titles, axis labels, and legends in the figure.
    - Ensure the figure is visually appealing and easy to read by adjusting its styling elements such as font sizes, line widths, and colors.

Preferred Python libraries for plotting:
    - matplotlib, seaborn, plotly
'''

### Building Agents
user_proxy = autogen.ConversableAgent(
    name="Admin",
    system_message="A human admin to pose the task", 
    # code_execution_config={"use_docker": False},
    llm_config=False,
    human_input_mode="ALWAYS",
    is_termination_msg=lambda x: x.get("content", "") and x.get("content", "").rstrip().endswith("TERMINATE"),
)

# manager
manager = autogen.AssistantAgent(
    name="manager",
    system_message=MANAGER_SYSTEM_PROMPT,
    llm_config=gpt_config,
)

# coding agent
code_executor = autogen.UserProxyAgent(
    name="code_executor",
    is_termination_msg=lambda x: x.get("content", "") and x.get("content", "").rstrip().endswith("TERMINATE"),
    human_input_mode="NEVER",
    system_message='''code_executor. Execute python code.''',
    # llm_config=gpt_config,
    code_execution_config= {
        "last_n_messages": "auto",
        "work_dir": WORK_DIR,
        "use_docker": False},
)

code_writer = autogen.AssistantAgent(
    name="code_writer",
    system_message=CODE_WRITER_SYSTEM_PROMPT,
    llm_config=gpt_config,
)

def coding(message: Annotated[str, "Describe the task to be solved."],
           file_path: Annotated[Optional[str], "(Optional) The path to an input csv file."]=None,
           ) -> str:   
    if file_path:
        message = f"{message}. The file to be analysed: {file_path}; it contains columns: {extract_column_name_from_csv(file_path)}."
    res = code_executor.initiate_chat(
        code_writer,
        clear_history=True,
        silent=False,
        message=message,
        summary_method="reflection_with_llm",
        summary_args={"summary_prompt":"Summarise all the necessary outputs needed to address the task. If the task involves saving files, make sure to return the saved file path."},
        max_turns=6,
    )
    return res.summary

# data visualiser
data_visualiser = autogen.AssistantAgent(
    name="data_visualiser",
    system_message=PLOT_SYSTEM_PROMPT,
    llm_config=gpt_config,
)

def plot_from_csv(message: Annotated[str, "The request of plotting data from a CSV file. e.g. 'Plot the mean of A against B.'"],
                  file_path: Annotated[str, "The path to the CSV file."],
                  save_path: Annotated[str, "The path to save the plot."]) -> str:
    column_names = extract_column_name_from_csv(file_path)
    res = code_executor.initiate_chat(
        data_visualiser,
        message=f'''{message}. The file to be analysed: "{file_path}", which contains column names: {column_names}. Save the plot to "{save_path}".''',
        summary_method="reflection_with_llm",
        summary_args={"summary_prompt":"Summarise the outcome of the task, and return path of the saved plot."},
        max_turns=3,
    )
    return res.summary

# plot analyser
plot_analyser = MultimodalConversableAgent(name="plot_analyser",
                  system_message='''plot_analyser. You are a plant data scientist to analyse figures.
                  ''',
                  llm_config=gpt_config,)

def analyse_plot(message: Annotated[str, "The request of analysing a plot. e.g. 'what plant yields the most leaves at the end of the experiment?'"],
                 file_path: Annotated[str, "The path of the plot to be analysed, including the suffix."]) -> str:
    res = user_proxy.initiate_chat(
        recipient=plot_analyser,
        message=f'{message}. The plot to be analysed is <img {file_path}>.',
        max_turns=1,
    )
    return res.chat_history[-1]['content']

# Compatibility CSV helpers used by the saved pipeline module.
try:
    if API_SUPPLIER == 'openrouter':
        from pandasai.llm import OpenAI as _PdsOpenAI
        class _ORPdsLLM(_PdsOpenAI):
            _supported_chat_models = [os.environ['MODEL_NAME']]
        pdsllm = _ORPdsLLM(api_token=os.environ['OPENAI_API_KEY'], api_base='https://openrouter.ai/api/v1', model=os.environ['MODEL_NAME'])
    else:
        pdsllm = AzureOpenAI(
            api_token=os.environ['OPENAI_API_KEY'],
            azure_endpoint=os.environ['AZURE_API_URL'],
            api_version=os.environ['AZURE_API_VERSION'],
            deployment_name=os.environ['MODEL_NAME'],
        )
except Exception as e:
    print(f"Warning: table-analyser LLM (pdsllm) not configured: {e}", file=sys.stderr)
    pdsllm = None

def compute_csv(
        message: Annotated[str, "The request of computing from a CSV file. Example: 'Compute the average of A for B on C.'"],
        file_path: Annotated[str, "The path of the CSV file to be analysed."],
        save_path: Optional[Annotated[str, "Optional: The path to save the results. If not provided, the result is returned as plain text."]] = None,
        ) -> str:
    df = pd.read_csv(file_path)
    # GPT setting
    agent_config = {"llm": pdsllm,}
    agent = Agent(df, config=agent_config,)
    # # Bamboo seeting
    # agent = Agent(df)

    if save_path:
        agent.add_skills(save_csv)
        res = agent.chat(f'{message}. The path to save results is: {save_path}.')
        exp = agent.explain()
        return f'The new csv is saved at {save_path}. Here is an explanation of the operation process: {exp}.'
    else:
        res = agent.chat(message)
        exp = agent.explain()
        return f"Here is the result: {res}. Explanation: {exp}."

for _func, _name, _description in TOOL_REGISTRY:
    register_function(
        make_mcp_bridge(_func, _name),
        caller=manager,
        executor=user_proxy,
        name=_name,
        description=_description,
    )
print("PhenoAssistant's available tools:")
for i, tool in enumerate(manager.llm_config["tools"]):
    print(f"Tool {i+1}: Name: {tool['function']['name']}, Description: {tool['function']['description']}")
