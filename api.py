"""Local HTTP API that lets a browser client use the existing MCP-backed agent."""

import asyncio
import hmac
import os
import threading
from typing import Any

import autogen
from autogen import register_function
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents import MANAGER_SYSTEM_PROMPT, gpt_config
from bridge_factory import make_mcp_bridge
from tool_registry import TOOL_REGISTRY


app = FastAPI(
    title="PhenoAssistant API",
    description="HTTP interface for the existing PhenoAssistant manager and MCP tools.",
    version="0.1.0",
)

# Allow the usual local React development origins. Set
# PHENO_API_ALLOWED_ORIGINS to a comma-separated list for another frontend URL.
allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "PHENO_API_ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

_chat_lock = threading.Lock()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)


class ChatResponse(BaseModel):
    reply: str


def _check_api_token(authorization: str | None) -> None:
    """Require a bearer token when PHENO_API_TOKEN is configured."""
    expected = os.getenv("PHENO_API_TOKEN")
    if not expected:
        return

    scheme, _, supplied = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=401,
            detail="A valid bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _run_manager_chat(message: str) -> str:
    """Create isolated AutoGen agents for a request and reuse the MCP bridges."""
    web_client = autogen.UserProxyAgent(
        name="WebClient",
        system_message="A web client submitting a user task.",
        llm_config=False,
        human_input_mode="NEVER",
        code_execution_config=False,
        max_consecutive_auto_reply=12,
        is_termination_msg=lambda msg: (msg.get("content") or "").rstrip().endswith("TERMINATE"),
    )
    manager = autogen.AssistantAgent(
        name="manager",
        system_message=MANAGER_SYSTEM_PROMPT,
        llm_config=gpt_config,
    )

    for func, name, description in TOOL_REGISTRY:
        register_function(
            make_mcp_bridge(func, name),
            caller=manager,
            executor=web_client,
            name=name,
            description=description,
        )

    result = web_client.initiate_chat(
        recipient=manager,
        message=message,
        clear_history=True,
        silent=True,
        max_turns=20,
    )

    for entry in reversed(result.chat_history or []):
        content = entry.get("content")
        if entry.get("name") == "manager" and isinstance(content, str) and content.strip():
            reply = content.strip()
            if reply.endswith("TERMINATE"):
                reply = reply[:-len("TERMINATE")].rstrip()
            if reply:
                return reply

    raise RuntimeError("The assistant completed without returning a text reply.")


def _run_manager_chat_serialized(message: str) -> str:
    with _chat_lock:
        return _run_manager_chat(message)


@app.get("/health")
def health() -> dict[str, str]:
    """Return a lightweight process health response."""
    return {"status": "ok", "service": "phenoassistant-api"}


@app.get("/api/tools")
def list_tools(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """List the MCP tools available to the assistant."""
    _check_api_token(authorization)
    return {
        "tools": [
            {"name": name, "description": description}
            for _func, name, description in TOOL_REGISTRY
        ]
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    authorization: str | None = Header(default=None),
) -> ChatResponse:
    """Send one natural-language task to the manager and return its response."""
    _check_api_token(authorization)
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="message must not be blank.")

    # Agent runs and MCP stdio calls are synchronous. Keep them off the ASGI event
    # loop and serialize requests while tools may touch shared local files.
    try:
        reply = await asyncio.to_thread(_run_manager_chat_serialized, message)
    except Exception as exc:
        # Avoid returning stack traces, local paths, or provider details to browsers.
        raise HTTPException(
            status_code=502,
            detail=f"Assistant request failed ({type(exc).__name__}). Check the API server terminal.",
        ) from exc

    return ChatResponse(reply=reply)
