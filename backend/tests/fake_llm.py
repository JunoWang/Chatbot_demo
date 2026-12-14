"""Fake models for tests: a LiteLLM-shaped completion mock and an ADK BaseLlm."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Callable
from types import SimpleNamespace

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types


def completion(content: str | dict, model: str = "fake-model"):
    if isinstance(content, dict):
        content = json.dumps(content)
    return SimpleNamespace(
        model=model,
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
    )


class FakeAdkLlm(BaseLlm):
    """Returns responder(system_instruction) as the model's text."""

    model: str = "fake-adk"
    responder: Callable[[str], str]

    async def generate_content_async(
        self, llm_request, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        sys_text = ""
        cfg = llm_request.config
        if cfg is not None and cfg.system_instruction:
            si = cfg.system_instruction
            sys_text = (
                si
                if isinstance(si, str)
                else "".join(p.text or "" for p in getattr(si, "parts", []) or [])
            )
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=self.responder(sys_text))])
        )
