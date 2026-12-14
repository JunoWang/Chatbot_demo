"""Thin LiteLLM wrapper: one configured model per role.

Switching models or providers is a .env change (MODEL_<ROLE>), never a code change.
Component 8 adds backup models, retries and circuit breaking on top of this.
"""

from __future__ import annotations

import os
from typing import Any, Literal

import litellm

from app.config import get_settings

Role = Literal["planner", "answer", "sql", "judge"]

litellm.drop_params = True  # ignore params a provider doesn't support
litellm.suppress_debug_info = True

_CREDENTIAL_ENV = {
    "gemini/": ("GEMINI_API_KEY",),
    "vertex_ai/": ("VERTEXAI_PROJECT", "GOOGLE_CLOUD_PROJECT"),
    "anthropic/": ("ANTHROPIC_API_KEY",),
    "claude": ("ANTHROPIC_API_KEY",),
    "openai/": ("OPENAI_API_KEY",),
    "gpt-": ("OPENAI_API_KEY",),
    "text-embedding-": ("OPENAI_API_KEY",),
}


def model_for(role: Role | Literal["embedding"]) -> str:
    return getattr(get_settings(), f"model_{role}")


def has_credentials(model: str) -> bool:
    """True if the env holds a credential for the provider of `model`."""
    _load_dotenv_into_environ()
    if model.startswith("local/"):
        return True
    for prefix, keys in _CREDENTIAL_ENV.items():
        if model.startswith(prefix):
            return any(os.environ.get(k) for k in keys)
    return False


def _load_dotenv_into_environ() -> None:
    """LiteLLM reads provider keys from os.environ; mirror .env there once."""
    from app.config import REPO_ROOT

    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if value and key.strip() not in os.environ:
            os.environ[key.strip()] = value.strip()


_SEM: Any = None


def _semaphore():
    import asyncio

    global _SEM
    if _SEM is None:
        _SEM = asyncio.Semaphore(get_settings().llm_max_concurrency)
    return _SEM


async def complete(
    role: Role,
    messages: list[dict[str, Any]],
    *,
    response_format: Any | None = None,
    temperature: float = 0.0,
    **kwargs: Any,
) -> Any:
    """Chat completion with the model configured for `role`."""
    _load_dotenv_into_environ()
    async with _semaphore():
        return await litellm.acompletion(
            model=model_for(role),
            messages=messages,
            temperature=temperature,
            response_format=response_format,
            timeout=kwargs.pop("timeout", get_settings().llm_timeout_s),
            **kwargs,
        )


def usage_of(resp: Any) -> dict:
    """Token usage and model of a completion response, tolerant of missing fields."""
    u = getattr(resp, "usage", None)
    return {
        "model": getattr(resp, "model", None),
        "prompt_tokens": getattr(u, "prompt_tokens", None) if u else None,
        "completion_tokens": getattr(u, "completion_tokens", None) if u else None,
    }


EMBED_STATS = {"calls": 0, "texts": 0}


async def embed(texts: list[str], *, task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Batch-embed texts with the configured embedding model and dimension."""
    _load_dotenv_into_environ()
    s = get_settings()
    EMBED_STATS["calls"] += 1
    EMBED_STATS["texts"] += len(texts)
    if s.model_embedding.startswith("local/"):
        from app.llm.local_embed import embed_one

        return [embed_one(t, s.embedding_dim) for t in texts]
    extra: dict[str, Any] = {}
    if s.model_embedding.startswith(("gemini/", "vertex_ai/")):
        extra["task_type"] = task
    resp = await litellm.aembedding(
        model=s.model_embedding,
        input=texts,
        dimensions=s.embedding_dim,
        timeout=s.llm_timeout_s,
        **extra,
    )
    return [d["embedding"] for d in resp.data]
