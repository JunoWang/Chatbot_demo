"""Thin LiteLLM wrapper: one configured model per role.

Switching models or providers is a .env change (MODEL_<ROLE>), never a code change.
Component 8 adds backup models, retries and circuit breaking on top of this.
"""

from __future__ import annotations

import asyncio
import contextvars
import os
import random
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


_SEM: Any = None  # loop -> semaphore


def _semaphore():
    """Per-instance limit on concurrent model calls. One semaphore per event loop: an
    asyncio.Semaphore is bound to the loop that first waits on it, and the CLI, evals
    and tests each run their own loop."""
    import asyncio
    import weakref

    global _SEM
    if _SEM is None:
        _SEM = weakref.WeakKeyDictionary()
    loop = asyncio.get_running_loop()
    sem = _SEM.get(loop)
    if sem is None:
        sem = _SEM[loop] = asyncio.Semaphore(get_settings().llm_max_concurrency)
    return sem


def _record(
    role: str,
    model: str | None,
    messages: list,
    resp: Any,
    t_start: float,
    retries: int,
    error: str | None,
) -> None:
    from app.observability import llm_records

    try:
        out = resp.choices[0].message.content if resp is not None else None
    except Exception:
        out = None
    llm_records.record(
        role=role,
        model=model,
        messages=messages,
        output=out,
        usage=usage_of(resp) if resp is not None else None,
        latency_ms=(asyncio.get_running_loop().time() - t_start) * 1000,
        retries=retries,
        error=error,
    )


class LLMUnavailable(RuntimeError):
    """Every model for the role failed or is circuit-open."""


# What the last complete() call in this task actually did (model used, backup, retries).
LAST_CALL: contextvars.ContextVar[dict | None] = contextvars.ContextVar("LAST_CALL", default=None)


def models_for(role: Role) -> list[str]:
    s = get_settings()
    backup = getattr(s, f"model_{role}_backup", "")
    return [m for m in (model_for(role), backup) if m]


def _retryable(e: Exception) -> bool:
    if isinstance(e, asyncio.TimeoutError | TimeoutError):
        return True
    status = getattr(e, "status_code", None)
    if isinstance(status, int):
        return status == 429 or status >= 500
    name = type(e).__name__
    return any(
        k in name
        for k in (
            "Timeout",
            "RateLimit",
            "ServiceUnavailable",
            "InternalServer",
            "APIConnection",
            "BadGateway",
        )
    )


def _reasoning_kwargs(model: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    """reasoning_effort for Gemini models, unless the caller set one."""
    effort = get_settings().llm_reasoning_effort
    if not effort or "reasoning_effort" in kwargs or "gemini" not in model:
        return {}
    return {"reasoning_effort": effort}


async def _acompletion(**kw: Any) -> Any:  # seam for tests
    return await litellm.acompletion(**kw)


async def complete(
    role: Role,
    messages: list[dict[str, Any]],
    *,
    response_format: Any | None = None,
    temperature: float = 0.0,
    **kwargs: Any,
) -> Any:
    """Chat completion for `role`: primary model, one retry with jittered backoff on
    timeout/429/5xx, then the backup model. Circuit-open models are skipped."""
    from app.llm import resilience

    _load_dotenv_into_environ()
    timeout = kwargs.pop("timeout", get_settings().llm_timeout_s)
    # Total time for all attempts (retry + backup): no call outlives its budget.
    budget = kwargs.pop("budget", timeout * 2)
    t_start = asyncio.get_running_loop().time()
    t_end = asyncio.get_running_loop().time() + budget
    models = models_for(role)
    errors: list[str] = []
    retries = 0
    for idx, model in enumerate(models):
        br = resilience.breaker(f"model:{model}")
        if not br.allow():
            errors.append(f"{model}: circuit open")
            continue
        for attempt in range(2):
            remaining = t_end - asyncio.get_running_loop().time()
            if remaining <= 0.05:
                errors.append(f"{model}: budget exhausted")
                break
            try:
                resilience.check("all_models_down")
                if idx == 0:
                    resilience.check("primary_model_down")
                async with _semaphore():
                    resp = await asyncio.wait_for(
                        _acompletion(
                            model=model,
                            messages=messages,
                            temperature=temperature,
                            response_format=response_format,
                            timeout=min(timeout, remaining),
                            **_reasoning_kwargs(model, kwargs),
                            **kwargs,
                        ),
                        timeout=min(timeout, remaining),
                    )
                br.record(True)
                LAST_CALL.set(
                    {
                        "role": role,
                        "model": model,
                        "backup": idx > 0,
                        "retries": retries,
                        "errors": errors,
                    }
                )
                _record(role, model, messages, resp, t_start, retries, None)
                return resp
            except resilience.InjectedFault as e:
                br.record(False)
                errors.append(f"{model}: {e}")
                break  # an outage: go straight to the backup
            except Exception as e:
                br.record(False)
                errors.append(f"{model}: {type(e).__name__}")
                if (
                    attempt == 0
                    and _retryable(e)
                    and br.allow()
                    and t_end - asyncio.get_running_loop().time() > 0.5
                ):
                    retries += 1
                    await asyncio.sleep(0.2 + random.random() * 0.3)
                    continue
                break
    LAST_CALL.set(
        {"role": role, "model": None, "backup": False, "retries": retries, "errors": errors}
    )
    _record(role, None, messages, None, t_start, retries, "; ".join(errors) or "unavailable")
    raise LLMUnavailable("; ".join(errors) or f"no model configured for {role}")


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
    from app.llm import resilience

    _load_dotenv_into_environ()
    s = get_settings()
    resilience.check("embedding_down")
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
