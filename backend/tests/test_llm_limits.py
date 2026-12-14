"""Component 6: per-instance LLM concurrency limit (no server; real client code)."""

from app.llm import client as llm

from .fake_llm import completion


async def test_llm_semaphore_bounds_concurrency(monkeypatch):
    import asyncio

    from app.config import get_settings

    monkeypatch.setattr(llm, "_SEM", None)
    monkeypatch.setattr(get_settings(), "llm_max_concurrency", 2)
    running = peak = 0

    async def slow(**kw):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return completion({"ok": True}, model=kw["model"])

    monkeypatch.setattr(llm, "_acompletion", slow)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    await asyncio.gather(
        *[llm.complete("answer", [{"role": "user", "content": "x"}]) for _ in range(8)]
    )
    assert peak == 2


def test_llm_semaphore_works_across_event_loops(monkeypatch):
    """The CLI, evals and tests each start their own loop; a semaphore bound to the
    first loop must not break the next one."""
    import asyncio

    from app.config import get_settings

    monkeypatch.setattr(llm, "_SEM", None)
    monkeypatch.setattr(get_settings(), "llm_max_concurrency", 1)

    async def slow(**kw):
        await asyncio.sleep(0.01)
        return completion({"ok": True}, model=kw["model"])

    monkeypatch.setattr(llm, "_acompletion", slow)

    async def burst():
        await asyncio.gather(
            *[llm.complete("answer", [{"role": "user", "content": "x"}]) for _ in range(3)]
        )

    asyncio.run(burst())
    asyncio.run(burst())  # a second loop, with contention
