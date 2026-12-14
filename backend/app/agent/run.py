"""Debug CLI: run one turn of the agent without the API service.

python -m app.agent.run --customer C001 "Why did my bill go up?"
python -m app.agent.run --customer C004 --json "What's this proration charge?"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid

from app.agent.pipeline import TurnContext, overview_for, run_turn


async def _main(args: argparse.Namespace) -> None:
    ov = overview_for(args.customer)
    ctx = TurnContext(
        customer_id=args.customer,
        brand=ov["brand"],
        overview=ov,
        history=[{"speaker": "customer", "text": args.question}],
        conversation_id=f"cli-{uuid.uuid4().hex[:8]}",
        rep_id="cli",
    )
    r = await run_turn(ctx, args.question, use_llm=not args.no_llm)
    if args.save:
        from app.db import store

        store.create_conversation(ctx.conversation_id, ctx.customer_id, ctx.brand, "cli")
        store.add_message(ctx.conversation_id, 1, "customer", args.question)
        store.save_suggestion(ctx.conversation_id, 1, r)
    if args.json:
        print(json.dumps(r.as_dict(), indent=2, default=str))
        return
    print(f"customer {args.customer} ({ctx.brand}) · plan: {r.plan}")
    for s in r.steps:
        tok = f" tokens {s['prompt_tokens']}/{s['completion_tokens']}" if s["prompt_tokens"] else ""
        print(f"  {s['name']:<10} {s['latency_ms']:>7.1f} ms{tok}  {s['detail'] or ''}")
    if r.sql:
        print(f"\nSQL [{r.sql['source']}]: {r.sql['sql']}")
        print("  " + " | ".join(r.sql["columns"]))
        for row in r.sql["rows"][:10]:
            print("  " + " | ".join(str(v) for v in row))
    if r.passages:
        print("\nPassages:")
        for i, p in enumerate(r.passages):
            print(f"  [D{i + 1}] {p['doc_id']} › {p['section_path']} (score {p['score']})")
    print(
        f"\nDegradation level {r.degradation_level}"
        + (f" ({r.degradation_reason})" if r.degradation_reason else "")
    )
    print(f"Answer ({r.confidence}): {r.answer}")
    if r.validation:
        print(f"Validation: {r.validation}")
    print(f"Total {r.total_ms} ms · suggestion {r.suggestion_id}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run one agent turn from the command line.")
    ap.add_argument("--customer", required=True)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-llm", action="store_true", help="heuristic planner, sources only")
    ap.add_argument("--save", action="store_true", help="write the suggestion to the app DB")
    ap.add_argument("question")
    import sys

    from app.observability import logging as obs_logging

    obs_logging.configure(stream=sys.stderr)  # keep stdout clean for --json and piping
    asyncio.run(_main(ap.parse_args()))


if __name__ == "__main__":
    main()
