"""Command line: openagi-lab {evaluate,pipeline,agent,backlog}."""
from __future__ import annotations

import argparse
import asyncio
import sys

from .agent import PROVIDER_ALIASES, get_agent_factory
from .display import print_run, require_api_key
from .evaluation import load_cases, run_suite
from .runtime import Runtime


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="openagi-lab", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("evaluate", help="run the golden query suite (offline)")
    p = sub.add_parser("pipeline", help="trace one query through the 6 SenseGraph stages (offline)")
    p.add_argument("query"); p.add_argument("--user", default="dr_rao")
    p.add_argument("--clarify", action="append", default=[], metavar="TEXT=hc:Concept")
    p.add_argument("--envelope", action="store_true", help="also print the stage-6 prompt envelope")
    a = sub.add_parser("agent", help="ask the live agent (Anthropic, OpenAI, Google ADK, or AWS Strands)")
    a.add_argument("question"); a.add_argument("--user", default="dr_rao"); a.add_argument("--model")
    a.add_argument("--provider", choices=PROVIDER_ALIASES, default=None,
                   help="agent SDK backend (default: AGENT_PROVIDER env, single configured key, or anthropic)")
    sub.add_parser("backlog", help="show the feedback backlog produced by ingestion (offline)")
    args = ap.parse_args(argv)

    rt = Runtime.build()
    if args.cmd == "evaluate":
        results = run_suite(rt, load_cases())
        for r in results:
            print(f"{r.id} {'PASS' if r.passed else 'FAIL'} {'; '.join(r.problems)}")
        return 0 if all(r.passed for r in results) else 1
    if args.cmd == "pipeline":
        clar = dict(x.split("=", 1) for x in args.clarify)
        res = rt.pipeline.run(args.query, rt.policy.principal(args.user), clar or None)
        print(res.summary(rt.ontology))
        if args.envelope:
            print("\n" + res.package.to_prompt())
        return 0
    if args.cmd == "agent":
        factory = get_agent_factory(args.provider)
        require_api_key(factory.provider)
        model = factory.resolve_model(args.model)
        print(f"Using {factory.provider} model: {factory.resolve_model_choice(args.model).describe()}")
        print_run(asyncio.run(factory.run_agent(rt, rt.policy.principal(args.user), args.question, model=model, verbose=True)))
        return 0
    if args.cmd == "backlog":
        for i in rt.backlog.items():
            print(f"{i.id} [{i.kind}] x{i.count} {i.text}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
