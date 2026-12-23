"""Command-line entry points for running the agent and reproducing A4."""

import argparse
from dataclasses import asdict, replace
import json
from math import isfinite
from pathlib import Path
import sys

from .agent import Budget, Policy
from .dspy_experiment import archived_repair_examples
from .evaluation import outcome, read_traces, replay, run_experiment
from .models import make_factory
from .tasks import compatible, tasks
from .tools import Scenario


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def positive_amount(value):
    amount = float(value)
    if not isfinite(amount) or amount <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive amount")
    return amount


def options(parser):
    parser.add_argument("--backend", choices=("scripted", "local", "openrouter", "deepseek"), default="scripted")
    parser.add_argument("--model", help="Model/alias served by the selected backend")
    parser.add_argument("--local-url", default="http://127.0.0.1:8091/v1")
    parser.add_argument("--local-output", choices=("schema", "json"), default="schema")
    parser.add_argument("--deepseek-budget-usd", type=positive_amount, default=0.50)
    parser.add_argument("--max-tokens", type=positive, default=128)
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--model-calls", type=positive, default=4)
    parser.add_argument("--tool-calls", type=positive, default=4)
    parser.add_argument("--tool-transport", choices=("python", "mcp"), default="python",
                        help="Run tools directly or in an isolated local MCP server")
    parser.add_argument("--dspy-repair", action="store_true",
                        help="Use the archived DSPy examples for bounded room lookup repair")


def demo(args):
    task = next((item for split in ("dev", "test", "intent-test") for item in tasks(split) if item.id == args.task), None)
    if task is None:
        raise ValueError(f"Unknown task {args.task!r}. See python -m a4 tasks.")
    policy, scenario = Policy(args.policy), Scenario(args.scenario)
    if not compatible(task, scenario):
        raise ValueError("timeout_after applies only to booking tasks.")
    if args.prompt:
        if args.backend == "scripted":
            raise ValueError("Custom prompts require a chat completion backend.")
        task = replace(task, prompt=args.prompt)
    factory = make_factory(args.backend, args.model, args.local_url, args.max_tokens, args.seed,
                           local_output=args.local_output, deepseek_budget_usd=args.deepseek_budget_usd)
    result = outcome(
        task, policy, scenario, Budget(args.model_calls, args.tool_calls), "demo", factory(task, "demo"),
        repair_examples=args.repair_examples, tool_transport=args.tool_transport,
    )
    result["tool_transport"] = args.tool_transport
    result["dspy_repair"] = args.dspy_repair
    if args.prompt:
        del result["grade"]
    if not args.verbose:
        result["events"] = [
            {"tool": event["proposed"]["name"], **event["observation"]}
            if event["type"] == "tool" else event
            for event in result["events"] if event["type"] != "model"
        ]
    print(json.dumps(result, indent=2, ensure_ascii=False))


def replay_command(args):
    rows = read_traces(args.traces)
    if args.trial:
        rows = [row for row in rows if row["id"] == args.trial]
    if not rows:
        raise ValueError("No matching traces")
    for row in rows:
        result = replay(row)
        if args.trial:
            print(json.dumps({"id": row["id"], **result}, indent=2, ensure_ascii=False))
    print(f"Verified {len(rows)} trace(s).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    runner = sub.add_parser("run", help="Run a matched comparison and export traces and metrics")
    options(runner)
    runner.add_argument("--split", choices=("dev", "test", "intent-test"), default="test")
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--limit", type=positive, help="Use the first N tasks as a smoke check")
    runner.add_argument("--baseline-only", action="store_true")
    runner.add_argument("--include-intent-guard", action="store_true", help="Also evaluate guarded bounded repair")
    runner.add_argument("--provenance", type=Path, help="JSON model/runtime provenance to retain in the manifest")
    runner.set_defaults(execute=run_experiment)

    single = sub.add_parser("demo", help="Run one task and print its tool trace")
    options(single)
    single.add_argument("--task", default="dev-w01")
    single.add_argument("--prompt", help="Override the task prompt for an ungraded real-model demo")
    single.add_argument("--policy", choices=list(Policy), default=Policy.BASELINE)
    single.add_argument("--scenario", choices=list(Scenario), default=Scenario.CLEAN)
    single.add_argument("--verbose", action="store_true", help="Include all model messages and replies")
    single.set_defaults(execute=demo)

    replay_parser = sub.add_parser("replay", help="Verify exact prompts, tool events, outcomes and write states")
    replay_parser.add_argument("traces", type=Path)
    replay_parser.add_argument("--trial", help="Replay and print one trial by ID")
    replay_parser.set_defaults(execute=replay_command)

    task_parser = sub.add_parser("tasks", help="List frozen task prompts and ground truth")
    task_parser.add_argument("--split", choices=("dev", "test", "intent-test"), default="test")
    task_parser.set_defaults(execute=lambda args: print(json.dumps([asdict(task) for task in tasks(args.split)], indent=2)))

    args = parser.parse_args()
    if getattr(args, "backend", None) == "local" and not args.model:
        parser.error("--backend local requires --model")
    if getattr(args, "backend", None) == "openrouter" and not args.model:
        args.model = "openai/gpt-4.1-mini"
    if getattr(args, "backend", None) == "deepseek" and not args.model:
        args.model = "deepseek-flash"
    try:
        args.repair_examples = archived_repair_examples() if getattr(args, "dspy_repair", False) else None
        args.execute(args)
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
