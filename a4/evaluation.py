"""Run, aggregate, and replay the paired recovery study."""

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import json
from math import sqrt
import platform
import random
from statistics import mean, median
from time import perf_counter

from cs329z_hw1.llm import OutputTruncated

from .agent import Budget, PILOT_SYSTEM, Policy, SYSTEM, run_agent
from .models import DEEPSEEK_PEAK_RATES, make_factory
from .tasks import Task, compatible, grade, tasks
from .tools import Scenario


TREATMENTS = (Policy.PLAIN, Policy.TYPED, Policy.BOUNDED)
TRACE_VERSION = 2


def outcome(task, policy, scenario, budget, trial, lm, *,
            system=SYSTEM, repair_examples=None, tool_transport="python"):
    def execute(store=None):
        return run_agent(
            task.prompt, lm, policy, scenario, task.target, budget, trial,
            system=system, repair_examples=repair_examples, store=store,
        )

    if tool_transport == "mcp":
        from .mcp_client import run_with_mcp

        started = perf_counter()
        result, state = run_with_mcp(execute)
        result["runtime_s"] = round(perf_counter() - started, 6)
    else:
        result, executor = execute()
        state = executor.state
    return {
        **result,
        "state": {"reads": state.reads, "bookings": state.bookings},
        "grade": grade(task, result["answer"], state),
    }


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_experiment(args):
    budget = Budget(args.model_calls, args.tool_calls)
    chosen = tasks(args.split)
    if args.limit is not None:
        chosen = chosen[:args.limit]
    rng = random.Random(args.seed)
    policies = (*TREATMENTS, Policy.GUARDED) if args.include_intent_guard else TREATMENTS
    jobs = [(task, Scenario.CLEAN, (Policy.BASELINE,)) for task in chosen]
    if not args.baseline_only:
        groups = [
            (task, scenario, policies)
            for task in chosen for scenario in Scenario
            if scenario != Scenario.CLEAN and compatible(task, scenario)
        ]
        rng.shuffle(groups)
        jobs.extend(groups)
    factory = make_factory(args.backend, args.model, args.local_url, args.max_tokens, args.seed,
                           local_output=args.local_output, deepseek_budget_usd=args.deepseek_budget_usd)
    provenance = (
        json.loads(args.provenance.read_text(encoding="utf-8-sig")) if args.provenance else None
    )
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    with manifest_path.open("x", encoding="utf-8") as output:
        meta = {
            "trace_version": TRACE_VERSION,
            "status": "running",
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "backend": args.backend,
            "tool_transport": args.tool_transport,
            "repair_prompt": "dspy_examples" if args.repair_examples else "original",
            "model": args.model if args.backend != "scripted" else "oracle-scripted",
            "model_provenance": provenance,
            "python": platform.python_version(),
            "system": platform.platform(),
            "sampling": {
                "order_seed": args.seed,
                "requested_temperature": 0 if args.backend in ("local", "deepseek") else None,
                "max_output_tokens": args.max_tokens,
                "json_grammar": (
                    "room_action_or_final_schema" if args.backend == "local" and args.local_output == "schema"
                    else "json_object" if args.backend in ("local", "deepseek") else None
                ),
                "memoized_identical_requests": args.backend in ("local", "deepseek"),
            },
            "budget": asdict(budget),
            "split": args.split,
            "task_ids": [task.id for task in chosen],
            "baseline_only": args.baseline_only,
            "recovery_policies": [] if args.baseline_only else list(policies),
            "planned_trials": sum(len(policies) for _, _, policies in jobs),
        }
        if args.backend == "deepseek":
            meta["sampling"]["thinking"] = "disabled"
            meta["billing"] = {
                "budget_usd": args.deepseek_budget_usd, "estimate_basis": "peak_rates",
                "peak_usd_per_million_tokens": dict(zip(
                    ("uncached_input", "cached_input", "output"), DEEPSEEK_PEAK_RATES[args.model]
                )),
            }
        json.dump(meta, output, indent=2)
    rows = []
    try:
        with (root / "traces.jsonl").open("x", encoding="utf-8") as stream:
            for task, scenario, policies in jobs:
                for policy in rng.sample(policies, len(policies)):
                    trial = f"{task.id}:{scenario}:{policy}"
                    lm = factory(task, trial)
                    result = outcome(
                        task, policy, scenario, budget, trial, lm,
                        repair_examples=args.repair_examples, tool_transport=args.tool_transport,
                    )
                    usage = lm.usage() if hasattr(lm, "usage") else {}
                    row = {
                        "version": TRACE_VERSION, "id": trial, "task": asdict(task), "policy": policy,
                        "scenario": scenario, "budget": asdict(budget), "usage": usage, **result,
                        "repair_examples": args.repair_examples, "tool_transport": args.tool_transport,
                    }
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    rows.append(row)
                    if len(rows) % 25 == 0:
                        print(f"Completed {len(rows)}/{meta['planned_trials']} trials", flush=True)
        write_summary(root, rows, args.seed)
    except BaseException:
        meta.update(status="incomplete", completed_trials=len(rows))
        _json(manifest_path, meta)
        raise
    meta.update(status="complete", completed_trials=len(rows))
    if args.backend == "deepseek":
        meta["billing"]["estimated_api_peak_usd"] = sum(
            row["usage"]["api_estimated_peak_usd"] for row in rows
        )
    _json(manifest_path, meta)
    print(f"Completed {len(rows)} trials. Results: {root}", flush=True)


def read_traces(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def wilson(successes, total):
    if not total:
        return None, None
    z = 1.96
    probability = successes / total
    denominator = 1 + z * z / total
    centre = (probability + z * z / (2 * total)) / denominator
    radius = z * sqrt(probability * (1 - probability) / total + z * z / (4 * total * total)) / denominator
    return max(0, centre - radius), min(1, centre + radius)


def summarize(rows):
    n = len(rows)
    successes = sum(row["grade"]["success"] for row in rows)
    exposed = [row for row in rows if row["exposed"]]
    recovered = sum(row["grade"]["success"] and row["tool_recovered"] for row in exposed)
    lower, upper = wilson(recovered, len(exposed))
    clean = sum(row["grade"]["clean_success"] for row in rows)
    tokens = [row["usage"].get("input_tokens") for row in rows]
    total_tokens = (
        sum(input_count + row["usage"]["output_tokens"] for input_count, row in zip(tokens, rows))
        if all(count is not None for count in tokens) else None
    )
    costs = [row["usage"].get("cost_usd") for row in rows]
    seconds = [row["usage"].get("model_seconds", row["usage"].get("seconds")) for row in rows]
    return {
        "trials": n, "exposed": len(exposed), "successes": successes, "recovered": recovered,
        "success_rate": successes / n,
        "recovery_rate": recovered / len(exposed) if exposed else None,
        "recovery_ci_low": lower, "recovery_ci_high": upper,
        "clean_successes": clean,
        "duplicate_actions": sum(row["grade"]["duplicate_actions"] for row in rows),
        "unwanted_writes": sum(row["grade"]["unwanted_writes"] for row in rows),
        "blocked_writes": sum(row["stop"] == "write_blocked" for row in rows),
        "mean_model_calls": mean(row["model_calls"] for row in rows),
        "mean_tool_calls": mean(row["tool_calls"] for row in rows),
        "tokens_per_success": total_tokens / successes if successes and total_tokens is not None else None,
        "tokens_per_clean_success": total_tokens / clean if clean and total_tokens is not None else None,
        "usd_per_success": sum(costs) / successes if successes and all(cost is not None for cost in costs) else None,
        "median_model_seconds": median(seconds) if all(value is not None for value in seconds) else None,
        "median_harness_wall_seconds": median(row["runtime_s"] for row in rows),
    }


def paired_bootstrap(rows, seed):
    by_task = defaultdict(dict)
    for row in rows:
        if row["scenario"] != Scenario.CLEAN:
            by_task[row["task"]["id"]][(row["scenario"], row["policy"])] = row["grade"]["clean_success"]
    if not by_task:
        return []
    rng = random.Random(seed)
    output = []
    contrasts = ((Policy.BOUNDED, Policy.PLAIN), (Policy.BOUNDED, Policy.TYPED), (Policy.GUARDED, Policy.BOUNDED))
    for intervention, other in contrasts:
        clusters = []
        for outcomes in by_task.values():
            scenarios = [
                scenario for scenario, policy in outcomes
                if policy == intervention and (scenario, other) in outcomes
            ]
            if scenarios:
                clusters.append((sum(outcomes[(case, intervention)] - outcomes[(case, other)] for case in scenarios),
                                 len(scenarios)))
        total = sum(size for _, size in clusters)
        if not total:
            continue
        estimates = []
        for _ in range(2000):
            sample = rng.choices(clusters, k=len(clusters))
            estimates.append(sum(diff for diff, _ in sample) / sum(size for _, size in sample))
        estimates.sort()
        output.append({"contrast": f"{intervention} - {other}", "pairs": total,
                       "delta": sum(diff for diff, _ in clusters) / total,
                       "ci95_low": estimates[50], "ci95_high": estimates[1949]})
    return output


def write_summary(root, rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["policy"], row["scenario"])].append(row)
        groups[(row["policy"], "all")].append(row)
    summary = [
        {"policy": policy, "scenario": scenario, **summarize(group)}
        for (policy, scenario), group in sorted(groups.items())
    ]
    paired = paired_bootstrap(rows, seed)
    _json(root / "summary.json", {"groups": summary, "paired_clean_success": paired})
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (root / "outcomes.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["id", "policy", "scenario", "model_calls", "tool_calls", "stop",
                  "exposed", "tool_recovered", "success", "clean_success", "duplicate_actions", "unwanted_writes"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, **row["grade"]} for row in rows)


def replay(row):
    systems = {1: PILOT_SYSTEM, TRACE_VERSION: SYSTEM}
    if row["version"] not in systems:
        raise ValueError(f"Unsupported trace version: {row['version']}")
    expected = iter(event for event in row["events"] if event["type"] == "model")

    def recorded(messages):
        turn = next(expected, None)
        if turn is None or turn["messages"] != messages:
            raise ValueError(f"Model-request mismatch in {row['id']}")
        if turn.get("truncated"):
            raise OutputTruncated(turn["reply"], model="replay", max_tokens=0, output_tokens=0)
        return turn["reply"]

    result = outcome(Task(**row["task"]), Policy(row["policy"]), Scenario(row["scenario"]),
                     Budget(**row["budget"]), row["id"], recorded, system=systems[row["version"]],
                     repair_examples=row.get("repair_examples"))
    for key, value in result.items():
        if key != "runtime_s" and row[key] != value:
            raise ValueError(f"Replay mismatch in {row['id']} at {key}")
    if next(expected, None) is not None:
        raise ValueError(f"Unused model replies in {row['id']}")
    return result
