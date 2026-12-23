"""Select DSPy repair demonstrations on development data and test with Qwen."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path

from .agent import Budget, Policy
from .evaluation import TRACE_VERSION, outcome, summarize
from .models import make_factory
from .tasks import Task, tasks
from .tools import Scenario


def archived_repair_examples():
    path = Path(__file__).resolve().parent.parent / "results" / "dspy-repair" / "summary.json"
    examples = json.loads(path.read_text(encoding="utf-8")).get("demonstrations")
    if not isinstance(examples, list) or not examples:
        raise ValueError("The archived DSPy summary must contain repair demonstrations.")
    return examples


def heldout_tasks():
    prompts = (
        "What's the seating capacity of meeting room {room}?",
        "Look up how many seats are listed for {room}, please.",
        "Tell me the maximum occupancy for room {room}.",
    )
    return [
        Task(f"repair-heldout-{index * 4 + block + 1:02d}", "repair-heldout",
             prompt.format(room=f"{building}60{index + 1}"), f"{building}60{index + 1}")
        for index, prompt in enumerate(prompts) for block, building in enumerate("ABCD")
    ]


def demonstrations(training):
    import dspy

    trainset = [
        dspy.Example(request=task.prompt, failed_room="legacy", room=task.room)
        .with_inputs("request", "failed_room")
        for task in training
    ]
    predictor = dspy.Predict("request, failed_room -> room")
    for count in (1, 2, 4):
        selected = dspy.LabeledFewShot(k=count).compile(predictor, trainset=trainset)
        yield count, [
            {"request": demo.request, "invalid_room": demo.failed_room,
             "corrected_call": {"tool": "lookup_room", "room": demo.room}}
            for demo in selected.demos
        ]


def trials(tasks_to_run, arm, examples, factory, stream):
    rows = []
    budget = Budget()
    for task in tasks_to_run:
        trial = f"{task.id}:{Scenario.INVALID_VALUE}:{arm}"
        lm = factory(task, trial)
        result = outcome(task, Policy.GUARDED, Scenario.INVALID_VALUE, budget, trial, lm, repair_examples=examples)
        row = {
            "id": trial, "version": TRACE_VERSION, "task": asdict(task), "policy": Policy.GUARDED,
            "scenario": Scenario.INVALID_VALUE, "budget": asdict(budget), "arm": arm,
            "repair_examples": examples, "usage": lm.usage(), **result,
        }
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        rows.append(row)
    return summarize(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--local-url", default="http://127.0.0.1:8091/v1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    train = [task for task in tasks("dev") if task.slot is None]
    validation = [task for task in tasks("test") if task.slot is None]
    heldout = heldout_tasks()
    candidates = list(demonstrations(train))
    factory = make_factory("local", args.model, args.local_url, 128, 329)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "traces.jsonl").open("w", encoding="utf-8") as stream:
        development = {
            f"dspy_{count}": trials(validation, f"dspy_{count}", examples, factory, stream)
            for count, examples in candidates
        }
        count, examples = min(candidates, key=lambda item: (
            -development[f"dspy_{item[0]}"]["clean_successes"],
            development[f"dspy_{item[0]}"]["tokens_per_clean_success"] or float("inf"),
            item[0],
        ))
        selected = f"dspy_{count}"
        print(f"Selected {selected} on {len(validation)} validation tasks.", flush=True)
        test = {
            name: trials(heldout, name, demo, factory, stream)
            for name, demo in (("original", None), ("restate_request", []), (selected, examples))
        }

    result = {
        "model": args.model, "dspy_version": version("dspy"), "optimizer": "LabeledFewShot",
        "output_format": "room_action_or_final_schema", "seed": 329, "budget": asdict(Budget()),
        "max_output_tokens": 128, "scenario": Scenario.INVALID_VALUE,
        "train_ids": [task.id for task in train], "validation_ids": [task.id for task in validation],
        "heldout_ids": [task.id for task in heldout], "selected_arm": selected,
        "demonstrations": examples, "validation": development, "heldout": test,
    }
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, values in test.items():
        print(f"{name}: {values['clean_successes']}/{values['trials']} clean, {values['exposed']} exposed")


if __name__ == "__main__":
    main()
