"""Backends with the same messages-to-text contract as the Stanford starter."""

import json
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from cs329z_hw1.llm import LM, OutputTruncated, ScriptedLM

from .tools import ROOMS, ROOM_PATTERN, SLOT_PATTERN


DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
# USD per million uncached input, cached input, and output tokens at peak rates.
DEEPSEEK_PEAK_RATES = {"deepseek-flash": (0.30, 0.006, 1.20), "deepseek-v4-pro": (1.32, 0.044, 3.96)}
JSON_OBJECT = {"type": "json_object"}


def _object(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


_ROOM = {"type": "string", "pattern": f"^{ROOM_PATTERN}$"}
_SLOT = {"type": "string", "pattern": f"^{SLOT_PATTERN}$"}
_ACTION = {"anyOf": [
    _object({"tool": {"const": "lookup_room"}, "room": _ROOM}),
    _object({"tool": {"const": "book_room"}, "room": _ROOM, "slot": _SLOT}),
]}
_ANSWER = _object({"answer": {"anyOf": [{"type": "integer"}, {"type": "string"}]}})


def _room_response_format(messages):
    """Stage-specific syntax for a one-action task, independent of its answer."""
    try:
        last = json.loads(messages[-1]["content"]) if len(messages) > 2 else None
    except ValueError:
        last = None
    schema = _ANSWER if isinstance(last, dict) and "tool_result" in last else _ACTION
    return {"type": "json_schema", "json_schema": {"name": "room_agent", "strict": True, "schema": schema}}


def scripted(task):
    """A contract check that reads oracle fields. Use a real model for evaluation."""
    args = {"room": task.room}
    if task.slot:
        args["slot"] = task.slot
    action = json.dumps({"tool": task.target, **args})
    answer = json.dumps({"answer": "booked" if task.slot else ROOMS[task.room]})

    def respond(messages):
        last = messages[-1]["content"]
        try:
            observation = json.loads(last)
        except ValueError:
            return action
        return answer if "tool_result" in observation else action

    return ScriptedLM([respond], repeat_last=True)


class LocalChat:
    """An OpenAI-compatible local server. Greedy identical requests share a reply."""

    def __init__(self, url: str, model: str, max_tokens: int, seed: int, output_mode: str = "schema"):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model
        self.max_tokens = max_tokens
        self.seed = seed
        self.output_mode = output_mode
        self.cache = {}

    def complete(self, messages: list[dict]) -> tuple[dict, bool]:
        payload = {
            "model": self.model, "messages": messages, "temperature": 0,
            "max_tokens": self.max_tokens, "seed": self.seed,
            "response_format": _room_response_format(messages) if self.output_mode == "schema" else JSON_OBJECT,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if body in self.cache:
            return self.cache[body], True
        request = Request(self.url, data=body, headers={"Content-Type": "application/json"})
        started = perf_counter()
        try:
            with urlopen(request, timeout=120) as reply:
                result = json.load(reply)
            choice = result["choices"][0]
            usage = result["usage"]
            record = {
                "reply": choice["message"]["content"] or "",
                "finish": choice["finish_reason"],
                "input_tokens": usage["prompt_tokens"],
                "output_tokens": usage["completion_tokens"],
                "seconds": round(perf_counter() - started, 6),
            }
        except HTTPError as exc:
            raise RuntimeError(f"Local model HTTP {exc.code}: {exc.read(500).decode(errors='replace')}") from exc
        except (URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            raise RuntimeError(f"Local chat completion failed: {exc}") from exc
        self.cache[body] = record
        return record, False


class DeepSeekChat:
    """Direct DeepSeek Chat Completions with no application-level retries."""

    def __init__(self, key: str, model: str, max_tokens: int, budget_usd: float):
        if model not in DEEPSEEK_PEAK_RATES:
            raise ValueError(f"DeepSeek model must be one of {', '.join(DEEPSEEK_PEAK_RATES)}.")
        self.key = key
        self.model = model
        self.max_tokens = max_tokens
        self.budget_usd = budget_usd
        self.estimated_spend = 0.0
        self.cache = {}

    def complete(self, messages: list[dict]) -> tuple[dict, bool]:
        body = json.dumps({
            "model": self.model, "messages": messages, "max_tokens": self.max_tokens,
            "temperature": 0, "thinking": {"type": "disabled"}, "response_format": JSON_OBJECT,
        }, ensure_ascii=False).encode("utf-8")
        if body in self.cache:
            return self.cache[body], True
        if self.estimated_spend >= self.budget_usd:
            raise RuntimeError("DeepSeek experiment's estimated spending limit reached.")

        request = Request(DEEPSEEK_URL, data=body, headers={"Content-Type": "application/json"})
        request.add_unredirected_header("Authorization", "Bearer " + self.key)
        started = perf_counter()
        try:
            with urlopen(request, timeout=60) as response:
                result = json.load(response)
            choice = result["choices"][0]
            usage = result["usage"]
            input_tokens, output_tokens = usage["prompt_tokens"], usage["completion_tokens"]
            cache_hit = usage.get("prompt_cache_hit_tokens", 0)
            uncached_rate, cached_rate, output_rate = DEEPSEEK_PEAK_RATES[self.model]
            cost = ((input_tokens - cache_hit) * uncached_rate + cache_hit * cached_rate
                    + output_tokens * output_rate) / 1_000_000
            record = {
                "reply": choice["message"]["content"] or "", "finish": choice["finish_reason"],
                "input_tokens": input_tokens, "output_tokens": output_tokens, "cost_usd": cost,
                "provider_cache_hit_tokens": cache_hit, "seconds": round(perf_counter() - started, 6),
                "api_model": result.get("model"), "system_fingerprint": result.get("system_fingerprint"),
            }
        except HTTPError as exc:
            detail = {
                401: "API key rejected", 402: "insufficient balance",
                429: "provider rate limit reached",
            }.get(exc.code, "request failed")
            raise RuntimeError(f"DeepSeek HTTP {exc.code}: {detail}.") from None
        except (URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError):
            raise RuntimeError("DeepSeek returned an unavailable or invalid chat completion.") from None
        self.estimated_spend += cost
        self.cache[body] = record
        return record, False


class ChatTrial:
    def __init__(self, chat: LocalChat | DeepSeekChat):
        self.chat = chat
        self.turns = []

    def __call__(self, messages):
        result, cached = self.chat.complete(messages)
        self.turns.append({**{k: v for k, v in result.items() if k != "reply"}, "cache_hit": cached})
        if result["finish"] == "length":
            raise OutputTruncated(
                result["reply"], model=self.chat.model, max_tokens=self.chat.max_tokens,
                output_tokens=result["output_tokens"],
            )
        return result["reply"]

    def usage(self):
        costs = [turn.get("cost_usd") for turn in self.turns]
        has_costs = bool(costs) and all(cost is not None for cost in costs)
        return {
            "input_tokens": sum(turn["input_tokens"] for turn in self.turns),
            "output_tokens": sum(turn["output_tokens"] for turn in self.turns),
            "cost_usd": sum(costs) if has_costs else None,
            "api_estimated_peak_usd": (
                sum(turn["cost_usd"] for turn in self.turns if not turn["cache_hit"]) if has_costs else None
            ),
            "model_seconds": sum(turn["seconds"] for turn in self.turns),
            "cached_calls": sum(turn["cache_hit"] for turn in self.turns),
            "turns": self.turns,
        }


def make_factory(backend: str, model: str, local_url: str, max_tokens: int, seed: int, *,
                 local_output: str = "schema", deepseek_budget_usd: float = 0.50):
    if backend == "scripted":
        return lambda task, tag: scripted(task)
    if backend == "local":
        chat = LocalChat(local_url, model, max_tokens, seed, local_output)
        return lambda task, tag: ChatTrial(chat)
    if backend == "deepseek":
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Set DEEPSEEK_API_KEY in the environment.")
        chat = DeepSeekChat(key, model, max_tokens, deepseek_budget_usd)
        return lambda task, tag: ChatTrial(chat)
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("Set OPENROUTER_API_KEY in the environment or .env.")
    # Use the starter's pricing, accounting, and completion code. Disable
    # SDK retries and optional-parameter fallbacks to match the model-call cap.
    from cs329z_hw1.llm import OPENROUTER_URL, _NO_EFFORT, _NO_TEMPERATURE

    client = OpenAI(base_url=OPENROUTER_URL, api_key=key, max_retries=0, timeout=60)
    _NO_TEMPERATURE.add(model)
    _NO_EFFORT.add(model)

    def openrouter(task, tag):
        lm = LM(model, tag=tag, cache=False, temperature=0, max_tokens=max_tokens)
        lm._client = client
        return lm

    return openrouter
