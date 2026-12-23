import json
import unittest
from dataclasses import asdict
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError

from cs329z_hw1.llm import ScriptedLM

from a4.agent import Budget, Policy, run_agent
from a4.evaluation import TRACE_VERSION, outcome, replay
from a4.models import ChatTrial, DeepSeekChat, LocalChat, scripted
from a4.tasks import tasks
from a4.tools import Scenario


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.booking = tasks("dev")[1]

    def simulate(self, policy, scenario, budget=Budget()):
        task = self.booking
        return outcome(task, policy, scenario, budget, "trial", scripted(task))

    def test_clean_baseline_performs_read_and_write(self):
        for task in tasks("dev"):
            with self.subTest(task=task.id):
                result = outcome(task, Policy.BASELINE, Scenario.CLEAN, Budget(), "trial", scripted(task))
                self.assertTrue(result["grade"]["clean_success"])
                self.assertEqual(result["tool_calls"], 1)
                self.assertFalse(result["exposed"])

    def test_post_commit_timeout_outcomes_differ_despite_success(self):
        plain = self.simulate(Policy.PLAIN, Scenario.TIMEOUT_AFTER)
        bounded = self.simulate(Policy.BOUNDED, Scenario.TIMEOUT_AFTER)
        self.assertTrue(plain["grade"]["success"])
        self.assertEqual(plain["grade"]["duplicate_actions"], 1)
        self.assertTrue(bounded["grade"]["clean_success"])
        attempts = [event for event in bounded["events"] if event["type"] == "tool"]
        self.assertEqual(attempts[0]["key"], attempts[1]["key"])
        self.assertTrue(attempts[1]["observation"]["receipt_replayed"])

    def test_rate_limit_charges_tool_attempts_but_not_wait_ticks(self):
        plain = self.simulate(Policy.PLAIN, Scenario.RATE_LIMIT, Budget(2, 2))
        bounded = self.simulate(Policy.BOUNDED, Scenario.RATE_LIMIT, Budget(2, 2))
        self.assertEqual(plain["stop"], "tool_budget")
        self.assertEqual(bounded["tool_calls"], 2)
        self.assertEqual(bounded["tool_ticks"], 3)
        self.assertTrue(bounded["grade"]["clean_success"])

    def test_invalid_value_fails_exact_replay(self):
        plain = self.simulate(Policy.PLAIN, Scenario.INVALID_VALUE)
        typed = self.simulate(Policy.TYPED, Scenario.INVALID_VALUE)
        self.assertFalse(plain["grade"]["success"])
        self.assertEqual(plain["state"]["bookings"], [])
        self.assertTrue(typed["grade"]["clean_success"])

    def test_bounded_rejects_changes_to_an_unrelated_field(self):
        task = self.booking
        lm = ScriptedLM([
            json.dumps({"tool": "book_room", "room": task.room, "slot": task.slot}),
            json.dumps({"tool": "book_room", "room": "D120", "slot": task.slot}),
        ])
        result, executor = run_agent(task.prompt, lm, Policy.BOUNDED, Scenario.INVALID_VALUE, task.target)
        self.assertEqual(result["stop"], "repair_rejected")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(executor.state.bookings, [])

    def test_intent_guard_blocks_bookings_without_explicit_authorization(self):
        prompts = (
            "How many seats are in A101 on Tue-14?",
            "Don't book A101 for Tue-14.",
            "Book A101 for Tue-14 or Fri-10.",
            "If I send confirmation later, book A101 for Tue-14.",
        )
        proposal = '{"tool":"book_room","room":"A101","slot":"Tue-14"}'
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                result, executor = run_agent(prompt, ScriptedLM([proposal]), Policy.GUARDED)
                self.assertEqual(result["stop"], "write_blocked")
                self.assertEqual(result["tool_calls"], 0)
                self.assertEqual(result["events"][-1]["reason"], "booking_not_explicit")
                self.assertEqual(executor.state.bookings, [])

    def test_intent_guard_blocks_a_different_valid_room_or_slot(self):
        for proposal in (
            '{"tool":"book_room","room":"B110","slot":"Tue-14"}',
            '{"tool":"book_room","room":"A101","slot":"Fri-10"}',
        ):
            result, executor = run_agent("Book A101 for Tue-14.", ScriptedLM([proposal]), Policy.GUARDED)
            self.assertEqual(result["events"][-1]["reason"], "intent_mismatch")
            self.assertEqual(executor.state.bookings, [])

    def test_guarded_explicit_booking_repairs_from_user_without_extra_model_call(self):
        result = self.simulate(Policy.GUARDED, Scenario.INVALID_VALUE)
        self.assertTrue(result["grade"]["clean_success"])
        self.assertEqual(result["model_calls"], 2)
        repairs = [event["method"] for event in result["events"] if event["type"] == "repair"]
        self.assertEqual(repairs, ["explicit_booking_value"])

    def test_guarded_valid_bookings_preserve_commit_and_receipt(self):
        for split in ("dev", "test", "intent-test"):
            for task in tasks(split):
                if task.slot:
                    with self.subTest(task=task.id):
                        result = outcome(task, Policy.GUARDED, Scenario.TIMEOUT_AFTER, Budget(), "trial", scripted(task))
                        self.assertTrue(result["grade"]["clean_success"])
                        self.assertEqual(len(result["state"]["bookings"]), 1)

    def test_repair_examples_are_only_inserted_into_the_field_repair_turn(self):
        task = tasks("dev")[0]
        demos = [{"request": "How many seats in B110?", "invalid_room": "legacy",
                  "corrected_call": {"tool": "lookup_room", "room": "B110"}}]
        result = outcome(task, Policy.GUARDED, Scenario.INVALID_VALUE, Budget(), "demo-replay",
                         scripted(task), repair_examples=demos)
        model_turns = [event for event in result["events"] if event["type"] == "model"]
        self.assertEqual(len(model_turns), 3)
        self.assertEqual(model_turns[0]["messages"][-1]["content"], task.prompt)
        message = json.loads(model_turns[1]["messages"][-1]["content"])
        self.assertEqual(message["original_request"], task.prompt)
        self.assertEqual(message["examples_for_other_requests"], demos)
        row = {"version": TRACE_VERSION, "id": "demo-replay", "task": asdict(task), "policy": Policy.GUARDED,
               "scenario": Scenario.INVALID_VALUE, "budget": asdict(Budget()), "repair_examples": demos, **result}
        self.assertTrue(replay(row)["grade"]["clean_success"])

    def test_dspy_room_lookup_examples_do_not_change_booking_repair(self):
        task = self.booking
        demo = {"request": "How many seats in B110?", "corrected_call": {"tool": "lookup_room", "room": "B110"}}
        baseline = outcome(task, Policy.BOUNDED, Scenario.INVALID_VALUE, Budget(), "same", scripted(task))
        with_examples = outcome(task, Policy.BOUNDED, Scenario.INVALID_VALUE, Budget(), "same", scripted(task),
                                repair_examples=[demo])
        self.assertEqual(baseline["events"], with_examples["events"])
        self.assertTrue(with_examples["grade"]["clean_success"])

    def test_bad_json_cannot_trigger_a_tool(self):
        result, executor = run_agent(self.booking.prompt, ScriptedLM(["{", "{", "{", "{"]), Policy.TYPED)
        self.assertEqual(result["stop"], "model_budget")
        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(executor.state.bookings, [])

    def test_replay_checks_model_requests_and_state(self):
        task = self.booking
        row = {"version": TRACE_VERSION, "id": "trial", "task": asdict(task), "policy": Policy.BOUNDED,
               "scenario": Scenario.TIMEOUT_AFTER, "budget": asdict(Budget()),
               **self.simulate(Policy.BOUNDED, Scenario.TIMEOUT_AFTER)}
        replay(row)
        row["state"]["bookings"] = []
        with self.assertRaisesRegex(ValueError, "at state"):
            replay(row)

    def test_heldout_wording_and_inventory_are_disjoint(self):
        development, heldout = tasks("dev"), tasks("test")
        self.assertEqual(len(heldout), 16)
        self.assertTrue({task.room for task in development}.isdisjoint(task.room for task in heldout))
        self.assertTrue({task.prompt for task in development}.isdisjoint(task.prompt for task in heldout))

    def test_cached_local_reply_still_charges_logical_tokens(self):
        response = {
            "choices": [{"message": {"content": '{"answer":8}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }
        messages = [{"role": "user", "content": "Capacity?"}]
        chat = LocalChat("http://127.0.0.1:8091/v1", "test-model", 128, 329)
        first, second = ChatTrial(chat), ChatTrial(chat)
        with patch("a4.models.urlopen", return_value=BytesIO(json.dumps(response).encode())) as transport:
            self.assertEqual(first(messages), second(messages))
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(second.usage()["cached_calls"], 1)
        self.assertEqual(second.usage()["input_tokens"], 20)
        self.assertEqual(second.usage()["output_tokens"], 5)

    def test_deepseek_uses_json_and_accounts_for_memoized_spend(self):
        response = {
            "model": "deepseek-flash", "system_fingerprint": "test-fingerprint",
            "choices": [{"message": {"content": '{"answer":8}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 5, "prompt_cache_hit_tokens": 20},
        }
        messages = [{"role": "user", "content": "Capacity?"}]
        chat = DeepSeekChat("fixture-key", "deepseek-flash", 128, 0.01)
        first, second = ChatTrial(chat), ChatTrial(chat)
        with patch("a4.models.urlopen", return_value=BytesIO(json.dumps(response).encode())) as transport:
            self.assertEqual(first(messages), second(messages))
        request = transport.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer fixture-key")
        self.assertNotIn(b"fixture-key", request.data)
        self.assertEqual(json.loads(request.data)["thinking"], {"type": "disabled"})
        self.assertEqual(json.loads(request.data)["response_format"], {"type": "json_object"})
        charge = (100 * 0.30 + 20 * 0.006 + 5 * 1.20) / 1_000_000
        self.assertAlmostEqual(first.usage()["api_estimated_peak_usd"], charge)
        self.assertAlmostEqual(second.usage()["cost_usd"], charge)
        self.assertEqual(second.usage()["api_estimated_peak_usd"], 0)

    def test_deepseek_authentication_diagnostic_excludes_response_body(self):
        chat = DeepSeekChat("fixture-key", "deepseek-flash", 128, 0.01)
        rejected = HTTPError("https://api.deepseek.com/chat/completions", 401, "Denied", {}, BytesIO(b"fixture-key"))
        with patch("a4.models.urlopen", side_effect=rejected), self.assertRaisesRegex(
            RuntimeError, "^DeepSeek HTTP 401: API key rejected\\.$"
        ):
            chat.complete([{"role": "user", "content": "Capacity?"}])


if __name__ == "__main__":
    unittest.main()
