import json

from eta.aa import aa_stats, estimate_cost_usd
from eta.events import Event, parse_rows
from eta.examples import Example
from eta.speeds import measure_live_rates, tokens_steps_to_seconds
from eta.status import diagnose, status_tag
from rwkv_eta.model import PROMPT, parse_answer
from rwkv_eta.prepare import round_tokens, row


def test_parse_answer():
    assert parse_answer('{"status":"editing","reason":"updating auth.ts","tokens":1400,"steps":4}') == {
        "status": "editing", "reason": "updating auth.ts", "tokens": 1400.0, "steps": 4.0
    }
    assert parse_answer('{"status":"fixing","reason":"test fail","tokens":900,"steps":3')["tokens"] == 900.0
    assert parse_answer("tests failing | 165\n")["tokens"] == 165.0
    assert parse_answer("banana") is None


def test_status_and_reason():
    assert status_tag([Event(0, "prompt")]) == "starting"
    st, reason = diagnose([Event(0, "prompt"), Event(1, "tool", name="Edit", target="auth.ts")])
    assert st == "editing" and "auth.ts" in reason


def test_training_row_puts_json_in_response():
    example = Example("s", "SUMMARY", {}, 1412.0, "reading", "analyzing app.py", target_steps=3.2)
    built = row(example)
    assert built["query"] == "SUMMARY"
    assert json.loads(built["response"]) == {
        "status": "reading", "reason": "analyzing app.py", "tokens": 1400, "steps": 3
    }
    assert round_tokens(2430) == 2400
    assert "{instruction}" in PROMPT


def test_aa_lookup_and_live_rates():
    known = aa_stats("claude-fable-5.2")
    unseen = aa_stats("brand-new-model-9000")
    assert known["aa_intel"] > unseen["aa_intel"]
    assert estimate_cost_usd(1_000_000, "claude-fable-5.2") == 25.0

    events = [
        Event(0.0, "prompt", text="fix"),
        Event(2.0, "tool", name="Bash", output_tokens=200),
        Event(12.0, "result"),  # 10s tool wait
        Event(14.0, "text", output_tokens=200),
    ]
    tok_s, tool_s = measure_live_rates(events, "claude-fable-5.2")
    assert tok_s > 0 and tool_s > 2.5
    assert tokens_steps_to_seconds(400, 2, tok_s, tool_s) > 0


def test_codex_and_antigravity_parsers():
    codex_events = parse_rows([
        {"type": "turn_context", "timestamp": "2026-11-19T09:51:57Z", "payload": {"model": "gpt-6"}},
        {"type": "event_msg", "timestamp": "2026-11-19T09:51:58Z", "payload": {"type": "user_message", "message": "hi"}},
        {"type": "response_item", "timestamp": "2026-11-19T09:52:00Z", "payload": {"type": "function_call", "name": "shell", "arguments": "{\"command\":\"pytest\"}"}},
        {"type": "event_msg", "timestamp": "2026-11-19T09:52:05Z", "payload": {"type": "task_complete", "last_agent_message": "done"}},
    ])
    assert [e.kind for e in codex_events] == ["prompt", "tool", "text"]
    assert codex_events[-1].final and codex_events[-1].model == "gpt-6"

    ag_events = parse_rows([
        {"type": "USER_INPUT", "created_at": "2026-12-01T00:00:00Z", "content": "fix bug"},
        {"type": "PLANNER_RESPONSE", "created_at": "2026-12-01T00:00:04Z", "model": "gemini-4", "thinking": "checking", "content": "done", "output_tokens": 120},
    ])
    assert [e.kind for e in ag_events] == ["prompt", "thinking", "text"]
    assert ag_events[1].output_tokens == 120 and ag_events[2].final
