from eta.events import Event
from eta.examples import Example, make_examples, split_by_session, summary
from eta.turns import Turn


def test_target_and_no_future():
    turn = Turn("s", [
        Event(0, "prompt", text="go"),
        Event(10, "tool", name="Read", target="foo.py", output_tokens=100),
        Event(30, "tool", name="SECRET_LATER", target="bar.py", output_tokens=250),
        Event(40, "text", final=True, output_tokens=50),
    ], prev_summary="asked 'init'; touched app.py")
    examples = make_examples(turn)
    assert [e.target for e in examples] == [400, 300, 50]
    assert [e.target_steps for e in examples] == [2, 1, 0]
    assert [e.target_s for e in examples] == [40, 30, 10]
    assert examples[0].stage == "cold_start"
    assert "PREV: asked 'init'" in examples[0].summary
    assert "SECRET_LATER" not in examples[1].summary


def test_point_count_is_limited():
    turn = Turn("s", [Event(0, "prompt")] + [Event(i, "tool", output_tokens=10) for i in range(1, 100)])
    examples = make_examples(turn)
    assert len(examples) == 10 and examples[0].target == 990


def test_summary_is_capped():
    events = [Event(0, "prompt", text="x" * 100_000)]
    events += [Event(i, "result", text="y" * 100_000) for i in range(1, 200)]
    assert len(summary(events)) < 6000


def test_narration_preserves_opening_plan():
    events = [
        Event(0, "prompt", text="refactor auth"),
        Event(1, "thinking", text="OPENING PLAN: touch auth.ts and run tests"),
        *[Event(i, "text", text=f"step note {i}") for i in range(2, 12)],
    ]
    out = summary(events)
    assert "OPENING PLAN" in out
    assert "step note 11" in out


def test_split_never_shares_a_session():
    examples = [Example(f"s{i % 20}", "", {}, 1.0) for i in range(200)]
    train, test = split_by_session(examples)
    assert train and test
    assert not {e.session_id for e in train} & {e.session_id for e in test}
