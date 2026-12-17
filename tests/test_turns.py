import pytest

from eta.events import parse_session
from eta.turns import split_turns
from tests.helpers import assistant, result, text, tool, user, write_session


def turns(tmp_path, lines):
    return split_turns(parse_session(write_session(tmp_path, lines)), "s")


def length(turn):
    return turn.events[-1].t - turn.events[0].t


def test_one_turn(tmp_path):
    [turn] = turns(tmp_path, [user(0, "fix it"), assistant(5, [tool("Read")]), result(6),
                              assistant(20, [text("done")], stop="end_turn")])
    assert turn.events[0].kind == "prompt" and length(turn) == 20


@pytest.mark.parametrize("lines", [
    [user(0, "a"), assistant(5, [tool("Read")])],
    [user(0, "a"), assistant(700, [text("x")], stop="end_turn")],
    [user(0, "a"), assistant(3, [tool("Bash")]), user(4, "[Request interrupted by user]")],
])
def test_bad_turns_dropped(tmp_path, lines):
    assert turns(tmp_path, lines) == []


def test_next_message_does_not_count(tmp_path):
    lines = [user(0, "a"), assistant(10, [text("x")], stop="end_turn"),
             user(5000, "b"), assistant(5010, [text("y")], stop="end_turn")]
    assert [length(t) for t in turns(tmp_path, lines)] == [10, 10]


def test_background_notice_after_the_end_is_ignored(tmp_path):
    lines = [user(0, "a"), assistant(10, [text("x")], stop="end_turn"),
             user(300, "done", origin={"kind": "task-notification"}),
             assistant(310, [text("y")], stop="end_turn")]
    assert [length(t) for t in turns(tmp_path, lines)] == [10]


def test_junk_lines_skipped(tmp_path):
    path = write_session(tmp_path, [user(0, "a")])
    path.write_text(path.read_text() + '{"type":"last-prompt"}\n[1]\n{"type":"assist')
    assert [e.kind for e in parse_session(path)] == ["prompt"]


def test_commands_and_sidechains_are_not_prompts(tmp_path):
    lines = [user(0, "<command-name>/clear</command-name>"), user(1, "sub", isSidechain=True),
             user(2, "meta", isMeta=True)]
    events = parse_session(write_session(tmp_path, lines))
    assert [e.kind for e in events] == ["other"]
