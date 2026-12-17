from eta.events import Event
from eta.status import status_tag
from rwkv_eta.model import PROMPT, parse_answer
from rwkv_eta.prepare import row
from eta.examples import Example


def test_parse_answer():
    assert parse_answer("tests failing | 165\n") == 165
    assert parse_answer(" editing | 7\nmore text 99") == 7
    assert parse_answer("banana") is None


def test_status():
    assert status_tag([Event(0, "prompt")]) == "starting"
    assert status_tag([Event(0, "prompt"), Event(1, "tool", name="Edit")]) == "editing"


def test_training_row_puts_only_the_answer_in_response():
    example = Example("s", "SUMMARY", {}, 41.6, "reading")
    assert row(example) == {"query": "SUMMARY", "response": "reading | 42"}
    assert "{instruction}" in PROMPT
