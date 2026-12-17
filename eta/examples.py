"""Turn a point partway through a turn into what a model may see, and the answer."""
import hashlib
import json
from dataclasses import asdict, dataclass

from eta.events import Event
from eta.status import status_tag
from eta.turns import Turn

PROMPT_CAP = 600
STEP_LINES = 40
RECENT_EVENTS = 3
RECENT_CAP = 800


@dataclass
class Example:
    session_id: str
    summary: str
    stats: dict
    target: float
    status: str = "working"


def stats(events: list[Event]) -> dict:
    return {
        "elapsed_s": events[-1].t - events[0].t,
        "steps": sum(e.kind == "tool" for e in events),
        "errors": sum(e.error for e in events),
        "context_tokens": max(e.context_tokens for e in events),
    }


def _steps(events):
    steps = []
    open_calls = []
    for event in events:
        if event.kind == "tool":
            open_calls.append(len(steps))
            steps.append([event.name[:60], "..."])
        elif event.kind == "result" and open_calls:
            steps[open_calls.pop(0)][1] = "FAIL" if event.error else "ok"
    return [f"{name} {outcome}" for name, outcome in steps]


def summary(events: list[Event]) -> str:
    s = stats(events)
    recent = [f"[{e.kind}{' FAIL' if e.error else ''}] {e.name[:60]} {e.text[:RECENT_CAP]}"
              for e in events[1:][-RECENT_EVENTS:]]
    return "\n".join([
        f"[elapsed={s['elapsed_s']:.0f}s steps={s['steps']} errors={s['errors']} ctx={s['context_tokens']}]",
        f"USER: {events[0].text[:PROMPT_CAP]}",
        "STEPS: " + " | ".join(_steps(events)[-STEP_LINES:]),
        "NOW:",
        *recent,
    ])


def make_examples(turn: Turn, max_points: int = 10) -> list[Example]:
    events = turn.events
    end = events[-1].t
    usable = [i for i in range(len(events) - 1) if end - events[i].t > 0]
    if len(usable) > max_points:
        step = (len(usable) - 1) / (max_points - 1)
        usable = [usable[round(k * step)] for k in range(max_points)]
    out = []
    for i in usable:
        seen = events[: i + 1]
        out.append(Example(turn.session_id, summary(seen), stats(seen), end - events[i].t, status_tag(seen)))
    return out


def split_by_session(examples: list[Example], test_frac: float = 0.2):
    ids = sorted({e.session_id for e in examples},
                 key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    held_out = set(ids[: max(1, round(len(ids) * test_frac))])
    return ([e for e in examples if e.session_id not in held_out],
            [e for e in examples if e.session_id in held_out])


def save(examples: list[Example], path) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(asdict(example)) + "\n")


def load(path) -> list[Example]:
    with open(path, encoding="utf-8") as handle:
        return [Example(**json.loads(line)) for line in handle]
