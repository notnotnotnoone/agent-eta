"""Cut a session's events into turns: one human message and the work that answers it."""
from collections import Counter
from dataclasses import dataclass

from eta.events import Event


@dataclass
class Turn:
    session_id: str
    events: list[Event]
    prev_summary: str = ""


def raw_turns(events: list[Event]) -> list[list[Event]]:
    """Each prompt with everything up to the next prompt."""
    groups: list[list[Event]] = []
    for event in events:
        if event.kind == "prompt":
            groups.append([event])
        elif groups:
            groups[-1].append(event)
    return groups


def summarize_prev_turn(events: list[Event]) -> str:
    """Compact 1-line summary of a completed turn for follow-up context."""
    prompt = events[0].text.strip().splitlines()[0][:120]
    touched = []
    for e in events[1:]:
        if e.kind == "tool" and e.target and e.target not in touched:
            touched.append(e.target)
            if len(touched) >= 4:
                break
    tail = ""
    for e in reversed(events[1:]):
        if e.kind == "text" and e.text.strip():
            tail = e.text.strip().splitlines()[-1][:140]
            break
    parts = [f"asked '{prompt}'"]
    if touched:
        parts.append("touched " + ", ".join(touched))
    if tail:
        parts.append(f"ended '{tail}'")
    return "; ".join(parts)[:280]


def split_turns(events: list[Event], session_id: str, max_gap: float = 600,
                dropped: Counter | None = None) -> list[Turn]:
    dropped = Counter() if dropped is None else dropped
    turns: list[Turn] = []
    prev = ""
    for group in raw_turns(events):
        end = next((i for i, e in enumerate(group) if e.final), None)
        work = group if end is None else group[: end + 1]
        if any(e.kind == "interrupt" for e in work):
            dropped["interrupted"] += 1
        elif end is None:
            dropped["no end"] += 1
        elif any(b.t - a.t > max_gap for a, b in zip(work, work[1:])):
            dropped["long gap"] += 1
        elif work[-1].t - work[0].t < 1.0:
            dropped["zero length"] += 1
        else:
            turns.append(Turn(session_id, work, prev_summary=prev))
            prev = summarize_prev_turn(work)
    return turns
