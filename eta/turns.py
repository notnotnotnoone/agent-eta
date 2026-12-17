"""Cut a session's events into turns: one human message and the work that answers it."""
from collections import Counter
from dataclasses import dataclass

from eta.events import Event


@dataclass
class Turn:
    session_id: str
    events: list[Event]


def raw_turns(events):
    """Each prompt with everything up to the next prompt."""
    groups = []
    for event in events:
        if event.kind == "prompt":
            groups.append([event])
        elif groups:
            groups[-1].append(event)
    return groups


def split_turns(events: list[Event], session_id: str, max_gap: float = 600,
                dropped: Counter | None = None) -> list[Turn]:
    dropped = Counter() if dropped is None else dropped
    turns = []
    for group in raw_turns(events):
        end = next((i for i, e in enumerate(group) if e.final), None)
        work = group if end is None else group[: end + 1]
        if any(e.kind == "interrupt" for e in work):
            dropped["interrupted"] += 1
        elif end is None:
            dropped["no end"] += 1
        elif any(b.t - a.t > max_gap for a, b in zip(work, work[1:])):
            dropped["long gap"] += 1
        elif work[-1].t <= work[0].t:
            dropped["zero length"] += 1
        else:
            turns.append(Turn(session_id, work))
    return turns
