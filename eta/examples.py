"""Turn a point partway through a turn into model inputs, stats, and targets."""
import hashlib
import json
import re
from dataclasses import asdict, dataclass

from eta.aa import aa_stats
from eta.events import Event
from eta.status import diagnose
from eta.turns import Turn

PROMPT_CAP = 1200
STEP_LINES = 36
NARRATION_SNIPPETS = 6
NARRATION_CAP = 220
ERROR_TAIL_CAP = 260
MAX_ANALYZED_FILES = 12
_FILE_TOOLS = ("Read", "Edit", "Write", "NotebookEdit", "Grep", "Glob", "apply_patch", "read", "edit", "write", "grep", "glob")
_SYSTEM_REMINDER_RE = re.compile(r"<system-reminder>.*?</system-reminder>\s*", re.DOTALL)


@dataclass
class Example:
    session_id: str
    summary: str
    stats: dict
    target: float  # remaining output tokens (primary Option 2 target)
    status: str = "working"
    reason: str = "working"
    target_steps: float = 0.0
    target_s: float = 0.0
    stage: str = "mid"


def _session_model_and_harness(events: list[Event]) -> tuple[str, str]:
    harness = next((e.harness for e in events if e.harness), "claude_code")
    model = ""
    for e in reversed(events):
        if e.model:
            model = e.model
            break
    return model, harness


def _analyzed_files(events: list[Event]) -> list[str]:
    seen: list[str] = []
    for e in events:
        if e.kind == "tool" and e.name in _FILE_TOOLS and e.target and ("." in e.target or "/" in e.target):
            if e.target not in seen:
                seen.append(e.target)
    return seen


def stats(events: list[Event]) -> dict:
    model, harness = _session_model_and_harness(events)
    aa = aa_stats(model)
    todos_done, todos_total = 0, 0
    for e in reversed(events):
        if e.todos_total > 0:
            todos_done, todos_total = e.todos_done, e.todos_total
            break
    files = _analyzed_files(events)
    tokens_so_far = sum(e.output_tokens for e in events)
    narration_chars = sum(len(e.text) for e in events if e.kind in ("text", "thinking"))
    return {
        "elapsed_s": max(0.0, events[-1].t - events[0].t),
        "steps": sum(e.kind == "tool" for e in events),
        "errors": sum(e.error for e in events),
        "context_tokens": max((e.context_tokens for e in events), default=0),
        "tokens_so_far": tokens_so_far,
        "subagent_steps": sum(e.kind == "subagent" for e in events),
        "todos_done": todos_done,
        "todos_left": max(0, todos_total - todos_done),
        "analyzed_files": len(files),
        "prompt_chars": len(events[0].text),
        "narration_chars": narration_chars,
        "model": model or "unknown",
        "harness": harness,
        **aa,
    }


def _step_receipts(events: list[Event]) -> list[str]:
    """Build compact 1-line receipts per tool call, keeping error tails only on FAIL."""
    receipts: list[list[str]] = []
    open_calls: list[int] = []
    for e in events:
        if e.kind == "tool":
            open_calls.append(len(receipts))
            label = f"{e.name[:24]} {e.target[:40]}".strip()
            receipts.append([label, "..."])
        elif e.kind == "result" and open_calls:
            idx = open_calls.pop(0)
            if e.error:
                tail = " ".join(e.text[-ERROR_TAIL_CAP:].split())
                receipts[idx][1] = f"FAIL ({tail})" if tail else "FAIL"
            else:
                receipts[idx][1] = "ok"
    return [f"{label} -> {outcome}" for label, outcome in receipts]


def _narration_arc(events: list[Event]) -> list[str]:
    """Keep the opening plan plus the most recent narration/thinking snippets."""
    notes = []
    for e in events[1:]:
        if e.kind in ("thinking", "text") and e.text.strip():
            prefix = "THINK" if e.kind == "thinking" else "SAY"
            snippet = " ".join(e.text.strip().split())
            if len(snippet) > NARRATION_CAP:
                snippet = snippet[:NARRATION_CAP] + "..."
            notes.append(f"[{prefix}] {snippet}")
    if len(notes) <= NARRATION_SNIPPETS:
        return notes
    # Always preserve the opening plan/thought, plus the most recent notes
    return [notes[0], *notes[-(NARRATION_SNIPPETS - 1):]]


def summary(events: list[Event], prev_summary: str = "") -> str:
    s = stats(events)
    files = _analyzed_files(events)[-MAX_ANALYZED_FILES:]
    receipts = _step_receipts(events)[-STEP_LINES:]
    narration = _narration_arc(events)

    lines = [
        f"[model={s['model']} harness={s['harness']} aa_intel={s['aa_intel']:.0f} "
        f"aa_coding={s['aa_coding']:.0f} aa_tok={s['aa_tok_per_task']:.1f}k]",
    ]
    if prev_summary:
        lines.append(f"PREV: {prev_summary}")
    clean_prompt = _SYSTEM_REMINDER_RE.sub("", events[0].text).strip()
    lines.append(f"USER: {clean_prompt[:PROMPT_CAP]}")
    if files:
        lines.append("ANALYZED: " + ", ".join(files))
    if narration:
        lines.append("NARRATION:")
        lines.extend(narration)
    if receipts:
        lines.append("STEPS: " + " | ".join(receipts))
    lines.append(
        f"[elapsed={s['elapsed_s']:.0f}s steps={s['steps']} tok_so_far={s['tokens_so_far']} "
        f"ctx={s['context_tokens']} errors={s['errors']} subagents={s['subagent_steps']} "
        f"todos={s['todos_done']}/{s['todos_done'] + s['todos_left']}]"
    )
    return "\n".join(lines)


def _stage(idx: int, total: int) -> str:
    if idx == 0:
        return "cold_start"
    frac = idx / max(1, total - 1)
    if frac < 0.35:
        return "early"
    if frac < 0.72:
        return "mid"
    return "late"


def _sample_indices(events: list[Event], max_points: int) -> list[int]:
    """Always include Turn 0 + key inflection points (first edit, errors), evenly filled."""
    n = len(events)
    usable = [i for i in range(n - 1) if events[-1].t > events[i].t or sum(e.output_tokens for e in events[i + 1:]) > 0]
    if not usable:
        return []
    if len(usable) <= max_points:
        return usable

    chosen = {usable[0]}  # cold start
    # First edit / write and error events as inflection points
    for i in usable:
        if events[i].kind == "tool" and events[i].name in ("Edit", "Write", "apply_patch"):
            chosen.add(i)
            break
    for i in usable:
        if events[i].error:
            chosen.add(i)
            if len(chosen) >= max_points // 2:
                break

    step = (len(usable) - 1) / (max_points - 1)
    for k in range(max_points):
        if len(chosen) >= max_points:
            break
        chosen.add(usable[round(k * step)])
    return sorted(chosen)[:max_points]


def make_examples(turn: Turn, max_points: int = 10) -> list[Example]:
    events = turn.events
    usable = _sample_indices(events, max_points)
    total_events = len(events)
    out: list[Example] = []
    for i in usable:
        seen = events[: i + 1]
        future = events[i + 1:]
        rem_tokens = float(sum(e.output_tokens for e in future))
        rem_steps = float(sum(1 for e in future if e.kind == "tool"))
        rem_s = max(0.0, events[-1].t - events[i].t)
        status, reason = diagnose(seen)
        out.append(Example(
            session_id=turn.session_id,
            summary=summary(seen, turn.prev_summary),
            stats=stats(seen),
            target=rem_tokens,
            status=status,
            reason=reason,
            target_steps=rem_steps,
            target_s=rem_s,
            stage=_stage(i, total_events),
        ))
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
