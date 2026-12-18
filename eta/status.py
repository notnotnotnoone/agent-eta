"""Short grounded status and reason labels derived strictly from past events."""
from eta.events import Event

_VERIFY_WORDS = ("test", "pytest", "vitest", "jest", "tsc", "typecheck", "build", "lint", "cargo", "make")
_EDIT_TOOLS = ("Edit", "Write", "NotebookEdit", "apply_patch", "edit", "write")
_READ_TOOLS = ("Read", "Grep", "Glob", "read", "grep", "glob", "list_dir", "find_by_name")
_WRAP_WORDS = ("all tests pass", "tests pass", "completed", "finished", "summary", "done", "fixed")


def _is_verify(event: Event) -> bool:
    blob = f"{event.name} {event.target} {event.text[:160]}".lower()
    return any(w in blob for w in _VERIFY_WORDS)


def diagnose(events: list[Event]) -> tuple[str, str]:
    """Return (status, short_reason) grounded strictly in events seen so far."""
    steps = [e for e in events if e.kind == "tool"]
    if not steps:
        return "starting", "scouting prompt, no tool calls yet"

    results = [e for e in events if e.kind == "result"]
    last = steps[-1]
    target = last.target or last.name.lower()
    edits = [s for s in steps if s.name in _EDIT_TOOLS]
    verifies = [s for s in steps if _is_verify(s)]

    # Check TodoWrite progress if present
    todo_note = ""
    for s in reversed(steps):
        if s.todos_total > 0:
            todo_note = f"{s.todos_done}/{s.todos_total} todos done, "
            if s.todos_done == s.todos_total:
                return "wrapping_up", f"all {s.todos_total} todos complete, finalizing"
            break

    # Check recent narration for wrap-up cues
    for e in reversed(events[-3:]):
        if e.kind == "text" and any(w in e.text.lower() for w in _WRAP_WORDS):
            return "wrapping_up", f"{todo_note}summarizing verified changes"

    if results and results[-1].error:
        if _is_verify(last):
            return "tests failing", f"{todo_note}debugging failed check ({target})"
        return "fixing errors", f"{todo_note}resolving tool error on {target}"

    if sum(e.error for e in results[-4:]) >= 2:
        return "fixing errors", f"{todo_note}working through recent failures"

    if _is_verify(last):
        return "verifying", f"{todo_note}running verification ({target})"

    if last.name in _EDIT_TOOLS:
        ran_verify_after = bool(verifies and steps.index(verifies[-1]) > steps.index(last))
        suffix = "checks pending" if not ran_verify_after else "updating after checks"
        return "editing", f"{todo_note}editing {target}, {suffix}"

    if last.name in _READ_TOOLS:
        return "reading", f"{todo_note}analyzing {target}"

    if last.name in ("Agent", "Task"):
        return "delegating", f"{todo_note}coordinating subagent work"

    if edits and not verifies:
        return "working", f"{todo_note}{len(edits)} edits made, verification pending"
    return "working", f"{todo_note}working on {target}"


def status_tag(events: list[Event]) -> str:
    return diagnose(events)[0]
