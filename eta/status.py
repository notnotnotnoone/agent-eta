"""A short label for what the agent is doing, from simple rules."""


def status_tag(events) -> str:
    steps = [e for e in events if e.kind == "tool"]
    if not steps:
        return "starting"
    results = [e for e in events if e.kind == "result"]
    last = steps[-1]
    if results and results[-1].error and "test" in last.text.lower():
        return "tests failing"
    if sum(e.error for e in results[-4:]) >= 2:
        return "fixing errors"
    if last.name in ("Edit", "Write", "NotebookEdit"):
        return "editing"
    if last.name in ("Read", "Grep", "Glob"):
        return "reading"
    return "working"
