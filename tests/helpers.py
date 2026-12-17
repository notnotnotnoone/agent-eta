import json
from datetime import datetime, timedelta, timezone

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _stamp(t):
    return (START + timedelta(seconds=t)).isoformat().replace("+00:00", "Z")


def user(t, text, **extra):
    return {"type": "user", "timestamp": _stamp(t), "message": {"role": "user", "content": text}, **extra}


def text(s):
    return {"type": "text", "text": s}


def tool(name, **inp):
    return {"type": "tool_use", "name": name, "input": inp}


def assistant(t, blocks, stop=None, usage=None):
    message = {"role": "assistant", "content": blocks, "stop_reason": stop}
    if usage:
        message["usage"] = usage
    return {"type": "assistant", "timestamp": _stamp(t), "message": message}


def result(t, error=False, output="ok"):
    block = {"type": "tool_result", "content": output, "is_error": error}
    return user(t, [block])


def write_session(tmp_path, lines):
    path = tmp_path / "session.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path
