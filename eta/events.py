"""Read a Claude Code session file into a flat list of events."""
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

COMMAND_PREFIXES = ("<command-name>", "<command-message>", "<local-command", "Caveat:")
INPUT_CAP = 2000


@dataclass
class Event:
    t: float
    kind: str  # prompt | text | tool | result | interrupt | other
    name: str = ""
    text: str = ""
    error: bool = False
    final: bool = False
    context_tokens: int = 0


def _time(value):
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError):
        return None


def _as_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


def _user_events(t, row, content):
    blocks = content if isinstance(content, list) else []
    results = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_result"]
    if results:
        return [Event(t, "result", text=_as_text(b.get("content"))[:INPUT_CAP],
                      error=bool(b.get("is_error"))) for b in results]
    said = _as_text(content).strip()
    origin = row.get("origin")
    human = not isinstance(origin, dict) or origin.get("kind") in (None, "human")
    if said.startswith("[Request interrupted"):
        return [Event(t, "interrupt")]
    if not said or not human or said.startswith(COMMAND_PREFIXES) or said.startswith("<task-notification>"):
        return [Event(t, "other")]
    return [Event(t, "prompt", text=said)]


def _assistant_events(t, message, content):
    usage = message.get("usage") or {}
    context = sum(int(usage.get(k) or 0) for k in
                  ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    stopped = message.get("stop_reason") in ("end_turn", "stop_sequence")
    events = []
    for block in content if isinstance(content, list) else [{"type": "text", "text": content}]:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            events.append(Event(t, "text", text=str(block.get("text", ""))[:INPUT_CAP],
                                final=stopped, context_tokens=context))
        elif kind == "tool_use":
            events.append(Event(t, "tool", name=str(block.get("name", "")),
                                text=json.dumps(block.get("input"), ensure_ascii=False)[:INPUT_CAP],
                                context_tokens=context))
        else:
            events.append(Event(t, "other", context_tokens=context))
    return events


def parse_session(path: Path) -> list[Event]:
    events = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # half-written last line of a live session
            if not isinstance(row, dict) or row.get("isSidechain") or row.get("isMeta"):
                continue
            message = row.get("message")
            t = _time(row.get("timestamp"))
            if t is None or not isinstance(message, dict):
                continue
            if row.get("type") == "user":
                events += _user_events(t, row, message.get("content"))
            elif row.get("type") == "assistant":
                events += _assistant_events(t, message, message.get("content"))
    return events
