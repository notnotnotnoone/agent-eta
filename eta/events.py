"""Read coding-agent session logs (Claude Code, Codex, Antigravity, OpenCode) into Events."""
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

COMMAND_PREFIXES = ("<command-name>", "<command-message>", "<local-command", "Caveat:")
INPUT_CAP = 2000


@dataclass
class Event:
    t: float
    kind: str  # prompt | thinking | text | tool | result | subagent | interrupt | other
    name: str = ""
    text: str = ""
    error: bool = False
    final: bool = False
    context_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    harness: str = "claude_code"
    target: str = ""
    todos_done: int = -1
    todos_total: int = -1
    raw_chars: int = 0


def _time(value) -> float | None:
    if isinstance(value, (int, float)):
        return value / 1000.0 if value > 1e11 else float(value)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError):
        return None


def _as_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


def _short_path(raw: str) -> str:
    s = str(raw or "").strip().replace("\\", "/")
    if not s:
        return ""
    parts = [p for p in s.split("/") if p]
    return "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]


def _extract_tool_target(name: str, inp) -> tuple[str, int, int]:
    """Return (short_target, todos_done, todos_total) from a tool_use input."""
    if isinstance(inp, str):
        try:
            inp = json.loads(inp)
        except ValueError:
            return inp.strip().splitlines()[0][:60] if inp.strip() else "", -1, -1
    if not isinstance(inp, dict):
        return "", -1, -1
    low = {str(k).lower(): v for k, v in inp.items()}
    if name == "TodoWrite" and isinstance(low.get("todos"), list):
        todos = [t for t in low["todos"] if isinstance(t, dict)]
        done = sum(1 for t in todos if t.get("status") == "completed")
        return f"{done}/{len(todos)}", done, len(todos)
    for key in ("file_path", "path", "target_file", "targetfile", "notebook_path", "absolutepath"):
        if low.get(key):
            return _short_path(low[key]), -1, -1
    for key in ("command", "commandline", "cmd"):
        if low.get(key):
            cmd = str(low[key]).strip().splitlines()[0]
            return cmd[:50], -1, -1
    for key in ("pattern", "query", "url", "description"):
        if low.get(key):
            return str(low[key]).strip().splitlines()[0][:50], -1, -1
    return "", -1, -1


def _claude_user_events(t: float, row: dict, content) -> list[Event]:
    blocks = content if isinstance(content, list) else []
    results = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_result"]
    if results:
        out = []
        for b in results:
            txt = _as_text(b.get("content"))
            out.append(Event(t, "result", text=txt[:INPUT_CAP], error=bool(b.get("is_error")), raw_chars=len(txt)))
        return out
    said = _as_text(content).strip()
    origin = row.get("origin")
    human = not isinstance(origin, dict) or origin.get("kind") in (None, "human")
    if said.startswith("[Request interrupted"):
        return [Event(t, "interrupt")]
    if not said or not human or said.startswith(COMMAND_PREFIXES) or said.startswith("<task-notification>"):
        return [Event(t, "other")]
    return [Event(t, "prompt", text=said, raw_chars=len(said))]


def _claude_assistant_events(t: float, message: dict, content, seen_msg_out: dict[str, int]) -> list[Event]:
    usage = message.get("usage") or {}
    context = sum(int(usage.get(k) or 0) for k in
                  ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    raw_out = usage.get("output_tokens")
    msg_id = message.get("id")
    out_tok = 0
    if raw_out is not None:
        val = int(raw_out)
        if msg_id:
            prev = seen_msg_out.get(msg_id, 0)
            out_tok = max(0, val - prev)
            seen_msg_out[msg_id] = max(prev, val)
        else:
            out_tok = val

    model = str(message.get("model") or "")
    if model == "<synthetic>":
        model = ""
    stopped = message.get("stop_reason") in ("end_turn", "stop_sequence")
    blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
    events: list[Event] = []
    for block in blocks:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            txt = str(block.get("text", ""))
            events.append(Event(t, "text", text=txt[:INPUT_CAP], final=stopped,
                                context_tokens=context, model=model, raw_chars=len(txt)))
        elif kind == "thinking":
            txt = str(block.get("thinking", "") or block.get("text", ""))
            events.append(Event(t, "thinking", text=txt[:INPUT_CAP],
                                context_tokens=context, model=model, raw_chars=len(txt)))
        elif kind == "tool_use":
            name = str(block.get("name", ""))
            inp = block.get("input")
            target, td, tt = _extract_tool_target(name, inp)
            raw_inp = json.dumps(inp, ensure_ascii=False)
            events.append(Event(t, "tool", name=name, text=raw_inp[:INPUT_CAP],
                                context_tokens=context, model=model, target=target,
                                todos_done=td, todos_total=tt, raw_chars=len(raw_inp)))
        else:
            events.append(Event(t, "other", context_tokens=context, model=model))

    if events:
        if raw_out is None:
            est_chars = sum(e.raw_chars for e in events)
            out_tok = max(1, est_chars // 4) if est_chars else 0
        events[0].output_tokens = out_tok
    return events


def _parse_claude_rows(rows: list[dict]) -> list[Event]:
    events: list[Event] = []
    seen_msg_out: dict[str, int] = {}
    for row in rows:
        if row.get("isMeta"):
            continue
        t = _time(row.get("timestamp"))
        message = row.get("message")
        if t is None or not isinstance(message, dict):
            continue
        if row.get("isSidechain"):
            if row.get("type") == "assistant":
                usage = message.get("usage") or {}
                out_tok = int(usage.get("output_tokens") or 0)
                events.append(Event(t, "subagent", output_tokens=out_tok,
                                    model=str(message.get("model") or "")))
            continue
        if row.get("type") == "user":
            events += _claude_user_events(t, row, message.get("content"))
        elif row.get("type") == "assistant":
            events += _claude_assistant_events(t, message, message.get("content"), seen_msg_out)
    return events


def _parse_codex_rows(rows: list[dict]) -> list[Event]:
    events: list[Event] = []
    current_model = ""
    last_ctx = 0
    for row in rows:
        t = _time(row.get("timestamp"))
        if t is None:
            continue
        rtype = row.get("type")
        p = row.get("payload")
        if not isinstance(p, dict):
            continue
        if rtype == "turn_context" and p.get("model"):
            current_model = str(p["model"])
        elif rtype == "event_msg":
            pt = p.get("type")
            if pt == "user_message":
                txt = str(p.get("message") or "")
                if txt.strip():
                    events.append(Event(t, "prompt", text=txt, harness="codex", model=current_model, raw_chars=len(txt)))
            elif pt == "agent_reasoning":
                txt = str(p.get("text") or "")
                if txt.strip():
                    events.append(Event(t, "thinking", text=txt[:INPUT_CAP], harness="codex",
                                        model=current_model, context_tokens=last_ctx, raw_chars=len(txt)))
            elif pt == "agent_message":
                txt = str(p.get("message") or "")
                if txt.strip():
                    events.append(Event(t, "text", text=txt[:INPUT_CAP], harness="codex",
                                        model=current_model, context_tokens=last_ctx,
                                        output_tokens=max(1, len(txt) // 4), raw_chars=len(txt)))
            elif pt == "token_count":
                info = p.get("info") or {}
                last = info.get("last_token_usage") or {}
                ctx = int(last.get("input_tokens") or 0) + int(last.get("cached_input_tokens") or 0)
                if ctx:
                    last_ctx = ctx
            elif pt == "task_complete":
                txt = str(p.get("last_agent_message") or "")
                events.append(Event(t, "text", text=txt[:INPUT_CAP], final=True, harness="codex",
                                    model=current_model, context_tokens=last_ctx, raw_chars=len(txt)))
        elif rtype == "response_item":
            pt = p.get("type")
            if pt in ("function_call", "custom_tool_call"):
                name = str(p.get("name") or "tool")
                args = p.get("arguments") or p.get("input") or ""
                target, td, tt = _extract_tool_target(name, args)
                raw = str(args)
                events.append(Event(t, "tool", name=name, text=raw[:INPUT_CAP], harness="codex",
                                    model=current_model, context_tokens=last_ctx,
                                    output_tokens=max(1, len(raw) // 4), target=target,
                                    todos_done=td, todos_total=tt, raw_chars=len(raw)))
            elif pt in ("function_call_output", "custom_tool_call_output"):
                out = str(p.get("output") or "")
                is_err = "exit code: 1" in out.lower() or "error:" in out.lower()[:200]
                events.append(Event(t, "result", text=out[:INPUT_CAP], error=is_err,
                                    harness="codex", model=current_model, raw_chars=len(out)))
    return events


def _parse_antigravity_rows(rows: list[dict]) -> list[Event]:
    events: list[Event] = []
    for row in rows:
        t = _time(row.get("created_at") or row.get("timestamp"))
        if t is None:
            continue
        rtype = row.get("type")
        model = str(row.get("model") or "")
        ctx = int(row.get("input_tokens") or 0) + int(row.get("cache_read_tokens") or 0)
        out_tok = int(row.get("output_tokens") or 0)
        if rtype == "USER_INPUT":
            txt = str(row.get("content") or "").strip()
            if txt:
                events.append(Event(t, "prompt", text=txt, harness="antigravity", model=model, raw_chars=len(txt)))
        elif rtype == "PLANNER_RESPONSE":
            thinking = str(row.get("thinking") or "")
            content = str(row.get("content") or "")
            tool_calls = row.get("tool_calls") or []
            added: list[Event] = []
            if thinking:
                added.append(Event(t, "thinking", text=thinking[:INPUT_CAP], harness="antigravity",
                                   model=model, context_tokens=ctx, raw_chars=len(thinking)))
            for tc in tool_calls if isinstance(tool_calls, list) else []:
                if not isinstance(tc, dict):
                    continue
                name = str(tc.get("name") or tc.get("function", {}).get("name") or "tool")
                inp = tc.get("arguments") or tc.get("input") or {}
                target, td, tt = _extract_tool_target(name, inp)
                raw = json.dumps(inp, ensure_ascii=False) if isinstance(inp, dict) else str(inp)
                added.append(Event(t, "tool", name=name, text=raw[:INPUT_CAP], harness="antigravity",
                                   model=model, context_tokens=ctx, target=target,
                                   todos_done=td, todos_total=tt, raw_chars=len(raw)))
            if content or not tool_calls:
                added.append(Event(t, "text", text=content[:INPUT_CAP], final=(not tool_calls),
                                   harness="antigravity", model=model, context_tokens=ctx,
                                   raw_chars=len(content)))
            if added:
                added[0].output_tokens = out_tok or max(1, sum(e.raw_chars for e in added) // 4)
                events += added
    return events


def parse_rows(rows: list[dict]) -> list[Event]:
    """Auto-detect log format (Claude Code, Codex, Antigravity) from parsed JSON dicts."""
    valid = [r for r in rows if isinstance(r, dict)]
    for r in valid[:20]:
        if r.get("type") in ("session_meta", "turn_context", "response_item", "event_msg"):
            return _parse_codex_rows(valid)
        if r.get("type") in ("USER_INPUT", "PLANNER_RESPONSE", "SYSTEM_MESSAGE"):
            return _parse_antigravity_rows(valid)
    return _parse_claude_rows(valid)


def parse_session(path: Path) -> list[Event]:
    """Read a JSONL session file from Claude Code, Codex, or Antigravity."""
    rows: list[dict] = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # half-written last line of a live session
            if isinstance(row, dict):
                rows.append(row)
    return parse_rows(rows)


def parse_opencode_db(db_path: Path) -> dict[str, list[Event]]:
    """Read OpenCode sessions from SQLite (read-only) into {session_id: [Event, ...]}."""
    if not db_path.exists():
        return {}
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    parts_by_msg: dict[str, list[tuple[float, dict]]] = {}
    for msg_id, t_ms, raw in con.execute("SELECT message_id, time_created, data FROM part ORDER BY time_created"):
        try:
            d = json.loads(raw)
        except ValueError:
            continue
        parts_by_msg.setdefault(msg_id, []).append((float(t_ms) / 1000.0, d))

    sessions: dict[str, list[Event]] = {}
    for msg_id, ses_id, t_ms, raw in con.execute(
        "SELECT id, session_id, time_created, data FROM message ORDER BY time_created"
    ):
        try:
            m = json.loads(raw)
        except ValueError:
            continue
        t = float(t_ms) / 1000.0
        role = m.get("role")
        parts = parts_by_msg.get(msg_id, [])
        if role == "user":
            texts = [p.get("text", "") for _, p in parts if p.get("type") == "text"]
            said = " ".join(texts).strip()
            if said:
                sessions.setdefault(ses_id, []).append(
                    Event(t, "prompt", text=said, harness="opencode", raw_chars=len(said))
                )
        elif role == "assistant":
            model = str(m.get("modelID") or m.get("model") or "")
            toks = m.get("tokens") or {}
            cache = toks.get("cache") or {}
            ctx = int(toks.get("input") or 0) + int(cache.get("read") or 0) + int(cache.get("write") or 0)
            out_tok = int(toks.get("output") or 0) + int(toks.get("reasoning") or 0)
            stopped = m.get("finish") in ("stop", "end_turn")
            added: list[Event] = []
            for pt_s, p in parts:
                ptype = p.get("type")
                if ptype == "reasoning":
                    txt = str(p.get("text") or "")
                    added.append(Event(pt_s, "thinking", text=txt[:INPUT_CAP], harness="opencode",
                                       model=model, context_tokens=ctx, raw_chars=len(txt)))
                elif ptype == "text":
                    txt = str(p.get("text") or "")
                    added.append(Event(pt_s, "text", text=txt[:INPUT_CAP], final=stopped, harness="opencode",
                                       model=model, context_tokens=ctx, raw_chars=len(txt)))
                elif ptype == "tool":
                    name = str(p.get("tool") or "tool")
                    st = p.get("state") or {}
                    inp = st.get("input") or {}
                    target, td, tt = _extract_tool_target(name, inp)
                    raw_inp = json.dumps(inp, ensure_ascii=False)
                    added.append(Event(pt_s, "tool", name=name, text=raw_inp[:INPUT_CAP], harness="opencode",
                                       model=model, context_tokens=ctx, target=target,
                                       todos_done=td, todos_total=tt, raw_chars=len(raw_inp)))
                    if st.get("status") in ("completed", "error"):
                        out_txt = str(st.get("output") or st.get("error") or "")
                        added.append(Event(pt_s, "result", text=out_txt[:INPUT_CAP],
                                           error=(st.get("status") == "error"), harness="opencode",
                                           model=model, raw_chars=len(out_txt)))
            if added:
                added[0].output_tokens = out_tok or max(1, sum(e.raw_chars for e in added) // 4)
                sessions.setdefault(ses_id, []).extend(added)
    con.close()
    return sessions
