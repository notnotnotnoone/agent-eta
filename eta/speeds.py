"""Convert predicted remaining tokens and steps into ETA seconds using live session rates."""
import json
from pathlib import Path

from eta.aa import get_profile
from eta.events import Event

DEFAULT_TOOL_WAIT_S = 2.5
MAX_TOOL_GAP_S = 300.0
DEFAULT_SPEEDS_PATH = Path.home() / ".agent-eta" / "speeds.json"

_STAGE_SPREAD = {
    "cold_start": (0.50, 1.85),
    "early": (0.65, 1.55),
    "mid": (0.75, 1.35),
    "late": (0.85, 1.20),
}


def measure_live_rates(events: list[Event], model: str = "",
                       prior_tok_s: float | None = None,
                       prior_tool_s: float | None = None) -> tuple[float, float]:
    """Return (gen_tok_per_s, tool_wait_s_per_step) without double-counting tool time."""
    profile_tok_s = prior_tok_s or get_profile(model).tok_per_s_prior
    tool_prior = prior_tool_s or DEFAULT_TOOL_WAIT_S

    open_tools: list[float] = []
    tool_waits: list[float] = []
    for e in events:
        if e.kind == "tool":
            open_tools.append(e.t)
        elif e.kind == "result" and open_tools:
            dt = e.t - open_tools.pop(0)
            if 0.0 <= dt <= MAX_TOOL_GAP_S:
                tool_waits.append(dt)

    total_elapsed = max(0.0, events[-1].t - events[0].t) if events else 0.0
    total_tool_wait = sum(tool_waits)
    gen_elapsed = max(0.5, total_elapsed - total_tool_wait)
    tokens_so_far = sum(e.output_tokens for e in events)

    if tokens_so_far >= 120 and gen_elapsed >= 1.5:
        obs_tok_s = max(5.0, min(500.0, tokens_so_far / gen_elapsed))
        weight = min(1.0, tokens_so_far / 1200.0)
        gen_tok_s = weight * obs_tok_s + (1.0 - weight) * profile_tok_s
    else:
        gen_tok_s = profile_tok_s

    if tool_waits:
        obs_tool_s = max(0.2, min(60.0, total_tool_wait / len(tool_waits)))
        w = min(1.0, len(tool_waits) / 4.0)
        tool_s = w * obs_tool_s + (1.0 - w) * tool_prior
    else:
        tool_s = tool_prior

    return round(gen_tok_s, 1), round(tool_s, 2)


def tokens_steps_to_seconds(rem_tokens: float, rem_steps: float,
                            gen_tok_s: float, tool_s_per_step: float) -> float:
    tok_time = max(0.0, rem_tokens) / max(gen_tok_s, 1.0)
    step_time = max(0.0, rem_steps) * max(tool_s_per_step, 0.0)
    return max(0.0, tok_time + step_time)


def eta_band(eta_seconds: float, rem_tokens: float, rem_steps: float,
             gen_tok_s: float, tool_s_per_step: float,
             low_tokens: float | None = None, high_tokens: float | None = None,
             stage: str = "mid") -> list[int]:
    """Return [low_s, high_s] uncertainty range around eta_seconds."""
    if low_tokens is not None and high_tokens is not None:
        lo = tokens_steps_to_seconds(low_tokens, rem_steps * 0.7, gen_tok_s, tool_s_per_step)
        hi = tokens_steps_to_seconds(high_tokens, rem_steps * 1.3, gen_tok_s, tool_s_per_step)
    else:
        lo_mult, hi_mult = _STAGE_SPREAD.get(stage, (0.75, 1.35))
        lo = eta_seconds * lo_mult
        hi = eta_seconds * hi_mult
    lo_i = max(0, min(round(eta_seconds), round(lo)))
    hi_i = max(round(eta_seconds), round(hi))
    return [lo_i, hi_i]


def load_speed_priors(model: str, workspace: str = "", path: Path = DEFAULT_SPEEDS_PATH) -> tuple[float | None, float | None]:
    if not path.exists():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None, None
    tok_s = data.get("models", {}).get(model)
    tool_s = data.get("repos", {}).get(workspace) if workspace else None
    return tok_s, tool_s


def save_speed_priors(model: str, workspace: str, obs_tok_s: float, obs_tool_s: float,
                      path: Path = DEFAULT_SPEEDS_PATH) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (ValueError, OSError):
        data = {}
    models = data.setdefault("models", {})
    repos = data.setdefault("repos", {})
    if model:
        prev = models.get(model)
        models[model] = round(0.7 * prev + 0.3 * obs_tok_s, 1) if prev else round(obs_tok_s, 1)
    if workspace:
        prev_r = repos.get(workspace)
        repos[workspace] = round(0.7 * prev_r + 0.3 * obs_tool_s, 2) if prev_r else round(obs_tool_s, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
