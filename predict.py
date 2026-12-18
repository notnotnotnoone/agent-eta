"""Estimate remaining tokens, steps, cost, and ETA seconds for a live coding-agent session.

One-shot:
  python predict.py path/to/session.jsonl [--mode lite|rwkv-0.4b|rwkv-1.5b]

Live watch (keeps model hot in RAM, emits JSON lines as session updates):
  python predict.py path/to/session.jsonl --watch [--interval 1.0]

Persistent stdin server (one path per line -> one JSON response per line):
  python predict.py --serve [--mode lite]
"""
import argparse
import json
import sys
import time
from pathlib import Path

from eta.aa import estimate_cost_usd, speed_comparison
from eta.events import parse_session
from eta.examples import Example, stats, summary
from eta.speeds import (
    eta_band,
    load_speed_priors,
    measure_live_rates,
    save_speed_priors,
    tokens_steps_to_seconds,
)
from eta.status import diagnose
from eta.turns import raw_turns, summarize_prev_turn

MODELS = Path(__file__).resolve().parent / "models"


def _resolve_rwkv_path(mode: str) -> Path:
    candidates = {
        "rwkv-0.4b": [MODELS / "rwkv-0.4b.pth", MODELS / "rwkv.pth"],
        "rwkv-1.5b": [MODELS / "rwkv-1.5b.pth", MODELS / "rwkv.pth"],
        "rwkv": [MODELS / "rwkv.pth", MODELS / "rwkv-1.5b.pth", MODELS / "rwkv-0.4b.pth"],
    }.get(mode, [MODELS / "rwkv.pth"])
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def load_model(mode: str, device: str = "cpu"):
    if mode.startswith("rwkv"):
        from rwkv_eta.model import RwkvModel
        return RwkvModel(_resolve_rwkv_path(mode), device=device)
    if not (MODELS / "lite.json").exists():
        raise FileNotFoundError("models/lite.json is missing; run: python scripts/train.py")
    from eta.lite import LiteModel
    return LiteModel.load(MODELS / "lite.json")


class SessionTracker:
    """Smooths jitter across consecutive updates and tracks ETA deltas for the UI."""

    def __init__(self):
        self.last_turn_key: str | None = None
        self.last_raw_s: float | None = None
        self.smooth_s: float | None = None

    def update(self, turn_key: str, raw_s: float, step_count: int) -> tuple[int, int]:
        if turn_key != self.last_turn_key:
            self.last_turn_key = turn_key
            self.last_raw_s = raw_s
            self.smooth_s = raw_s
            return round(raw_s), 0

        assert self.last_raw_s is not None and self.smooth_s is not None
        raw_jump = raw_s - self.last_raw_s
        # Large shift (new scope or verification pass): respond quickly and report delta
        if abs(raw_jump) >= 15.0:
            self.smooth_s = 0.7 * raw_s + 0.3 * self.smooth_s
            delta = round(raw_jump)
        else:
            self.smooth_s = 0.45 * raw_s + 0.55 * self.smooth_s
            delta = 0
        self.last_raw_s = raw_s
        return max(0, round(self.smooth_s)), delta


def _raw_predict(model, example: Example) -> dict:
    if hasattr(model, "predict_full"):
        return model.predict_full([example])[0]
    val = float(model.predict([example])[0])
    return {"tokens": val, "steps": 0.0, "status": example.status, "reason": example.reason}


def predict(path: Path, mode: str = "lite", model=None,
            tracker: SessionTracker | None = None, persist_speeds: bool = False) -> dict:
    turns = raw_turns(parse_session(path))
    if not turns:
        raise ValueError("no message from a person in this file")
    events = turns[-1]
    prev_summary = summarize_prev_turn(turns[-2]) if len(turns) >= 2 else ""
    st = stats(events)
    model_name = str(st.get("model", ""))
    repo_key = path.parent.name

    if any(e.final or e.kind == "interrupt" for e in events):
        if persist_speeds and st["tokens_so_far"] >= 150 and st["elapsed_s"] >= 2.0:
            obs_tok_s, obs_tool_s = measure_live_rates(events, model_name)
            save_speed_priors(model_name, repo_key, obs_tok_s, obs_tool_s)
        return {
            "eta_seconds": 0,
            "eta_range": [0, 0],
            "remaining_tokens": 0,
            "remaining_steps": 0,
            "est_cost_usd": 0.0,
            "status": "done",
            "reason": "turn complete",
            "delta_seconds": 0,
            "mode": mode,
        }

    model = model or load_model(mode)
    status, reason = diagnose(events)
    stage = "cold_start" if st["steps"] == 0 else "mid"
    example = Example(str(path), summary(events, prev_summary), st, 0.0, status, reason, stage=stage)
    pred = _raw_predict(model, example)

    rem_tokens = max(0.0, float(pred.get("tokens", 0.0)))
    rem_steps = max(0.0, float(pred.get("steps", 0.0)))
    prior_tok_s, prior_tool_s = load_speed_priors(model_name, repo_key) if persist_speeds else (None, None)
    gen_tok_s, tool_s = measure_live_rates(events, model_name, prior_tok_s, prior_tool_s)

    raw_eta_s = tokens_steps_to_seconds(rem_tokens, rem_steps, gen_tok_s, tool_s)
    turn_key = f"{path}:{events[0].t}"
    if tracker is not None:
        eta_s, delta_s = tracker.update(turn_key, raw_eta_s, int(st["steps"]))
    else:
        eta_s, delta_s = round(raw_eta_s), 0

    band = eta_band(
        raw_eta_s,
        rem_tokens,
        rem_steps,
        gen_tok_s,
        tool_s,
        low_tokens=pred.get("low_tokens"),
        high_tokens=pred.get("high_tokens"),
        stage=stage,
    )
    out = {
        "eta_seconds": eta_s,
        "eta_range": band,
        "remaining_tokens": round(rem_tokens),
        "remaining_steps": round(rem_steps),
        "est_cost_usd": estimate_cost_usd(rem_tokens, model_name),
        "status": str(pred.get("status") or status),
        "reason": str(pred.get("reason") or reason),
        "delta_seconds": delta_s,
        "live_tok_per_s": gen_tok_s,
        "live_tool_s": tool_s,
        "mode": mode,
    }
    cmp = speed_comparison(model_name, rem_tokens)
    if cmp:
        out["speed_note"] = cmp
    return out


def _run_watch(path: Path, mode: str, interval: float) -> None:
    model = load_model(mode)
    tracker = SessionTracker()
    last_mtime = -1.0
    last_size = -1
    while True:
        try:
            st = path.stat()
            if st.st_mtime != last_mtime or st.st_size != last_size:
                last_mtime, last_size = st.st_mtime, st.st_size
                res = predict(path, mode=mode, model=model, tracker=tracker, persist_speeds=True)
                print(json.dumps(res), flush=True)
        except KeyboardInterrupt:
            break
        except Exception as error:
            print(json.dumps({"error": str(error)}), flush=True)
        time.sleep(interval)


def _run_serve(mode: str) -> None:
    model = load_model(mode)
    tracker = SessionTracker()
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            res = predict(Path(raw), mode=mode, model=model, tracker=tracker, persist_speeds=True)
            print(json.dumps(res), flush=True)
        except Exception as error:
            print(json.dumps({"error": str(error)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", nargs="?", type=Path)
    parser.add_argument("--mode", choices=("lite", "rwkv", "rwkv-0.4b", "rwkv-1.5b"), default="lite")
    parser.add_argument("--watch", action="store_true", help="Watch a session file and stream JSON updates")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--serve", action="store_true", help="Read session paths from stdin and reply with JSON")
    args = parser.parse_args()
    try:
        if args.serve:
            _run_serve(args.mode)
        elif args.watch:
            if not args.session:
                sys.exit("error: --watch requires a session path")
            _run_watch(args.session, args.mode, args.interval)
        else:
            if not args.session:
                sys.exit("error: session path is required (or use --serve)")
            print(json.dumps(predict(args.session, args.mode)))
    except Exception as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
