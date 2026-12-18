"""Evaluation metrics across tokens, steps, seconds, and turn stages."""
import statistics


def metrics(true: list, pred: list) -> dict:
    errors = [abs(float(p) - float(t)) for t, p in zip(true, pred, strict=True)]
    return {"mae_s": statistics.fmean(errors), "median_err_s": statistics.median(errors)}


def _pair_err(true: list[float], pred: list[float]) -> tuple[float, float]:
    errs = [abs(float(p) - float(t)) for t, p in zip(true, pred, strict=True)]
    return (statistics.fmean(errs), statistics.median(errs)) if errs else (0.0, 0.0)


def evaluate_predictions(examples, pred_tokens, pred_steps, pred_seconds) -> dict:
    """Compute overall and per-stage errors for tokens, steps, and converted ETA seconds."""
    true_tok = [e.target for e in examples]
    true_steps = [e.target_steps for e in examples]
    true_s = [e.target_s for e in examples]

    mae_tok, med_tok = _pair_err(true_tok, pred_tokens)
    mae_steps, med_steps = _pair_err(true_steps, pred_steps)
    mae_s, med_s = _pair_err(true_s, pred_seconds)

    by_stage: dict[str, dict] = {}
    for stage in ("cold_start", "early", "mid", "late"):
        idxs = [i for i, e in enumerate(examples) if e.stage == stage]
        if not idxs:
            continue
        s_tok, _ = _pair_err([true_tok[i] for i in idxs], [pred_tokens[i] for i in idxs])
        s_stp, _ = _pair_err([true_steps[i] for i in idxs], [pred_steps[i] for i in idxs])
        s_sec, _ = _pair_err([true_s[i] for i in idxs], [pred_seconds[i] for i in idxs])
        by_stage[stage] = {
            "count": len(idxs),
            "mae_tokens": round(s_tok, 1),
            "mae_steps": round(s_stp, 2),
            "mae_s": round(s_sec, 1),
        }

    return {
        "mae_tokens": round(mae_tok, 1),
        "median_err_tokens": round(med_tok, 1),
        "mae_steps": round(mae_steps, 2),
        "median_err_steps": round(med_steps, 2),
        "mae_s": round(mae_s, 1),
        "median_err_s": round(med_s, 1),
        "by_stage": by_stage,
    }
