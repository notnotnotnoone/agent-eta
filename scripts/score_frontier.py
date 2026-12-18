"""Score frontier-CLI predictions on the 100-row slice and write data/frontier_results_100.json.

python scripts/score_frontier.py
Opus may be partial; it is scored on the rows it finished and labelled with its n.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eta.aa import get_profile
from eta.evaluate import evaluate_predictions
from eta.speeds import DEFAULT_TOOL_WAIT_S, tokens_steps_to_seconds

PREDS = Path("data/frontier_preds")
SLICE = Path("data/eval_slice_100.jsonl")
OUT = Path("data/frontier_results_100.json")
MODELS = ["deepseek-v4.1-flash", "kimi-k3.1-pro", "gpt-6-luna", "claude-sonnet-5.5", "claude-opus-5.5"]


def main():
    slice_rows = [json.loads(line) for line in SLICE.open(encoding="utf-8")]
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for name in MODELS:
        path = PREDS / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        exs, pt, ps, psec = [], [], [], []
        for r in rows:
            src = slice_rows[r["idx"]]
            exs.append(SimpleNamespace(target=r["target"], target_steps=r["target_steps"],
                                       target_s=r["target_s"], stage=r["stage"]))
            tok = float(r["parsed"]["tokens"]) if r.get("parsed") else 0.0
            stp = float(r["parsed"]["steps"]) if r.get("parsed") else 0.0
            pt.append(tok)
            ps.append(stp)
            prior = get_profile(str(src["stats"].get("model", ""))).tok_per_s_prior
            psec.append(tokens_steps_to_seconds(tok, stp, prior, DEFAULT_TOOL_WAIT_S))
        res = evaluate_predictions(exs, pt, ps, psec)
        n = len(rows)
        use = {k: sum(r["usage"].get(k, 0) for r in rows)
               for k in ("input", "output", "reasoning", "cache_read", "cache_write", "cost_usd")}
        res.update({
            "n": n,
            "ms_per_estimate": round(sum(r["latency_s"] for r in rows) * 1000 / n, 1),
            "unreadable_share": round(sum(bool(r.get("unreadable")) for r in rows) / n, 4),
            "usage_totals": use,
            "avg_out_tokens": round((use["output"] + use["reasoning"]) / n, 1),
        })
        results[name] = res
        print(f"{name:22} n={n:3d} tok_mae={res['mae_tokens']:7.1f} sec_mae={res['mae_s']:6.1f} "
              f"med={res['median_err_s']:5.1f} out+think/q={res['avg_out_tokens']}")
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
