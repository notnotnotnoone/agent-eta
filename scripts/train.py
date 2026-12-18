"""Train stats-only, Lite (dual-head + quantile), and direct-seconds ablation baseline.

python scripts/train.py [--embed bge|jina] [--max-train 0] [--max-test 0]
"""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eta.aa import get_profile
from eta.evaluate import evaluate_predictions
from eta.examples import Example, load
from eta.lite import DEFAULT_EMBED, LiteModel, _pred_booster, _train_booster, text_embed
from eta.speeds import DEFAULT_TOOL_WAIT_S, tokens_steps_to_seconds

CACHE_DIR = Path("data/emb_cache")


def _to_seconds(example: Example, pred_tokens: float, pred_steps: float) -> float:
    model_name = str(example.stats.get("model", ""))
    tok_s = get_profile(model_name).tok_per_s_prior
    return tokens_steps_to_seconds(pred_tokens, pred_steps, tok_s, DEFAULT_TOOL_WAIT_S)


def _subsample(examples: list[Example], limit: int, seed: int = 0) -> list[Example]:
    if not limit or len(examples) <= limit:
        return examples
    rng = random.Random(seed)
    return rng.sample(examples, limit)


def _score(name: str, test: list[Example], pred_tokens: list[float], pred_steps: list[float],
           pred_seconds: list[float], ms_per_est: float, results: dict) -> None:
    row = evaluate_predictions(test, pred_tokens, pred_steps, pred_seconds)
    row["ms_per_estimate"] = round(ms_per_est, 1)
    results[name] = row
    print(f"{name:14} tok_mae={row['mae_tokens']:7.1f}  stp_mae={row['mae_steps']:5.2f}  "
          f"sec_mae={row['mae_s']:6.1f}s  med={row['median_err_s']:5.1f}s  {ms_per_est:6.1f} ms")
    for st, vals in row["by_stage"].items():
        print(f"    {st:12} (n={vals['count']:4d}) tok_mae={vals['mae_tokens']:7.1f}  "
              f"stp_mae={vals['mae_steps']:5.2f}  sec_mae={vals['mae_s']:6.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed", choices=("bge", "jina"), default=DEFAULT_EMBED)
    parser.add_argument("--max-train", type=int, default=0, help="Optional cap on train examples for fast CPU runs")
    parser.add_argument("--max-test", type=int, default=0, help="Optional cap on test examples for fast CPU runs")
    args = parser.parse_args()

    train = _subsample(load("data/train.jsonl"), args.max_train, seed=0)
    test = _subsample(load("data/test.jsonl"), args.max_test, seed=1)
    Path("models").mkdir(exist_ok=True)
    embed_cached = lambda texts: text_embed(texts, model_key=args.embed, cache_dir=CACHE_DIR)

    typ_tok = statistics.median(e.target for e in train)
    typ_stp = statistics.median(e.target_steps for e in train)
    typ_s = statistics.median(e.target_s for e in train)

    stats_model = LiteModel(None)
    lite = LiteModel(embed_cached, embed_key=args.embed)
    stats_model.fit(train)
    lite.fit(train)
    stats_model.save("models/stats.json")
    lite.save("models/lite.json")

    # Direct-seconds ablation model (same features, trained directly on seconds)
    x_train = lite.features(train)
    x_test = lite.features(test)
    direct_booster = _train_booster(x_train, [e.target_s for e in train], "reg:absoluteerror")
    direct_preds_s = list(map(float, _pred_booster(direct_booster, x_test)))

    results: dict = {}
    print(f"TRAIN: {len(train)} examples | TEST: {len(test)} examples from {len({e.session_id for e in test})} sessions (embed={args.embed})")

    _score("typical", test, [typ_tok] * len(test), [typ_stp] * len(test), [typ_s] * len(test), 0.0, results)

    t0 = time.perf_counter()
    st_full = stats_model.predict_full(test)
    st_ms = (time.perf_counter() - t0) * 1000 / max(1, len(test))
    st_tok = [r["tokens"] for r in st_full]
    st_stp = [r["steps"] for r in st_full]
    st_sec = [_to_seconds(e, t, s) for e, t, s in zip(test, st_tok, st_stp)]
    _score("stats", test, st_tok, st_stp, st_sec, st_ms, results)

    _score("direct_sec", test, st_tok, st_stp, direct_preds_s, 0.0, results)

    lite_full = lite.predict_full(test)
    lite_tok = [r["tokens"] for r in lite_full]
    lite_stp = [r["steps"] for r in lite_full]
    lite_sec = [_to_seconds(e, t, s) for e, t, s in zip(test, lite_tok, lite_stp)]

    live_lite = LiteModel(lambda texts: text_embed(texts, model_key=args.embed, cache_dir=None), embed_key=args.embed)
    live_lite.boosters = lite.boosters
    t1 = time.perf_counter()
    for ex in test[:5]:
        live_lite.predict_full([ex])
    lite_ms = (time.perf_counter() - t1) * 1000 / min(5, len(test))
    _score("lite", test, lite_tok, lite_stp, lite_sec, lite_ms, results)

    worst = sorted(zip(test, lite_tok, lite_stp, lite_sec), key=lambda p: -abs(p[1] - p[0].target))[:10]
    with open("data/worst.txt", "w", encoding="utf-8") as out:
        for e, pt, ps, psec in worst:
            out.write(
                f"===== real {e.target:.0f} tok / {e.target_steps:.0f} stp ({e.target_s:.0f}s), "
                f"guessed {pt:.0f} tok / {ps:.1f} stp ({psec:.0f}s) [{e.stage}] ({e.session_id})\n"
                f"{e.summary}\n\n"
            )

    Path("models/results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
