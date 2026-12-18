"""Score a merged RWKV checkpoint on data/test.jsonl (supports CPU or Colab GPU).

python rwkv_eta/score.py --model models/rwkv-1.5b.pth --name rwkv-1.5b --device cuda
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eta.aa import get_profile
from eta.evaluate import evaluate_predictions
from eta.examples import load
from eta.speeds import DEFAULT_TOOL_WAIT_S, tokens_steps_to_seconds
from rwkv_eta.model import RwkvModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/rwkv.pth"))
    parser.add_argument("--name", default="rwkv")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--test-file", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--max-test", type=int, default=0, help="Optional subsample of test rows")
    args = parser.parse_args()

    test = load(args.test_file)
    if args.max_test and len(test) > args.max_test:
        test = random.Random(1).sample(test, args.max_test)
    model = RwkvModel(args.model, device=args.device)
    start = time.perf_counter()
    preds = model.predict_full(test)
    elapsed_ms = (time.perf_counter() - start) * 1000 / max(1, len(test))

    pred_tok = [p["tokens"] for p in preds]
    pred_stp = [p["steps"] for p in preds]
    pred_sec = [
        tokens_steps_to_seconds(t, s, get_profile(str(e.stats.get("model", ""))).tok_per_s_prior, DEFAULT_TOOL_WAIT_S)
        for e, t, s in zip(test, pred_tok, pred_stp)
    ]

    result = evaluate_predictions(test, pred_tok, pred_stp, pred_sec)
    result["ms_per_estimate"] = round(elapsed_ms, 1)
    result["unreadable_share"] = round(model.unreadable / max(1, len(test)), 4)

    res_path = Path("models/results.json")
    results = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    results[args.name] = result
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({args.name: result}, indent=2))


if __name__ == "__main__":
    main()
