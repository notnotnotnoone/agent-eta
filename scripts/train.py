"""Train the stats baseline and Lite, score them on data/test.jsonl.

python scripts/train.py                     train and score
python scripts/train.py --own FOLDER        also score on private logs (numbers only)
"""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eta.evaluate import metrics
from eta.events import parse_session
from eta.examples import load, make_examples
from eta.lite import LiteModel, jina_embed
from eta.turns import split_turns


def score(name, predict, examples, results):
    predictions = predict(examples)
    row = metrics([e.target for e in examples], predictions)
    start = time.perf_counter()
    for example in examples[:20]:
        predict([example])
    row["ms_per_estimate"] = (time.perf_counter() - start) * 1000 / min(20, len(examples))
    results[name] = row
    print(f"{name:12} average error {row['mae_s']:7.1f}s   median error {row['median_err_s']:6.1f}s   {row['ms_per_estimate']:7.1f} ms")
    return predictions


def main():
    train, test = load("data/train.jsonl"), load("data/test.jsonl")
    Path("models").mkdir(exist_ok=True)
    typical = statistics.median(e.target for e in train)
    stats_model, lite = LiteModel(None), LiteModel(jina_embed)
    stats_model.fit(train)
    lite.fit(train)
    stats_model.save("models/stats.json")
    lite.save("models/lite.json")

    results = {}
    guess = lambda examples: [typical] * len(examples)
    models = {"typical": guess, "stats": stats_model.predict, "lite": lite.predict}
    print(f"TEST: {len(test)} examples from {len({e.session_id for e in test})} sessions")
    for name, predict in models.items():
        predictions = score(name, predict, test, results)
    worst = sorted(zip(test, predictions), key=lambda p: -abs(p[1] - p[0].target))[:10]
    with open("data/worst.txt", "w", encoding="utf-8") as out:
        for e, p in worst:
            out.write(f"===== real {e.target:.0f}s, guessed {p:.0f}s ({e.session_id})\n{e.summary}\n\n")

    if "--own" in sys.argv:
        own = []
        for path in Path(sys.argv[sys.argv.index("--own") + 1]).expanduser().rglob("*.jsonl"):
            for turn in split_turns(parse_session(path), f"own/{path.stem}"):
                own += make_examples(turn)
        print(f"OWN LOGS: {len(own)} examples from {len({e.session_id for e in own})} sessions")
        own_results = results["own_logs"] = {}
        for name, predict in models.items():
            score(name, predict, own, own_results)

    Path("models/results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
