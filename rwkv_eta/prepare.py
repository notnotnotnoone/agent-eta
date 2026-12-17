"""Turn data/train.jsonl into the file RWKV-PEFT trains on."""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eta.examples import Example, load


def row(example: Example) -> dict:
    return {"query": example.summary, "response": f"{example.status} | {round(example.target)}"}


if __name__ == "__main__":
    examples = load("data/train.jsonl")
    out = Path("data/rwkv")  # its own folder, so `datasets` can load it by path
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(row(example)) + "\n")
    Path("models").mkdir(exist_ok=True)
    Path("models/rwkv.fallback").write_text(str(statistics.median(e.target for e in examples)))
    print(f"wrote {len(examples)} rows to data/rwkv/train.jsonl")
