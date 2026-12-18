"""Turn data/train.jsonl into JSON-output SFT rows for RWKV-PEFT."""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eta.examples import Example, load


def round_tokens(n: float) -> int:
    v = max(0, round(n))
    if v >= 2000:
        return round(v / 100) * 100
    if v >= 300:
        return round(v / 50) * 50
    return round(v / 10) * 10


def row(example: Example) -> dict:
    payload = {
        "status": example.status,
        "reason": example.reason,
        "tokens": round_tokens(example.target),
        "steps": max(0, round(example.target_steps)),
    }
    return {"query": example.summary, "response": json.dumps(payload, separators=(",", ":"))}


if __name__ == "__main__":
    examples = load("data/train.jsonl")
    out = Path("data/rwkv")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(row(example)) + "\n")
    Path("models").mkdir(exist_ok=True)
    fallback = {
        "tokens": round(statistics.median(e.target for e in examples)),
        "steps": round(statistics.median(e.target_steps for e in examples)),
    }
    Path("models/rwkv.fallback.json").write_text(json.dumps(fallback, indent=2), encoding="utf-8")
    print(f"wrote {len(examples)} rows to data/rwkv/train.jsonl")
