"""Write 20 random training examples to data/peek.txt for a human to read."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eta.examples import load

examples = load("data/train.jsonl")
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
with open("data/peek.txt", "w", encoding="utf-8") as out:
    for n, e in enumerate(random.sample(examples, min(20, len(examples))), 1):
        out.write(
            f"===== {n}/20  ({e.session_id}) [{e.stage}]\n"
            f"ANSWER: {e.target:.0f} tok, {e.target_steps:.0f} steps ({e.target_s:.0f}s) | {e.status}: {e.reason}\n\n"
            f"{e.summary}\n\n"
        )
print("wrote data/peek.txt")
