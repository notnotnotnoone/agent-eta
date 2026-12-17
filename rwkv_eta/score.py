"""Score models/rwkv.pth on the same test set as the others. Slow on a CPU."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eta.evaluate import metrics
from eta.examples import load
from rwkv_eta.model import RwkvModel

test = load("data/test.jsonl")
model = RwkvModel("models/rwkv.pth")
start = time.perf_counter()
predictions = model.predict(test)
result = metrics([e.target for e in test], predictions)
result["ms_per_estimate"] = (time.perf_counter() - start) * 1000 / len(test)
result["unreadable_share"] = model.unreadable / len(test)
path = Path("models/results.json")
results = json.loads(path.read_text())
results["rwkv"] = result
path.write_text(json.dumps(results, indent=2))
print(result)
