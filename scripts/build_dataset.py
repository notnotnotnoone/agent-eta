"""Build data/train.jsonl and data/test.jsonl from session files.

python scripts/build_dataset.py data/raw/trace-commons data/raw/mimo ...
"""
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eta.events import parse_session
from eta.examples import make_examples, save, split_by_session
from eta.turns import split_turns


def main(folders):
    examples = []
    total_turns = total_sessions = 0
    for folder in map(Path, folders):
        dropped, lengths, sessions = Counter(), [], 0
        files = sorted(folder.rglob("*.jsonl"))
        for path in files:
            turns = split_turns(parse_session(path), f"{folder.name}/{path.stem}", dropped=dropped)
            sessions += bool(turns)
            for turn in turns:
                lengths.append(turn.events[-1].t - turn.events[0].t)
                examples += make_examples(turn)
        total_turns += len(lengths)
        total_sessions += sessions
        print(f"{folder.name}: {len(files)} files, {sessions} usable sessions, {len(lengths)} turns, dropped {dict(dropped)}")
        if len(lengths) > 1:
            q = statistics.quantiles(lengths, n=10)
            print(f"  turn length s: 10th {q[0]:.0f}, median {statistics.median(lengths):.0f}, 90th {q[-1]:.0f}")
    print(f"TOTAL {total_turns} turns from {total_sessions} sessions, {len(examples)} examples")
    if total_turns < 300 or total_sessions < 50:
        print("BELOW THE GATE (300 turns from 50 sessions)")
    if total_sessions < 2:
        sys.exit("need at least 2 sessions to split")
    train, test = split_by_session(examples)
    Path("data").mkdir(exist_ok=True)
    save(train, "data/train.jsonl")
    save(test, "data/test.jsonl")
    print(f"train {len(train)}, test {len(test)}")


if __name__ == "__main__":
    main(sys.argv[1:] or sys.exit(__doc__))
