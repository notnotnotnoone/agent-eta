"""Build data/train.jsonl and data/test.jsonl from public traces and optional local logs.

python scripts/build_dataset.py data/raw/trace-commons data/raw/alinciocan data/raw/armand0e
python scripts/build_dataset.py data/raw/trace-commons data/raw/alinciocan data/raw/armand0e --own
"""
import argparse
import hashlib
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eta.events import parse_opencode_db, parse_session
from eta.examples import Example, make_examples, save, split_by_session
from eta.turns import split_turns


def _collect_from_files(files: list[Path], source_name: str, max_sessions: int,
                        seen_hashes: set[str], dropped: Counter) -> tuple[list[Example], int, list[float]]:
    examples: list[Example] = []
    lengths: list[float] = []
    sessions = 0
    for path in files:
        if max_sessions and sessions >= max_sessions:
            break
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        if digest in seen_hashes:
            dropped["duplicate"] += 1
            continue
        turns = split_turns(parse_session(path), f"{source_name}/{path.stem}", dropped=dropped)
        if not turns:
            continue
        seen_hashes.add(digest)
        sessions += 1
        for turn in turns:
            lengths.append(turn.events[-1].t - turn.events[0].t)
            examples += make_examples(turn)
    return examples, sessions, lengths


def _collect_own_logs(max_sessions: int, seen_hashes: set[str],
                      dropped: Counter) -> tuple[list[Example], int, list[float]]:
    home = Path.home()
    all_examples: list[Example] = []
    all_lengths: list[float] = []
    total_sessions = 0

    candidates = [
        ("own_claude", sorted((home / ".claude" / "projects").glob("**/*.jsonl"))),
        ("own_codex", sorted((home / ".codex" / "sessions").glob("**/*.jsonl"))),
        ("own_antigravity", sorted((home / ".gemini" / "antigravity" / "brain").glob("**/.system_generated/logs/transcript.jsonl"))),
    ]
    for label, files in candidates:
        if not files:
            continue
        ex, ses, lens = _collect_from_files(files, label, max_sessions, seen_hashes, dropped)
        all_examples += ex
        all_lengths += lens
        total_sessions += ses
        print(f"{label}: {len(files)} files, {ses} usable sessions, {len(lens)} turns")

    db_path = home / ".local" / "share" / "opencode" / "opencode.db"
    if db_path.exists():
        oc_sessions = parse_opencode_db(db_path)
        oc_count = 0
        for ses_id, events in sorted(oc_sessions.items()):
            if max_sessions and oc_count >= max_sessions:
                break
            turns = split_turns(events, f"own_opencode/{ses_id}", dropped=dropped)
            if not turns:
                continue
            oc_count += 1
            for turn in turns:
                all_lengths.append(turn.events[-1].t - turn.events[0].t)
                all_examples += make_examples(turn)
        total_sessions += oc_count
        print(f"own_opencode: {len(oc_sessions)} sessions, {oc_count} usable sessions")

    return all_examples, total_sessions, all_lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--own", action="store_true", help="Include local Claude/Codex/Antigravity/OpenCode logs")
    parser.add_argument("--max-per-source", type=int, default=350,
                        help="Cap usable sessions per source folder so one source does not dominate (0=unlimited)")
    args = parser.parse_args()

    examples: list[Example] = []
    total_turns = total_sessions = 0
    seen_hashes: set[str] = set()

    for folder in args.folders:
        if not folder.exists():
            print(f"{folder}: missing, skipping")
            continue
        dropped: Counter = Counter()
        files = sorted(folder.rglob("*.jsonl"))
        ex, sessions, lengths = _collect_from_files(files, folder.name, args.max_per_source, seen_hashes, dropped)
        examples += ex
        total_turns += len(lengths)
        total_sessions += sessions
        print(f"{folder.name}: {len(files)} files, {sessions} usable sessions, {len(lengths)} turns, dropped {dict(dropped)}")
        if len(lengths) > 1:
            q = statistics.quantiles(lengths, n=10)
            print(f"  turn length s: 10th {q[0]:.0f}, median {statistics.median(lengths):.0f}, 90th {q[-1]:.0f}")

    if args.own:
        own_dropped: Counter = Counter()
        ex, sessions, lengths = _collect_own_logs(args.max_per_source, seen_hashes, own_dropped)
        examples += ex
        total_turns += len(lengths)
        total_sessions += sessions

    print(f"TOTAL {total_turns} turns from {total_sessions} sessions, {len(examples)} examples")
    if total_sessions < 2:
        sys.exit("need at least 2 sessions to split")
    train, test = split_by_session(examples)
    Path("data").mkdir(exist_ok=True)
    save(train, "data/train.jsonl")
    save(test, "data/test.jsonl")
    print(f"train {len(train)}, test {len(test)}")


if __name__ == "__main__":
    main()
