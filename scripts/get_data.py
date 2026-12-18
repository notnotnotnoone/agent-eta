"""Download public 2026 trace datasets into data/raw/<name>/.

python scripts/get_data.py               default core repos
python scripts/get_data.py --all         also pull Tier-1 2026 multi-model repos
"""
import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

CORE_DATASETS = {
    "trace-commons": ("trace-commons/agent-traces", ["sessions/*", "README.md"]),
    "alinciocan": ("AlinCiocan/fable-5-claude-code-traces", None),
    "armand0e": ("armand0e/claude-fable-5-claude-code", None),
}

EXTRA_2026_DATASETS = {
    "armand0e-kimi": ("armand0e/kimi-k2.6-claude-code-traces", ["*.jsonl", "*.parquet", "README.md"]),
    "mucahitrtn-codex": ("mucahitrtn/repro-agent-traces-claude-codex", ["*.jsonl", "*.parquet", "README.md"]),
    "gpt55-codex": ("AletheiaResearch/GPT-5.5-Codex", ["*.jsonl", "README.md"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--all", action="store_true", help="Also pull Tier-1 2026 multi-model repos")
    args = parser.parse_args()

    catalog = {**CORE_DATASETS, **EXTRA_2026_DATASETS}
    chosen = args.names or (list(catalog) if args.all else list(CORE_DATASETS))
    for name in chosen:
        if name not in catalog:
            print(f"unknown dataset: {name}", file=sys.stderr)
            continue
        repo, patterns = catalog[name]
        try:
            path = snapshot_download(repo, repo_type="dataset", allow_patterns=patterns,
                                     local_dir=Path("data/raw") / name)
            print(name, "->", path)
        except Exception as error:
            print(name, "FAILED:", error)


if __name__ == "__main__":
    main()
