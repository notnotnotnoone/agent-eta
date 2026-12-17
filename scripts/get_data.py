"""Download the public trace datasets into data/raw/<name>/."""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

DATASETS = {
    "trace-commons": ("trace-commons/agent-traces", ["sessions/claude_code/*", "README.md"]),
    "mimo": ("choucsan/mimo-claude-code-traces-1k", ["session/**", "README.md"]),
    "alinciocan": ("AlinCiocan/fable-5-claude-code-traces", None),
    "armand0e": ("armand0e/claude-fable-5-claude-code", None),
    "kernelbench": ("Infatoshi/kernelbench-hard-traces", None),
}

if __name__ == "__main__":
    for name in sys.argv[1:] or DATASETS:
        repo, patterns = DATASETS[name]
        try:
            path = snapshot_download(repo, repo_type="dataset", allow_patterns=patterns,
                                     local_dir=Path("data/raw") / name)
            print(name, "->", path)
        except Exception as error:
            print(name, "FAILED:", error)
