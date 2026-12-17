"""Estimate the seconds left in the current turn of a Claude Code session.

python predict.py path/to/session.jsonl [--mode lite|rwkv]
"""
import argparse
import json
import sys
from pathlib import Path

from eta.events import parse_session
from eta.examples import Example, stats, summary
from eta.status import status_tag
from eta.turns import raw_turns

MODELS = Path(__file__).resolve().parent / "models"


def load_model(mode: str):
    if mode == "rwkv":
        from rwkv_eta.model import RwkvModel
        return RwkvModel(MODELS / "rwkv.pth")
    if not (MODELS / "lite.json").exists():
        raise FileNotFoundError("models/lite.json is missing; run: python scripts/train.py")
    from eta.lite import LiteModel, jina_embed
    return LiteModel.load(MODELS / "lite.json", jina_embed)


def predict(path: Path, mode: str = "lite", model=None) -> dict:
    turns = raw_turns(parse_session(path))
    if not turns:
        raise ValueError("no message from a person in this file")
    events = turns[-1]
    if any(e.final or e.kind == "interrupt" for e in events):
        return {"eta_seconds": 0, "mode": mode}
    model = model or load_model(mode)
    example = Example(str(path), summary(events), stats(events), 0.0, status_tag(events))
    return {"eta_seconds": round(float(model.predict([example])[0])), "mode": mode}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("--mode", choices=("lite", "rwkv"), default="lite")
    args = parser.parse_args()
    try:
        print(json.dumps(predict(args.session, args.mode)))
    except Exception as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
