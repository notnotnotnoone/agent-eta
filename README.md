# agent-eta

Estimates how many seconds a coding agent has left in its current turn, from the session log.

```
python predict.py path/to/session.jsonl
{"eta_seconds": 142, "mode": "lite"}
```

(Example output. Claude Code session files only.)

## Results

Not measured yet. `python scripts/train.py` writes them to `models/results.json`.

| Model | Average error (s) | Median error (s) | ms per estimate |
|---|---|---|---|
| Always the typical time | | | |
| Stats only (XGBoost) | | | |
| Lite: stats + text embedding (XGBoost) | | | |
| RWKV-7 0.4B | | | |

## How it works

A session is cut into turns: one message from a person, and everything the agent does until it stops. At points inside each turn, a model sees only what had happened so far (time elapsed, steps, errors, context size, the message, recent steps) and predicts the seconds until the turn ends.

Interrupted turns, turns with no end, and turns with a silent gap over 10 minutes are thrown out. Training and test sets never share a session.

## Data

562 turns from 95 sessions, from three public datasets:

- [trace-commons/agent-traces](https://huggingface.co/datasets/trace-commons/agent-traces) (CC-BY-4.0)
- [AlinCiocan/fable-5-claude-code-traces](https://huggingface.co/datasets/AlinCiocan/fable-5-claude-code-traces) (CC-BY-4.0)
- [armand0e/claude-fable-5-claude-code](https://huggingface.co/datasets/armand0e/claude-fable-5-claude-code) (MIT)

## Limits

- The dataset is small, and the test set comes from about 20 sessions, so scores will move with more data.
- Agent run time varies a lot. Treat the number as a rough guess.
- The models read a short summary, not the whole session.
