# Agent time-left estimator: design

Draft for approval, 2026-12-17. "agent-eta" is a placeholder name.

## Why

Coding agents run for minutes and you can't tell how long is left. Asking a big model doesn't help much: in your experience it answers "around 2-3 days".

The project should make your hackathon application stronger. It's also your first real ML project. Applications close in about 3 days.

## What you end up with

- A public GitHub repo of your own that makes sense without anyone else's code.
- A published model and a results table in the README.
- One command:

```
python predict.py path/to/session.jsonl --mode lite
{"eta_seconds": 142, "mode": "lite"}
```

The command treats the last event in the file as "now", and estimates the rest of the turn in progress. `--mode rwkv` uses the second model.

Gretzky's loading bar is a separate repo. If they join, it calls this command. Nothing here waits for them.

## Approaches

| Way | What you submit | Trade-off |
|---|---|---|
| **A. Lite first, RWKV second** (picked) | Lite model by day 2; RWKV if it works by day 3 | Always something finished; RWKV gets the least time |
| B. Both at once | Both modes and the comparison | Attention split across two sets of bugs |
| C. RWKV only | One bigger claim | If GPU setup or training fails, nothing to show |

You picked A: the lite mode exposes bad data early, and RWKV reuses the same cleaned data.

## What gets predicted

Seconds until the agent finishes the **current turn**: from a point partway through, to the agent's last event before your next message.

Turns are thrown out if they were interrupted, have no end, or contain a silent gap over 10 minutes (closed laptop, unanswered permission prompt). *My call on the 10 minutes; check it against real examples.*

## Data

- Public coding-agent traces from Hugging Face. Gemini named several datasets. **None are verified.** Before building on one, check that it exists, has timestamps on each event, and allows this use.
- Your own Claude Code logs, used only as a second, private test. Their contents never go in the repo. Anyone else's logs only if they say yes.
- Split 80/20 by **whole session**, so the test never contains a session the model trained on.
- Each example is one point in one turn. Read 20 of them by hand before training.

If no public dataset has usable timestamps, train on your own logs and say so in the README.

## What the model sees

Both modes get the same short summary, built only from what had happened by that moment:

1. Stats: time elapsed in the turn, steps so far, errors, context size.
2. The message that started the turn.
3. One line per earlier step.
4. The last 2-3 steps in more detail, cut to size.

## The two modes

**Lite.** A small embedding model (`jina-embeddings-v2-small-en`) turns the summary into numbers. Those plus the stats go into XGBoost, which predicts the time. Runs on an ordinary laptop. *My call on the embedding model.*

**RWKV.** RWKV-7 0.4B, fine-tuned with `RWKV-PEFT` (LoRA) on a rented or free GPU. It writes a short status and then the estimate: `tests failing | 165`. Status labels come from simple rules, not a paid model. *My call.*

**Check this one:** RWKV reads the same short summary as Lite. It does **not** stream the whole 500k-token session. Streaming needs different training data and testing, which doesn't fit in 3 days. The README must not claim it.

## How it's judged

On the held-out sessions, report average error in seconds, the median error, and time per estimate on your laptop for:

1. Always guessing the typical time.
2. XGBoost on the stats alone. **This is the one to beat.**
3. Lite.
4. RWKV, if finished.
5. A big model asked cold, on about 100 examples, if you have a way to run it without new spending. Report what it really says.

If a model doesn't beat number 2, publish that. No claim goes in the README without a number behind it.

## Order of work

| When | Work | Done when |
|---|---|---|
| Dec 17 | Find data, cut it into turns, read 20 examples | The examples' times look right |
| Dec 18 | Baselines, Lite, `predict.py`, README, publish | The repo is public and the command works from a fresh copy |
| Dec 19 | RWKV training and comparison | Added to the table |
| Dec 20 | Spare, and your application | Submitted |

If RWKV isn't training by midday on Dec 19, drop it and submit Lite. *My call; it assumes the deadline is Dec 20 or later.*

## Not in this version

- The loading bar.
- Streaming a whole session.
- Logs from agents other than Claude Code in `predict.py`.
- A website, or retraining on new logs.

## What you do yourself

- Confirm the exact deadline.
- Create or sign in to the GitHub, Hugging Face and GPU accounts.
- Give the go-ahead before anything is made public.
- Read the 20 examples.
- Message Gretzky.

## Left to the builder

File layout, the XGBoost settings, how the summary is trimmed, and RWKV training settings. New repo at `C:\projects\products\agent-eta`.
