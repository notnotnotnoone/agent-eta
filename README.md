# agent-eta

**[🤗 Model weights on Hugging Face: `notnotnotnoone/lynxhorizon-1`](https://huggingface.co/notnotnotnoone/lynxhorizon-1)** — flash (RWKV-7 0.4B), pro (RWKV-7 1.5B), and the epoch-1 checkpoint.

**How much longer?** A local, model-agnostic ETA for live AI coding-agent sessions (Claude Code, Codex CLI, OpenCode, Antigravity). It reads the session log your agent is already writing and predicts remaining tokens, tool steps, seconds, and cost. The models are called **lynxhorizon-1**.

![license](https://img.shields.io/badge/license-MIT-blue) ![python](https://img.shields.io/badge/python-3.11%2B-blue)

```bash
python predict.py examples/sample_session.jsonl
```

```json
{
  "eta_seconds": 67,
  "eta_range": [33, 139],
  "remaining_tokens": 2088,
  "remaining_steps": 6,
  "est_cost_usd": 0.0418,
  "status": "fixing errors",
  "reason": "resolving tool error on export $(grep '^DISCORD_TOKEN' .env) && python3 - ",
  "live_tok_per_s": 50.2,
  "live_tool_s": 4.52,
  "mode": "lite"
}
```

## What I found

Remaining work in an agent turn is mostly unpredictable from the trace, and more compute doesn't fix that.

- On 5,104 held-out examples, **lynxhorizon-1 lite**, an XGBoost model over `bge-small` embeddings that costs about 1e10 FLOPs per query, has the lowest token error, step error, and median ETA error (23.8 s).
- It beats a stats-only baseline (24.8 s) and an always-predict-the-median baseline (27.3 s) by only a few seconds.
- A LoRA fine-tune of RWKV-7 1.5B (**lynxhorizon-1 pro**), about 100x more compute, did **not** beat lite on the full split (token MAE 4,073 vs 4,028).
- On a 100-row slice, frontier models run through their own CLIs (Claude Sonnet 5.5, Kimi, DeepSeek, GPT Luna) land at 94 to 100 s mean ETA error. Lite gets 97 s. At n=100 that spread is within noise.

![Inference-compute Pareto frontier: FLOPs per query versus median and mean ETA error.](docs/figures/1_pareto_compute_frontier.png)

I'm publishing this as a measured negative result: the bigger model lost, and the report says so.

## How it works

The model never predicts wall-clock seconds. It predicts work, and a runtime layer divides by speed measured from the live session:

```
ETA = remaining_tokens / live_tok_per_s + remaining_steps x live_tool_s
```

1. **Compress** the trace into a bounded summary (prompt, narration, one-line tool receipts, telemetry). Whole-file dumps are dropped.
2. **Predict** remaining tokens (with a 20th/80th percentile band) and remaining steps.
3. **Convert** to seconds using generation and tool speed measured from the session, blended with per-model priors so new models work without retraining.

## Results

Held-out split: 5,104 examples from 111 sessions, split by session.

| Model | Token MAE | Step MAE | ETA MAE (s) | ETA median (s) |
|---|---|---|---|---|
| Always typical median | 4,379.4 | 6.57 | 102.0 | 27.3 |
| Stats only (XGBoost) | 4,056.3 | 5.86 | 93.7 | 24.8 |
| Direct-seconds ablation | n/a | n/a | 91.3 | 25.1 |
| **lynxhorizon-1 lite** | **4,027.7** | **5.74** | 93.1 | **23.8** |
| lynxhorizon-1 flash (RWKV-7 0.4B) | 4,512.7 | 8.15 | 107.9 | 25.0 |
| lynxhorizon-1 pro (RWKV-7 1.5B) | 4,072.6 | 6.57 | 96.7 | 27.4 |

Pro is the best model on `early`-stage turns (6,454 vs 6,999.9 token MAE for lite). The direct-seconds ablation has a slightly lower mean ETA error than lite; the whitepaper explains why work-then-convert is still the design. All numbers, stage breakdowns, the frontier comparison, and caveats are in the [technical report](docs/whitepaper.md).

## Models

| Model | Derived from | Weights |
|---|---|---|
| lynxhorizon-1 lite | `BAAI/bge-small-en-v1.5` embeddings + XGBoost (dual-head, 20/80 quantile) | `models/lite.json`, included |
| lynxhorizon-1 flash | RWKV-7 `rwkv7-g1d-0.4b` (BlinkDL), LoRA via RWKV-PEFT | [🤗 `rwkv-0.4b.pth`](https://huggingface.co/notnotnotnoone/lynxhorizon-1) |
| lynxhorizon-1 pro | RWKV-7 `rwkv7-g1n-1.5b` (BlinkDL), LoRA via RWKV-PEFT | [🤗 `rwkv-1.5b.pth`](https://huggingface.co/notnotnotnoone/lynxhorizon-1) |

Weights for flash and pro (plus the intermediate `rwkv-1.5b-ep1.pth` checkpoint) are released on Hugging Face at [`notnotnotnoone/lynxhorizon-1`](https://huggingface.co/notnotnotnoone/lynxhorizon-1). The training and scoring code is in `rwkv_eta/`.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python predict.py examples/sample_session.jsonl
```

The first run downloads the `bge-small` embedder. Point it at your own sessions:

```bash
python predict.py path/to/session.jsonl                 # one-shot JSON
python predict.py path/to/session.jsonl --watch         # JSON line on every file change
python predict.py --serve --mode lite                   # stdin: session path, stdout: JSON line
```

Retraining, the Colab RWKV recipe, and scoring are in [GUIDE.md](GUIDE.md). Tests: `pytest`.

## Data and reproducibility

The public part of the training data comes from three Hugging Face trace datasets: [`trace-commons/agent-traces`](https://huggingface.co/datasets/trace-commons/agent-traces) (CC-BY-4.0), [`AlinCiocan/fable-5-claude-code-traces`](https://huggingface.co/datasets/AlinCiocan/fable-5-claude-code-traces) (CC-BY-4.0), and [`armand0e/claude-fable-5-claude-code`](https://huggingface.co/datasets/armand0e/claude-fable-5-claude-code) (MIT). `scripts/get_data.py` downloads them.

About 88% of training examples and 77% of test examples come from my own Claude Code, OpenCode, and Antigravity logs, which are not published. The headline numbers therefore measure how well the models predict one developer's sessions, and the full split cannot be rebuilt from this repo. The pipeline is identical for public data, and the sample session in `examples/` is a public trace.

## Limitations

- Offline ETA error uses static speed priors. The live countdown uses measured rates and smoothing, which behaves differently.
- The 20/80 bands are under-covered: 44% of ETA outcomes and 55% of token outcomes land inside, against a 60% target.
- Model speed and price priors are hand-curated approximations of public Artificial Analysis benchmarks, not a live feed.

## Docs

- [Technical report](docs/whitepaper.md) ([HTML](docs/whitepaper.html)): data pipeline, models, evaluation, limitations.
- [GUIDE.md](GUIDE.md): dataset build, training, scoring, daemon modes.

## License and credits

MIT, see [LICENSE](LICENSE). Built on RWKV-7 by BlinkDL, [RWKV-PEFT](https://github.com/JL-er/RWKV-PEFT), XGBoost, FastEmbed, and BGE-small by BAAI. Public trace datasets are credited above.
