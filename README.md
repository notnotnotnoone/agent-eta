# agent-eta

Model-agnostic remaining-token, step, cost, and ETA predictor for live AI coding-agent sessions (Claude Code, Codex CLI, OpenCode, Antigravity).

```powershell
python predict.py path/to/session.jsonl
```

```json
{
  "eta_seconds": 75,
  "eta_range": [50, 115],
  "remaining_tokens": 2400,
  "remaining_steps": 5,
  "est_cost_usd": 0.06,
  "status": "editing",
  "reason": "editing auth.ts, checks pending",
  "delta_seconds": 0,
  "live_tok_per_s": 48.0,
  "live_tool_s": 2.5,
  "mode": "lite"
}
```

## How It Works

Instead of predicting raw wall-clock seconds (which break across models and API traffic), `agent-eta` separates **work remaining** from **live speed**:

$$\text{ETA} = \frac{\text{remaining\_tokens}}{\text{live\_tok/s}} + \left(\text{remaining\_steps} \times \text{live\_tool\_s}\right)$$

1. **Artificial Analysis Model DNA (`eta/aa.py`):** Maps models to capability, coding, verbosity, and price numbers so unseen future models generalize zero-shot.
2. **Narration + 1-Line Tool Receipts (`eta/examples.py`):** Drops 800-line file dumps while keeping `PREV:` turn context, opening plans, thinking/narration arcs, `TodoWrite` counts, subagent activity, and error tails.
3. **Two Local Inference Tiers:**
   - **lynxpace-1 lite (`eta/lite.py`):** `bge-small-en-v1.5` (or `jina`) + dual-head & 20/80 quantile XGBoost predicting `tokens`, `[low, high]` bounds, and `steps` on CPU.
   - **lynxpace-1 flash (`0.4B`) / pro (`1.5B`) via `rwkv_eta/`:** Derived from RWKV-7 (`rwkv7-g1d-0.4b` / `rwkv7-g1n-1.5b`). Fine-tuned on Colab (`RWKV-PEFT` LoRA, auto-merged) with incremental state prefix caching on CPU/GPU.

## Model Lineage

| Model | Derived from |
|---|---|
| lynxpace-1 lite | `BAAI/bge-small-en-v1.5` embeddings + XGBoost (dual-head, 20/80 quantile) |
| lynxpace-1 flash | RWKV-7 `rwkv7-g1d-0.4b` (BlinkDL), LoRA fine-tuned with RWKV-PEFT |
| lynxpace-1 pro | RWKV-7 `rwkv7-g1n-1.5b` (BlinkDL), LoRA fine-tuned with RWKV-PEFT |

## Results

Full held-out test benchmark (**5,104** examples across **111** sessions; `models/results.json`):

| Model | Token MAE | Step MAE | Converted ETA MAE (s) | Median ETA Err (s) | ms / est |
|---|---|---|---|---|---|
| Always typical median | 4,379.4 | 6.57 | 102.0s | 27.3s | 0.0 |
| Stats only (XGBoost) | 4,056.3 | 5.86 | 93.7s | 24.8s | 0.0 |
| Direct seconds ablation | — | — | 91.3s | 25.1s | 0.0 |
| lynxpace-1 lite (XGBoost + `bge`) | **4,027.7** | **5.74** | 93.1s | **23.8s** | 50.4 |
| lynxpace-1 flash | 4,512.7 | 8.15 | 107.9s | 25.0s | 1,231.6* |
| lynxpace-1 pro (Epoch 2) | 4,072.6 | 6.57 | 96.7s | 27.4s | 1,263.0* |

<sub>\*GPU sharded inference (`--device cuda`). In `early`-stage turns (`n=1,516`), `lynxpace-1 pro` leads all models (`6,454.0` token MAE / `148.9s` vs `lynxpace-1 lite` `6,999.9` / `157.7s`).</sub>

<!-- BENCH:START -->
### 100-row benchmark: local tiers versus frontier CLIs

| Model | n | Token MAE | ETA MAE (s) | ETA median (s) | FLOPs / query | Harness |
|---|---|---|---|---|---|---|
| typical | 100 | 4,125 | 107.1 | 26.7 | ~0 (lookup) | local |
| stats | 100 | 3,863 | 101.3 | 25.9 | ~0 (lookup) | local |
| lynxpace-1 lite | 100 | 3,699 | 97.4 | 23.0 | 1.0e10 | local |
| lynxpace-1 flash | 100 | 4,220 | 105.0 | 20.2 | 2.7e11 | local |
| lynxpace-1 pro ep1 | 100 | 3,461 | 97.5 | 19.8 | 1.0e12 | local |
| lynxpace-1 pro ep2 | 100 | 4,114 | 109.9 | 33.6 | 1.0e12 | local |
| deepseek-v4.1-flash | 100 | 3,370 | 97.4 | 27.1 | 1.4e13 | opencode (headless) |
| kimi-k3.1-pro | 100 | 3,440 | 99.6 | 27.3 | 2.9e14 | opencode (headless) |
| gpt-6-luna | 100 | 3,842 | 100.2 | 25.8 | 8.3e12 to 3.1e13 | opencode (headless) |
| claude-sonnet-5.5 | 100 | 3,407 | 94.5 | 22.7 | 2.3e13 to 7.8e13 | Claude Code |
| claude-opus-5.5* | 27 | 3,981 | 81.5 | 23.1 | 1.0e14 to 3.0e14 | Claude Code |

![Inference-compute Pareto frontier: FLOPs per query versus ETA error.](docs/figures/1_pareto_compute_frontier.png)

![lynxpace-1 pro training loss over 6,434 steps; dashed line is the epoch 1 to 2 boundary.](docs/figures/2_lynxpace_pro_loss_curve.png)

![Mean token error by turn stage for the local models and the frontier CLIs.](docs/figures/3_error_by_turn_stage.png)

![lynxpace-1 lite error CDF on 5,104 held-out ticks and quantile-band coverage.](docs/figures/4_error_cdf_coverage.png)

<sub>Frontier numbers use each vendor's official harness (Claude Code for Claude; opencode headless for the open and Luna models) on the same 100-row seed-1 slice. claude-opus-5.5 is a partial run (n=27, cold_start and early rows only) and is excluded from the frontier line. gemini-4-neon is pending. FLOPs = 2 x N_active x (T_in + T_out) with T_in = 312 uncached trace tokens and T_out = measured output + thinking tokens; closed-model active parameters are estimates (Luna 8-30B, Sonnet 30-100B, Opus 100-300B), shown as ranges. * = partial run.</sub>
<!-- BENCH:END -->

## Usage

See [GUIDE.md](GUIDE.md) for the full dataset, lynxpace-1 lite training, Colab `0.4B`/`1.5B` training + GPU scoring, and `--watch` / `--serve` daemon instructions.
