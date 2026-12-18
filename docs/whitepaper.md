# lynxhorizon-1: Estimating Remaining Work in Live Coding-Agent Sessions

**Daniel** · December 2026

*Technical report (draft v0.1). lynxhorizon-1 flash and pro are scored in Section 7.*

---

## 1. Overview

Coding agents such as Claude Code, Codex CLI, OpenCode, and Antigravity regularly run for minutes to tens of minutes on a single request. Their interfaces show tokens streaming or tools spinning, but rarely a calibrated answer to the simplest question a user has: *how much longer?* Asking a hosted frontier model does not solve this well in practice—it is another network call, it sees only what fits in its context, and its guesses tend to be wildly coarse ("around 2–3 days").

**agent-eta** is a local, model-agnostic predictor for the live remaining work of a coding-agent turn. It reads the session log a harness is already writing, compresses what has happened so far, and predicts three quantities: remaining output tokens, remaining tool steps, and—through a separate live-speed layer—remaining seconds, an uncertainty band, and an estimated output-token cost. It exposes everything as a small JSON object over a one-shot command, a file watcher, or a stdin/stdout daemon.

The project consists of:

| Tier | What it is | Status |
|---|---|---|
| **lynxhorizon-1 lite** | Classical CPU baseline: `bge-small-en-v1.5` summary embeddings + 15 telemetry/model-prior features → dual-head & 20th/80th quantile XGBoost | Trained and evaluated on the full held-out test set |
| **lynxhorizon-1 flash / pro** | Derived from RWKV-7 (`x070`): fine-tuned linear-RNN models at 0.4B (flash) and 1.5B (pro) parameters, emitting a structured JSON forecast | Fine-tuned and scored (Section 7); final checkpoint not selected |
| **Runtime** | `predict.py` one-shot / `--watch` / `--serve`, live rate conversion, smoothing, JSON contract | Working |
| **Target client** | Lynxspace | Integration contract in Section 6.3 |

**Model lineage.** `lynxhorizon-1 lite` is derived from `BAAI/bge-small-en-v1.5` (embeddings) + XGBoost. `lynxhorizon-1 flash` is derived from RWKV-7 `rwkv7-g1d-0.4b` and `lynxhorizon-1 pro` from RWKV-7 `rwkv7-g1n-1.5b` (BlinkDL), both fine-tuned with RWKV-PEFT LoRA.

The central design decision is to **never train a model to predict wall-clock seconds directly**. Instead, models predict invariant properties of the task—remaining output tokens and remaining tool steps—and a runtime layer divides by speed measured from the live session. Wall-clock time changes with provider congestion, hardware, and retry policy; work remaining is intrinsic to the coding task.

---

## 2. Problem: predict work, then divide by speed

A direct seconds regressor learns the average throughput of whatever models and machines happened to be in its training data. That average is fragile: the same model can be several times slower at peak hours, a slow test suite can dominate a turn's wall time, and a new model release shifts the mapping overnight.

`agent-eta` therefore separates the problem into two parts:

```
ETA = remaining_tokens / max(live_tok_per_s, 1) + remaining_steps × live_tool_s
```

- **Remaining work** (`remaining_tokens`, `remaining_steps`) comes from a model that reads the compressed session state.
- **Speed** (`live_tok_per_s`, `live_tool_s`) is measured from the live session and blended with priors when the turn is young.
- **Uncertainty** is derived from the model's 20th/80th percentile token predictions, or from stage-dependent spreads when quantiles are unavailable.
- **Cost** is `remaining_tokens × output_price_per_token(model)`, using the same offline model profile that supplies the priors.

### 2.1 Live rate measurement without tool-wait contamination

Tool calls can take seconds to minutes; counting that time as token-generation time would crush the estimated generation rate. `measure_live_rates` walks the events so far:

1. Pair each `tool` event with the next `result` event and record the wait if `0 ≤ dt ≤ 300 s`.
2. Subtract total tool wait from turn elapsed time to obtain generation time.
3. If at least 120 output tokens were generated over at least 1.5 s of generation time, compute observed generation rate, clamp it to `[5, 500]` tok/s, and blend with the model prior using weight `min(1, tokens_so_far / 1200)`.
4. Tool latency per step is the observed mean wait (clamped to `[0.2, 60]` s), blended with the prior by `min(1, n_waits / 4)`.
5. In watch/serve mode, per-model generation rates and per-workspace tool waits are persisted to `~/.agent-eta/speeds.json` as exponential moving averages (`0.7` old / `0.3` new).

The priors come from an offline model profile table ("model DNA") that maps model identifiers to capability, coding, verbosity, output-price, and throughput numbers. Exact versions normalize to the longest matching prefix, with family defaults and a generic fallback for unknown models.

### 2.2 Why this generalizes to unseen models

Because work and speed are separate, a model released after training needs no retraining to get a reasonable prior: it inherits a profile from its family defaults (or a new row can be added), while the live-rate layer adapts to its actual throughput within the first few hundred generated tokens. The classical models condition on the four continuous profile features rather than on a categorical model ID, so they can interpolate across families.

The profile values in this early version are **hand-curated, approximate priors inspired by public Artificial Analysis benchmarks** (December 2026 snapshot), not a live API integration; they are expected to be refreshed before production use.

---

## 3. System architecture

```mermaid
flowchart LR
    A["Agent session log<br/>(JSONL / OpenCode SQLite)"] --> B["Parse to events<br/>eta/events.py"]
    B --> C["Cut into clean turns<br/>eta/turns.py"]
    C --> D["Sample points + compress<br/>eta/examples.py"]
    D --> E["Work predictor<br/>lynxhorizon-1 lite or lynxhorizon-1 flash/pro"]
    E --> F["Live rate conversion<br/>eta/speeds.py"]
    F --> G["JSON output<br/>predict.py"]
    G --> H["Lynxspace UI"]
    C --> F
```

1. **Ingest:** `parse_session` reads the harness-native log and normalizes it to timestamped events.
2. **Turn segmentation:** `split_turns` cuts at human prompts and discards damaged or interrupted turns.
3. **Compression:** `summary` produces a bounded textual state; `stats` produces numeric telemetry.
4. **Work prediction:** lynxhorizon-1 lite or lynxhorizon-1 flash/pro predicts remaining tokens and steps (plus status/reason for flash/pro).
5. **Rate conversion:** live generation and tool rates turn predicted work into seconds and an uncertainty band.
6. **Serving:** `predict.py` emits one JSON object per update; a stateful `SessionTracker` smooths jitter and reports deltas.

---

## 4. Data pipeline: from raw traces to training examples

### 4.1 Session ingestion

`eta/events.py` parses four harness formats into a single `Event` dataclass:

| Harness | Source | Notes |
|---|---|---|
| Claude Code | JSONL files | Human prompts, assistant text/thinking/tool calls, `tool_result` blocks, usage tokens (deduplicated by message ID delta), sidechain subagent token counts |
| Codex CLI | JSONL files | `turn_context`, `user_message`, `agent_reasoning`, tool calls/results |
| Antigravity | transcript JSONL | Normalized to the same event kinds |
| OpenCode | SQLite database | Read-only extraction into per-session event lists |

An `Event` carries the timestamp, kind (`prompt`, `thinking`, `text`, `tool`, `result`, `subagent`, `interrupt`, `other`), tool name/target, capped text, error flag, end-of-turn flag (`final`), context and output token counts, model ID, harness, analyzed target, and TodoWrite progress. Lines that are malformed, missing timestamps, marked `isMeta`, or sidechain messages are skipped or folded into subagent token counts. When a harness omits per-message output token usage, output tokens are estimated as `characters / 4`.

### 4.2 Turn hygiene

A turn runs from one human prompt to the last event before the next prompt, cut after the first `final` event so late background notices do not extend it. A turn is kept only if:

- it contains a `final` event (`end_turn` or `stop_sequence`),
- it contains no user interrupt,
- no consecutive events are more than **600 seconds** apart (closed laptops, unanswered permission prompts),
- it lasts at least **1 second**.

Interrupted, incomplete, ultra-short, and long-gap turns are dropped. The previous kept turn is condensed into a single ≤280-character `PREV:` line (what was asked, which files were touched, how it ended) to provide cross-turn context.

### 4.3 Examples, targets, and stages

Each turn is expanded into at most **10 examples**. Sampling always includes the opening point and the first edit/write, prefers early error events, and fills the rest evenly across the turn. Crucially, an example at point *i* is built **only from events up to i**. Its targets are computed from the future:

- `target`: sum of output tokens in later events,
- `target_steps`: count of later tool calls,
- `target_s`: wall-clock seconds from point *i* to the turn's end.

Points are labeled by position in the turn: `cold_start` (index 0), `early` (<35% of the way through), `mid` (<72%), and `late`.

### 4.4 Trace compression

Raw agent logs contain 800-line file reads and long tool outputs that drown out trajectory signals. `summary()` keeps a compact, fixed-cap structure:

1. **Model header:** model ID, harness, and three profile numbers (`aa_intel`, `aa_coding`, `aa_tok`).
2. **`PREV:`** one-line summary of the previous turn, when present.
3. **`USER:`** prompt with `<system-reminder>` blocks stripped, capped at 1,200 characters.
4. **`ANALYZED:`** up to 12 recently touched file targets.
5. **`NARRATION:`** the opening planning thought plus the latest thinking/speaking snippets (6 total, each ≤220 characters).
6. **`STEPS:`** up to 36 one-line tool receipts (`Tool target -> ok` or `Tool target -> FAIL (tail)`, with error tails capped at 260 characters).
7. **Telemetry line:** elapsed seconds, step count, tokens generated so far, context tokens, errors, subagent steps, and todo progress.

`stats()` exposes 15 numeric features to the classical models: 11 session signals (`elapsed_s`, `steps`, `errors`, `context_tokens`, `tokens_so_far`, `subagent_steps`, `todos_done`, `todos_left`, `analyzed_files`, both prompt and narration character counts) plus the four continuous model-profile features.

### 4.5 Split and corpus

Train/test splits are hashed **by whole session** (80/20), so no session ever appears in both halves. The current corpus contains **30,836 examples from 554 sessions**: 25,732 examples from 443 sessions for training (46.5 MB) and 5,104 examples from 111 sessions for testing (8.9 MB).

The corpus combines three public trace datasets—[`trace-commons/agent-traces`](https://huggingface.co/datasets/trace-commons/agent-traces) (CC-BY-4.0), [`AlinCiocan/fable-5-claude-code-traces`](https://huggingface.co/datasets/AlinCiocan/fable-5-claude-code-traces) (CC-BY-4.0), and [`armand0e/claude-fable-5-claude-code`](https://huggingface.co/datasets/armand0e/claude-fable-5-claude-code) (MIT)—with the author's local Claude Code, OpenCode, and Antigravity logs. Local logs make up the majority of both splits; they are never committed, published, or included in any release artifact, and only aggregate statistics appear in this report.

Target distributions in the training split are heavy-tailed: median 1,550 remaining tokens (10th percentile 124, 90th percentile 12,908), median 3 remaining tool steps (90th percentile 21), and median 32 seconds remaining (90th percentile 276 s). The test split is close: median 1,444 tokens and 34 seconds remaining.

---

## 5. Models

### 5.1 Baselines

All baselines and lynxhorizon-1 lite share the same evaluation harness and are trained on `log1p(target)` with predictions inverted by `expm1` and floored at zero.

| Baseline | Description | What it tests |
|---|---|---|
| **Always typical median** | Predicts the training median for tokens, steps, and seconds | A sanity-floor for the table |
| **Stats only (XGBoost)** | Same architecture as lynxhorizon-1 lite, but only the 15 telemetry/profile features | Whether the text summary adds signal at all |
| **Direct-seconds ablation** | Same features as lynxhorizon-1 lite, but trained directly on seconds | Whether predicting work then converting beats predicting time |

### 5.2 lynxhorizon-1 lite: embeddings plus structured telemetry

lynxhorizon-1 lite embeds the compressed summary with `BAAI/bge-small-en-v1.5` (384 dimensions; `jinaai/jina-embeddings-v2-small-en`, 512 dimensions, is selectable). For BGE, summaries longer than 1,850 characters are windowed to the first 850 and last 950 characters separated by an ellipsis so both the opening prompt and the latest state stay inside the model's 512-token limit. The embedding is concatenated with the 15 scalar features and fed to four gradient-boosted trees:

| Booster | Objective | Rounds | Output |
|---|---|---|---|
| `tok_mid` | `reg:absoluteerror` | 350 | Median remaining tokens |
| `tok_low` | `reg:quantileerror`, α = 0.20 | 250 | 20th-percentile token bound |
| `tok_high` | `reg:quantileerror`, α = 0.80 | 250 | 80th-percentile token bound |
| `steps_mid` | `reg:absoluteerror` | 350 | Remaining tool steps |

Shared tree settings: `max_depth=5`, `eta=0.03`, `subsample=0.8`, `colsample_bytree=0.5`, `min_child_weight=8`, `seed=0`. Bounds are clamped so `low ≤ mid ≤ high`. The model and its embedding configuration are serialized to a single JSON file (`models/lite.json`); embedding vectors are cached on disk by SHA-256 of the model ID plus prepared text. In production, lynxhorizon-1 lite runs on a laptop CPU and keeps the embedder hot in memory.

### 5.3 lynxhorizon-1 flash and pro: fine-tuning RWKV-7

**lynxhorizon-1 flash and pro** are the neural tier: two models derived from **RWKV-7 (`x070`)** and fine-tuned as linear-attention forecasters that read the same compressed summary and generate a short structured forecast instead of a single scalar:

```json
{"status":"editing","reason":"editing auth.ts, checks pending","tokens":2400,"steps":5}
```

RWKV-7 folds the sequence into a fixed-size recurrent state, so sustained polling does not require quadratic attention over a growing transcript. The runtime exploits this with incremental state prefix caching: when a session update arrives, the longest unchanged prompt prefix is found, its cached recurrent state is cloned, and only the new suffix is forwarded. If no cached state is reusable, the runtime caches the static prefix up to the `[elapsed=…]` line and forwards just the dynamic tail.

#### Base checkpoints and size

| Model | Base checkpoint | Layers | Embedding dim | Context | Vocab |
|---|---|---|---|---|---|
| lynxhorizon-1 flash | `rwkv7-g1d-0.4b` | 24 | 1,024 | 4,096 | 65,536 |
| lynxhorizon-1 pro | `rwkv7-g1n-1.5b` | 24 | 2,048 | 8,192 | 65,536 |

#### Supervised fine-tuning data

`rwkv_eta/prepare.py` converts each training example into an RWKV-PEFT SFT row: the instruction is the compressed summary, and the response is compact JSON containing rule-derived `status` and `reason` labels plus bucketed targets. Bucketing removes low-order digit noise before tokenization: token targets round to the nearest 10 below 300, nearest 50 between 300 and 2,000, and nearest 100 at or above 2,000; steps round to an integer. The script also writes the median fallback payload (`models/rwkv.fallback.json`) used if a generated answer cannot be parsed. The current SFT file has 25,732 rows (34.4 MB).

#### LoRA recipe

| Setting | Value |
|---|---|
| Adapter | RWKV-PEFT Rank-16 LoRA (`r=16`, `lora_alpha=64`, `lora_dropout=0.05`) |
| Precision | `bf16` |
| Parallelism | DeepSpeed Stage 1, 1 GPU, gradient checkpointing |
| Learning rate | `1e-4` → `1e-5`, cosine schedule, 30 warm-up steps (`train.sh` defaults) |
| Epochs | 3 (script default), one checkpoint saved per epoch; the scored 1.5B run covers 2 epochs |
| Micro-batch | 8 (0.4B) / 4 (1.5B) |
| Hardware | Google Colab L4 / A100 via `rwkv_eta/train.sh` |
| Weight export | Adapters automatically merged into standalone `.pth` files with `merge/merge_lora.py` |

#### Inference and fallback policy

`rwkv_eta/model.py` wraps the summary in the SFT prompt template and decodes greedily (temperature 1.0, top-k 1), stopping at `}` or a newline after at most 44 tokens. The parser first accepts complete JSON, then recovers from truncated JSON with regexes for `tokens`, `steps`, `status`, and `reason`, and finally accepts the legacy `status | N` pipe format. Anything still unreadable is replaced by the median fallback payload; `rwkv_eta/score.py` reports the unreadable share alongside metrics.

> **Status (December 2026):** lynxhorizon-1 flash and pro checkpoints have been scored (Section 7). The final checkpoint is not selected yet: epoch 1 and epoch 2 of pro are both reported. `rwkv_eta/score.py` scores a merged checkpoint on the same `data/test.jsonl` split and appends its row to `models/results.json`.

---

## 6. Serving and runtime

### 6.1 Command-line modes

```text
python predict.py path/to/session.jsonl                  # one-shot JSON
python predict.py path/to/session.jsonl --watch          # hot model, JSON lines on file change
python predict.py path/to/session.jsonl --watch --mode lite|rwkv-0.4b|rwkv-1.5b
python predict.py --serve --mode lite                    # stdin: session path -> stdout: JSON line
```

`--watch` loads the model once and polls the session file's modification time and size (default interval 1.0 s). `--serve` keeps the model and tracker resident and reads one session path per line, which is how Lynxspace drives multiple active sessions without reloading weights. The default mode is `lite`; each `rwkv-*` mode resolves the matching checkpoint in `models/`.

### 6.2 Runtime behavior

- **Selection:** the last human turn is treated as the turn in progress. Earlier turns feed the `PREV:` context line.
- **Completed or interrupted turns:** the runtime emits a zeroed payload (`status: "done"`, `reason: "turn complete"`).
- **Smoothing:** `SessionTracker` resets on a new turn. For small raw-ETA changes (`|Δ| < 15 s`) it applies a `0.45` new / `0.55` previous EMA. For larger jumps it snaps harder (`0.7` new / `0.3` previous) and reports the raw jump in `delta_seconds`, so the UI can show a delta pill instead of hiding a genuine scope change.
- **Uncertainty band:** when quantile token predictions exist, the band converts the 20th/80th token quantiles with `0.7×`/`1.3×` steps; otherwise it falls back to stage spreads (`cold_start` 0.50–1.85, `early` 0.65–1.55, `mid` 0.75–1.35, `late` 0.85–1.20). The band always encloses the point estimate.
- **Status and reason:** rule-based `diagnose()` labels come only from events seen so far (`starting`, `reading`, `editing`, `verifying`, `tests failing`, `fixing errors`, `delegating`, `wrapping_up`, `working`). For lynxhorizon-1, generated labels can take precedence.
- **Error handling:** malformed or incomplete trailing lines are skipped during parsing; runtime exceptions surface as a plain error message (CLI exit code 1) or a JSON `{"error": ...}` line in watch/serve modes.

### 6.3 JSON contract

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

An optional `speed_note` compares a slow model against a 130 tok/s fast-tier reference when the ratio is at least 1.3×. Finished turns omit the live-rate fields and return `eta_seconds: 0` with an `[0, 0]` band.

Lynxspace consumes this contract through an `EtaProvider` adapter (mock provider during development, subprocess provider against `--serve` once weights are attached); the JSON contract above is the full integration surface.

---

## 7. Evaluation

### 7.1 Protocol

Models are scored on the held-out `data/test.jsonl` split: **5,104 examples from 111 sessions** never seen during training. Reported metrics are mean absolute error (MAE) and median absolute error for remaining tokens, remaining steps, and converted ETA seconds, plus the same breakdown for `cold_start`, `early`, `mid`, and `late`. To convert predicted tokens and steps into seconds for this offline table, evaluation uses each example's model throughput prior and a default 2.5 s tool wait—not live measured rates—so the table isolates work-prediction quality. Latency is measured in milliseconds per estimate on the test machine; lynxhorizon-1 lite's figure includes embedding the summary without a cache.

### 7.2 Main results

The first table is the full held-out split (5,104 examples, 111 sessions). lynxhorizon-1 lite is derived from BGE-small + XGBoost; lynxhorizon-1 flash from RWKV-7 0.4B; lynxhorizon-1 pro from RWKV-7 1.5B.

| Model | Token MAE | Step MAE | ETA MAE (s) | ETA median (s) | ms / est |
|---|---|---|---|---|---|
| Always typical median | 4,379.4 | 6.57 | 102.0 | 27.3 | 0.0 |
| Stats only (XGBoost) | 4,056.3 | 5.86 | 93.7 | 24.8 | 0.0 |
| Direct-seconds ablation | — | — | 91.3 | 25.1 | 0.0 |
| lynxhorizon-1 lite | 4,027.7 | 5.74 | 93.1 | 23.8 | 50.4 |
| lynxhorizon-1 flash | 4,512.7 | 8.15 | 107.9 | 25.0 | 1,231.6 |
| lynxhorizon-1 pro (epoch 2) | 4,072.6 | 6.57 | 96.7 | 27.4 | 1,263.0 |

<sub>ms / est for flash and pro was measured with GPU inference (`--device cuda`); lite and the baselines ran on CPU.</sub>

**100-row benchmark:** local tiers versus frontier CLIs

| Model | n | Token MAE | ETA MAE (s) | ETA median (s) | FLOPs / query | Harness |
|---|---|---|---|---|---|---|
| typical | 100 | 4,125 | 107.1 | 26.7 | ~0 (lookup) | local |
| stats | 100 | 3,863 | 101.3 | 25.9 | ~0 (lookup) | local |
| lynxhorizon-1 lite | 100 | 3,699 | 97.4 | 23.0 | 1.0e10 | local |
| lynxhorizon-1 flash | 100 | 4,220 | 105.0 | 20.2 | 2.7e11 | local |
| lynxhorizon-1 pro ep1 | 100 | 3,461 | 97.5 | 19.8 | 1.0e12 | local |
| lynxhorizon-1 pro ep2 | 100 | 4,114 | 109.9 | 33.6 | 1.0e12 | local |
| deepseek-v4.1-flash | 100 | 3,370 | 97.4 | 27.1 | 1.4e13 | opencode (headless) |
| kimi-k3.1-pro | 100 | 3,440 | 99.6 | 27.3 | 2.9e14 | opencode (headless) |
| gpt-6-luna | 100 | 3,842 | 100.2 | 25.8 | 8.3e12 to 3.1e13 | opencode (headless) |
| claude-sonnet-5.5 | 100 | 3,407 | 94.5 | 22.7 | 2.3e13 to 7.8e13 | Claude Code |
| claude-opus-5.5* | 27 | 3,981 | 81.5 | 23.1 | 1.0e14 to 3.0e14 | Claude Code |

![Inference-compute Pareto frontier: FLOPs per query versus median and mean ETA error.](figures/1_pareto_compute_frontier.png)

<sub>Frontier numbers use each vendor's official harness (Claude Code for Claude; opencode headless for the open and Luna models) on the same 100-row seed-1 slice. claude-opus-5.5 is a partial run (n=27, cold_start and early rows only) and is excluded from the frontier line. gemini-4-neon is pending. FLOPs = 2 x N_active x (T_in + T_out) with T_in = 312 uncached trace tokens and T_out = measured output + thinking tokens; closed-model active parameters are estimates (Luna 8-30B, Sonnet 30-100B, Opus 100-300B), shown as ranges. * = partial run.</sub>

![lynxhorizon-1 pro training loss over 6,434 steps; dashed line is the epoch 1 to 2 boundary.](figures/2_lynxhorizon_pro_loss_curve.png)


### 7.3 Error by turn stage

Token MAE by stage on the 100-row slice (15 cold_start, 30 early, 35 mid, 20 late):

| Model | cold_start | early | mid | late |
|---|---|---|---|---|
| typical | 6,920 | 4,784 | 4,249 | 821 |
| stats | 6,806 | 4,580 | 2,923 | 2,225 |
| lynxhorizon-1 lite | 6,452 | 4,476 | 3,091 | 1,533 |
| lynxhorizon-1 flash | 7,142 | 5,072 | 3,802 | 1,483 |
| lynxhorizon-1 pro ep1 | 6,070 | 3,789 | 3,047 | 1,735 |
| lynxhorizon-1 pro ep2 | 6,525 | 4,038 | 4,342 | 2,022 |
| deepseek-v4.1-flash | 4,962 | 4,537 | 2,179 | 2,507 |
| kimi-k3.1-pro | 5,275 | 4,110 | 3,242 | 1,407 |
| gpt-6-luna | 7,292 | 4,868 | 3,223 | 801 |
| claude-sonnet-5.5 | 5,850 | 4,052 | 3,298 | 800 |
| claude-opus-5.5* | 3,706 | 4,324 | — | — |

![Mean token error by turn stage for the local models and the frontier CLIs.](figures/3_error_by_turn_stage.png)


### 7.4 What the numbers say

- On the full 5,104-example split lynxhorizon-1 lite has the lowest token and step error and the lowest median ETA error (23.8s). lynxhorizon-1 pro (epoch 2) is the best model on early turns (6,454 token MAE versus 6,999.9 for lite), and no tier beats the stats-only baseline by a wide margin.
- On the 100-row stratified slice every model lands inside a narrow band: mean ETA error is 94.5s to 109.9s. At n=100 that spread is within noise, so the honest reading is that the frontier CLIs do not clearly beat a 1e10-FLOP model here. The clearest separation is lynxhorizon-1 pro epoch 1 (median 19.8s) versus epoch 2 (33.6s): epoch 2 is worse on this slice, so checkpoint selection matters.
- Compute spans four orders of magnitude: about 1e10 FLOPs per query for lite, about 1e12 for pro, and 1e13 to 3e14 for the frontier models. Kimi's cost is dominated by its thinking tokens (1079 output plus thinking tokens per query). On the median-error panel of Figure 1 (the typical and stats lookups are not plotted) the non-dominated points are lite, flash and pro epoch 1; on the mean-error panel the frontier is lite, then claude-sonnet-5.5 (94.5s), a 2.9s gain that is within noise.
- The error distribution is heavy-tailed: lite's p50 / p75 / p90 error is 23.81s / 74.27s / 226.88s, so the mean (93.1s) is driven by a few long debugging spirals. Its [low, high] bands cover only 44.1% (ETA) and 54.5% (tokens) of outcomes against a 60% target, so the bands are under-covered.
- The direct-seconds ablation does not lose on this offline table: its mean ETA error is 91.3s versus 93.1s for lite (its median is 25.1s versus 23.8s). The work-then-convert design is chosen for transfer across models and live speeds, which a static-prior table cannot test, not because it wins here.

![lynxhorizon-1 lite error CDF on 5,104 held-out ticks and quantile-band coverage.](figures/4_error_cdf_coverage.png)


---

## 8. Limitations and next steps

- **lynxhorizon-1 flash and pro are not finished.** Both epochs of pro and the 0.4B flash model are scored, but checkpoint selection is open: on the 100-row slice epoch 1 beats epoch 2. The next step is to select by held-out error across more checkpoints.
- **The corpus is mostly private logs.** The majority of train and test examples come from the author's local sessions, so external readers cannot reproduce the full split; only the public trace portions are independently obtainable. The local logs are never redistributed.
- **Model DNA priors are approximate and early.** The offline profiles are hand-curated approximations inspired by public Artificial Analysis benchmarks, not synchronized figures. They will be refreshed for production use.
- **Offline ETA error is not live countdown error.** The evaluation table converts work with static priors; the runtime uses live measured generation and tool rates plus smoothing, which should behave differently on real sessions.
- **Cost is an output-token estimate.** `est_cost_usd` multiplies predicted remaining output tokens by a single output-price prior and ignores cache pricing, input tokens, and provider-specific billing.
- **Labels and bands are heuristic.** `status`/`reason` are rule-based in lynxhorizon-1 lite, and quantile bands are uncalibrated coverage-wise; neither should be read as a probabilistic guarantee yet.
- **No claim beyond the measurement.** If a tier does not beat the stats-only baseline on the held-out split, the table says so; future work includes larger public trace collections, calibrated bands, and production checks on more harnesses.

---

## 9. Reproducibility and credits

### 9.1 Commands

```powershell
# Data
python scripts/build_dataset.py data/raw/trace-commons data/raw/alinciocan data/raw/armand0e --own

# lynxhorizon-1 lite and baselines (CPU)
python scripts/train.py

# lynxhorizon-1 SFT data + training on Colab GPU
python rwkv_eta/prepare.py
bash rwkv_eta/train.sh data/rwkv 1.5b

# Score a merged checkpoint on the same test split
python rwkv_eta/score.py --model models/rwkv-1.5b.pth --name rwkv-1.5b --device cuda

# Run
python predict.py path/to/session.jsonl --mode lite
```

Dependencies are listed in `requirements.txt` (Python 3.11, `numpy`, `xgboost`, `fastembed`, `huggingface_hub`, `pytest`); lynxhorizon-1 inference/training additionally needs `rwkv`, `torch`, and the RWKV-PEFT stack on a GPU.

### 9.2 Code map

| Path | Role |
|---|---|
| `eta/events.py` | Parse Claude Code / Codex / Antigravity / OpenCode logs into events |
| `eta/turns.py` | Segment sessions into turns, filter bad turns, summarize previous turn |
| `eta/examples.py` | Sample points, build stats + compressed summaries, targets and stages, session split |
| `eta/aa.py` | Offline model profiles, cost estimate, fast-tier speed comparison |
| `eta/speeds.py` | Live rate measurement, work-to-seconds conversion, ETA bands, persisted priors |
| `eta/status.py` | Rule-based status/reason diagnosis |
| `eta/lite.py` | lynxhorizon-1 lite dual-head + quantile XGBoost model and embedding cache |
| `eta/evaluate.py` | Token, step, second metrics overall and by stage |
| `rwkv_eta/prepare.py` | Build SFT rows and median fallback payload |
| `rwkv_eta/train.sh` | RWKV-PEFT LoRA training + auto-merge script |
| `rwkv_eta/model.py` | RWKV-7 inference, prefix-state cache, JSON/partial parser, fallback |
| `rwkv_eta/score.py` | Score a checkpoint on `data/test.jsonl` and append to `models/results.json` |
| `predict.py` | CLI, watch/serve modes, smoothing tracker, JSON output |
| `scripts/` | Dataset download/build, peek inspection, lite training, frontier scoring, charts, benchmark injection |

### 9.3 Credits

- **RWKV-7** by BlinkDL and contributors (`rwkv7-g1` checkpoints), fine-tuned with [`RWKV-PEFT`](https://github.com/JL-er/RWKV-PEFT).
- **XGBoost** (Chen & Guestrin) and **FastEmbed** for embedding serving.
- **BGE-small-en-v1.5** by BAAI; optional **jina-embeddings-v2-small-en** by Jina AI.
- Public trace datasets with their licences: `trace-commons/agent-traces` (CC-BY-4.0), `AlinCiocan/fable-5-claude-code-traces` (CC-BY-4.0), `armand0e/claude-fable-5-claude-code` (MIT).
- Model-profile priors are inspired by public [Artificial Analysis](https://artificialanalysis.ai) benchmarks; the table shipped in this early version is a hand-curated approximation.
- Built for integration with **Lynxspace**.
