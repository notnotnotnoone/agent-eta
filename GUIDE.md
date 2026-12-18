# How to Use `agent-eta`

Run everything in PowerShell from `C:\projects\products\agent-eta`.

## 1. Inspect Your Data

```powershell
.venv\Scripts\python scripts\peek.py
notepad data\peek.txt
```

Check 20 random examples. Each shows the model's Artificial Analysis profile, `PREV:` turn summary, user prompt, analyzed files, opening plan + narration, 1-line tool receipts, and ground-truth `remaining_tokens` + `remaining_steps`.

To rebuild the dataset from public traces + your local Claude Code, Codex, Antigravity, and OpenCode logs:

```powershell
.venv\Scripts\python scripts\build_dataset.py data\raw\trace-commons data\raw\alinciocan data\raw\armand0e --own
```

To also pull the extra Tier-1 2026 Hugging Face repos (`armand0e-kimi`, `mucahitrtn-codex`, `gpt55-codex`):

```powershell
.venv\Scripts\python scripts\get_data.py --all
```

## 2. Train lynxhorizon-1 lite (Laptop CPU, Cached Embeddings)

```powershell
.venv\Scripts\python scripts\train.py
```

For a quick laptop pass before running full data (vectors cache in `data\emb_cache\` so repeats are instant):

```powershell
.venv\Scripts\python scripts\train.py --max-train 4000 --max-test 1200
```

This prints Token MAE, Step MAE, Converted Seconds MAE, and stage-by-stage errors (`cold_start`, `early`, `mid`, `late`) for:
- `typical` (median guess)
- `stats` (XGBoost on telemetry + AA model DNA only)
- `direct_sec` (ablation: direct seconds regression)
- `lite` (dual-head + 20th/80th quantile XGBoost over embeddings + stats)

Check `data\worst.txt` for the 10 largest misses and `models\results.json` for the full breakdown.

## 3. Try It Live on a Session

One-shot:

```powershell
.venv\Scripts\python predict.py (Get-ChildItem $HOME\.claude\projects\*\*.jsonl | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
```

Persistent live daemon for Gretzky's TUI (loads the model **once** into RAM):

```powershell
.venv\Scripts\python predict.py path\to\session.jsonl --watch
```

Or stdin server mode (send one session path per line, get one JSON object per line):

```powershell
.venv\Scripts\python predict.py --serve --mode lite
```

## 4. Train RWKV-7 (`0.4B` or `1.5B`) on Google Colab

Generate the JSON-output SFT training file locally:

```powershell
.venv\Scripts\python rwkv_eta\prepare.py
```

Then in [Google Colab](https://colab.research.google.com):

1. **Runtime → Change runtime type → L4 GPU** (or **A100** if burning credits fast). Native `bf16` works cleanly on L4/A100.
2. Upload your repo (or clone it) along with `data\rwkv\train.jsonl` and `data\test.jsonl`.
3. Train **0.4B** or **1.5B** (auto-merges LoRA weights into standalone `.pth` files):

```bash
!bash rwkv_eta/train.sh data/rwkv 1.5b
```

4. **Score every checkpoint right on Colab GPU** (15 seconds instead of running slow on laptop CPU):

```bash
!python rwkv_eta/score.py --model out_1.5b/rwkv-1.pth --name rwkv-1.5b-ep1 --device cuda
!python rwkv_eta/score.py --model out_1.5b/rwkv-2.pth --name rwkv-1.5b-ep2 --device cuda
```

5. Pick the checkpoint with the lowest validation/test error, save it locally as `models\rwkv-1.5b.pth` (or `models\rwkv-0.4b.pth`), and run it:

```powershell
uv pip install --python .venv rwkv torch
.venv\Scripts\python predict.py path\to\session.jsonl --mode rwkv-1.5b --watch
```

## For Gretzky's TUI

Run `predict.py <session.jsonl> --watch --mode lite` (or `rwkv-1.5b`) and read JSON lines:
- `eta_seconds` (smoothed countdown)
- `eta_range` (`[low_s, high_s]` uncertainty band)
- `remaining_tokens` & `remaining_steps`
- `est_cost_usd`
- `status` & `reason`
- `delta_seconds` (for Delta Pill jumps)
- `live_tok_per_s` & `live_tool_s`
- `speed_note` (optional fast-tier comparison)
