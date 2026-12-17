# How to use this

Run everything in PowerShell from `C:\projects\products\agent-eta`. The data is already downloaded and prepared, and **no model has been trained yet**.

## 1. Read your data (do this first)

```powershell
notepad data\peek.txt
```

20 examples. For each, ask: does "seconds left" seem believable for what the agent was doing? Is anything garbled? If something looks wrong, tell me before training.

## 2. Train Lite (on your laptop, no GPU)

```powershell
.venv\Scripts\python scripts\train.py
```

The first run downloads the embedding model. It prints a score for three things: a fixed typical guess, stats only, and Lite. Lower error is better.

**Lite is only interesting if it beats "stats".** If it doesn't, say so in the README. `data\worst.txt` shows its 10 worst misses.

To also test on your own Claude Code logs (read on your laptop, only scores are saved; much slower):

```powershell
.venv\Scripts\python scripts\train.py --own $HOME\.claude\projects
```

## 3. Try it on a real session

```powershell
.venv\Scripts\python predict.py (Get-ChildItem $HOME\.claude\projects\*\*.jsonl | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
```

A session whose turn has finished prints 0. Run it while another agent is working to see a real estimate.

## 4. Publish Lite

1. Copy the numbers from `models\results.json` into the table in `README.md`.
2. Make a new public repo on GitHub and push this folder to it. `data\` and `models\` are left out automatically.
3. Upload `models\lite.json` to a Hugging Face model repo, and link it in the README.
4. Pick a licence (GitHub offers MIT when you add a file named `LICENSE`).

I can do 1 and, if you give me the go-ahead, 2. The accounts and sign-ins are yours.

## 5. RWKV (only after Lite is published)

This part has **never been run**. Expect to fix things.

Make the training file:

```powershell
.venv\Scripts\python rwkv_eta\prepare.py
```

Then on [Google Colab](https://colab.research.google.com):

1. Runtime, Change runtime type, T4 GPU.
2. Upload `rwkv_eta\train.sh` and `data\rwkv\train.jsonl`.
3. Run these in one cell:

```
!mkdir -p data && mv train.jsonl data/
!bash train.sh data
```

4. Download the newest `out/rwkv-N.pth` and save it as `models\rwkv.pth`.

Back on your laptop:

```powershell
uv pip install --python .venv rwkv torch
```

```powershell
.venv\Scripts\python rwkv_eta\score.py
```

```powershell
.venv\Scripts\python predict.py path\to\session.jsonl --mode rwkv
```

If it isn't training by midday on December 19, drop it and submit Lite. Remove the RWKV row from the README.

## For Gretzky

Their loading bar runs `predict.py <session.jsonl>` and reads `eta_seconds` from the output.

## If something breaks

Paste me the whole error. To rebuild the data from scratch:

```powershell
.venv\Scripts\python scripts\get_data.py
```

```powershell
.venv\Scripts\python scripts\build_dataset.py data\raw\trace-commons data\raw\alinciocan data\raw\armand0e
```
