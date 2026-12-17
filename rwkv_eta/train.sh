#!/usr/bin/env bash
# Run on a Linux machine with an NVIDIA GPU (a free Colab T4 works on paper).
# NOT YET RUN. Flags come from RWKV-PEFT's README and code.
#   bash train.sh /path/to/folder-containing-train.jsonl
set -euo pipefail
DATA_DIR=$(realpath "$1")
BASE=rwkv7-g1d-0.4b-20260210-ctx8192.pth

[ -d RWKV-PEFT ] || git clone --depth 1 https://github.com/JL-er/RWKV-PEFT.git
[ -f "$BASE" ] || wget "https://huggingface.co/BlinkDL/rwkv7-g1/resolve/main/$BASE"
ROWS=$(wc -l < "$DATA_DIR/train.jsonl")
BASE_PATH=$(realpath "$BASE")
OUT=$(pwd)/out

cd RWKV-PEFT
pip install -q .
python train.py --load_model "$BASE_PATH" --proj_dir "$OUT" \
  --data_file "$DATA_DIR" --data_type sft --sft_field query response --sft_split train \
  --vocab_size 65536 --n_layer 24 --n_embd 1024 --ctx_len 4096 --micro_bsz 1 \
  --epoch_steps "$ROWS" --epoch_count 3 --epoch_save 1 \
  --lr_init 1e-5 --lr_final 1e-5 --accelerator gpu --precision bf16 --devices 1 \
  --strategy deepspeed_stage_1 --grad_cp 1 --my_testing x070 \
  --peft lora --peft_config '{"r":8,"lora_alpha":32,"lora_dropout":0.05}'

echo "Done. Download the newest $OUT/rwkv-N.pth and save it as models/rwkv.pth"
