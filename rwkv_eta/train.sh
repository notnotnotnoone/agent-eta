#!/usr/bin/env bash
# Train RWKV-7 (0.4b or 1.5b) on Colab (L4/A100 recommended) and auto-merge LoRA weights.
#   bash rwkv_eta/train.sh /path/to/data_dir [0.4b|1.5b]
set -euo pipefail

DATA_DIR=$(realpath "$1")
SIZE="${2:-1.5b}"

case "$SIZE" in
  0.4b)
    BASE="rwkv7-g1d-0.4b-20260210-ctx8192.pth"
    N_LAYER=24
    N_EMBD=1024
    CTX_LEN="${CTX_LEN:-4096}"
    MICRO_BSZ="${MICRO_BSZ:-8}"
    ;;
  1.5b)
    BASE="rwkv7-g1n-1.5b-20261212-ctx65536.pth"
    N_LAYER=24
    N_EMBD=2048
    CTX_LEN="${CTX_LEN:-8192}"
    MICRO_BSZ="${MICRO_BSZ:-4}"
    ;;
  *)
    echo "Unknown size '$SIZE'. Use 0.4b or 1.5b." >&2
    exit 1
    ;;
esac

EPOCHS="${EPOCHS:-3}"
GRAD_CP="${GRAD_CP:-1}"
SAVE_PER_STEP="${SAVE_PER_STEP:-0}"
LR_INIT="${LR_INIT:-1e-4}"
LR_FINAL="${LR_FINAL:-1e-5}"
LOAD_MODEL="${LOAD_MODEL:-}"
EPOCH_BEGIN="${EPOCH_BEGIN:-0}"
PEFT_CFG='{"r":16,"lora_alpha":64,"lora_dropout":0.05}'
[ -d RWKV-PEFT ] || git clone --depth 1 https://github.com/JL-er/RWKV-PEFT.git
if [ -n "$LOAD_MODEL" ]; then
  BASE_PATH=$(realpath "$LOAD_MODEL")
else
  [ -f "$BASE" ] || wget -q "https://huggingface.co/BlinkDL/rwkv7-g1/resolve/main/$BASE"
  BASE_PATH=$(realpath "$BASE")
fi
ROWS=$(wc -l < "$DATA_DIR/train.jsonl")
EPOCH_STEPS="${EPOCH_STEPS:-$ROWS}"
OUT="$(pwd)/out_${SIZE}"
mkdir -p "$OUT"

cd RWKV-PEFT
if [ "${SKIP_PIP:-0}" != "1" ]; then
  pip install -q bitsandbytes deepspeed einops peft rwkv-fla rwkv lightning datasets jsonlines
fi

python -u train.py --load_model "$BASE_PATH" --proj_dir "$OUT" \
  --data_file "$DATA_DIR" --data_type sft --sft_field query response --sft_split train \
  --vocab_size 65536 --n_layer "$N_LAYER" --n_embd "$N_EMBD" --ctx_len "$CTX_LEN" --micro_bsz "$MICRO_BSZ" \
  --epoch_steps "$EPOCH_STEPS" --epoch_count "$EPOCHS" --epoch_begin "$EPOCH_BEGIN" --epoch_save 1 --save_per_step "$SAVE_PER_STEP" \
  --lr_init "$LR_INIT" --lr_final "$LR_FINAL" --lr_schedule cos --warmup_steps 30 \
  --accelerator gpu --precision bf16 --devices 1 \
  --strategy deepspeed_stage_1 --grad_cp "$GRAD_CP" --my_testing x070 --op fla \
  --peft lora --peft_config "$PEFT_CFG"

# Auto-merge any adapter checkpoints into standalone .pth files
for adapter in "$OUT"/rwkv-*-adapter.pth; do
  [ -e "$adapter" ] || continue
  merged="${adapter/-adapter.pth/.pth}"
  echo "Merging $adapter -> $merged"
  python merge/merge_lora.py \
    --base_model "$BASE_PATH" --adapter "$adapter" --output "$merged" \
    --n_layer "$N_LAYER" --n_embd "$N_EMBD" --vocab_size 65536 --my_testing x070 \
    --peft lora --peft_config "$PEFT_CFG"
done

echo "Done! Standalone checkpoints in $OUT:"
ls -lh "$OUT"/rwkv-*.pth | grep -v adapter || true
