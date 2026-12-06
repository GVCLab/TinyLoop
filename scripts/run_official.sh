#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATA_PATH:?Set DATA_PATH to the prepared latent cache}"
DIT="${DIT:-pretrained/DiT-XL-2-256x256.pt}"
VAE_PATH="${VAE_PATH:-pretrained/sd-vae-ft-ema}"
RUN_DIR="${RUN_DIR:-outputs/recovery}"
SAMPLE_DIR="${SAMPLE_DIR:-outputs/samples}"
REFERENCE="${REFERENCE:-assets/VIRTUAL_imagenet256_labeled.npz}"
INCEPTION="${INCEPTION:-assets/classify_image_graph_def.pb}"
for asset in "$DIT" "$VAE_PATH/config.json" "$REFERENCE" "$INCEPTION"; do
  test -f "$asset" || { echo "Missing required asset: $asset" >&2; exit 1; }
done
bash scripts/train_recovery.sh --data-path "$DATA_PATH" --dit "$DIT" --output "$RUN_DIR"
bash scripts/sample.sh --checkpoint "$RUN_DIR/final.pt" --vae-path "$VAE_PATH" --output "$SAMPLE_DIR"
bash scripts/evaluate.sh "$REFERENCE" "$SAMPLE_DIR/samples.npz" --inception "$INCEPTION"
