#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Single-GPU preset. Later command-line arguments override these defaults.
exec python train_stereo.py \
    --train_datasets cleardepth --name cleardepth --logdir ./checkpoints/cleardepth \
    --cleardepth_scale 0.5 --spatial_scale 0 0 --image_size 288 576 --max_disp 320 \
    --batch_size 2 --num_workers 2 --train_iters 8 --valid_iters 16 \
    --precision_dtype bfloat16 --noyjitter --no_pretrained_backbone \
    --lr 0.0002 --num_steps 50000 --validation_frequency 5000 --cleardepth_val_samples 64 \
    "$@"
