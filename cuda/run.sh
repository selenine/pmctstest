#!/usr/bin/env bash
# Launch CUDA self-play training (PMCTS self-play + transformer training, all on the GPU), detached.
#   cuda/run.sh                         # preset for this GPU
#   cuda/run.sh --particles 8 --iters 16  # extra pmcts_train flags override the preset
#   cuda/run.sh --resume runs/x/ckpt.bin  # continue a run (weights, AdamW state, step, sample count)
# Logs: cuda/runs/<gpu>-<date>/{stdout.log,log.jsonl}; checkpoint: .../ckpt.bin
# Stop: kill the printed pid (a checkpoint is written every --ckpt_every_s, default 30 min)
set -euo pipefail
cd "$(dirname "$0")"
make -s build/train

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
VRAM_GB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 ))

# GPU memory (1.17M model, N=4 M=150): PMCTS trees ~2.8 MB/game (nodes + 218 edge slots each,
# double-buffered for re-rooting), staging 0.4 MB/game, replay 800 B/sample, inference workspace
# fixed at 3.5 GB (16K-position forwards), NN cache 0.9 GB. Everything (replay included) is in VRAM;
# the replay buffer takes what the trees leave (window ~30% of the 40M-sample run on the 5090).
case "$GPU" in
  *5090*) TAG=5090; G=4096; TB=2048; BUF=12000000 ;;   # ~30 GB of 32
  *)      TAG=gpu
          if   [ "$VRAM_GB" -ge 30 ]; then G=4096; TB=2048; BUF=12000000
          elif [ "$VRAM_GB" -ge 20 ]; then G=2048; TB=1024; BUF=6000000
          else                             G=1024; TB=512;  BUF=2000000; fi ;;
esac

OUT="runs/${TAG}-$(date +%m%d-%H%M)"
mkdir -p "$OUT"
echo "GPU: $GPU (${VRAM_GB} GB) -> games=$G train_batch=$TB buffer=$BUF, out=cuda/$OUT"
setsid nohup ./build/train \
  --games "$G" --train_batch "$TB" --buffer_capacity "$BUF" --min_buffer 250000 \
  "$@" --out_dir "$OUT" > "$OUT/stdout.log" 2>&1 < /dev/null &
echo "started pid $!  (tail -f cuda/$OUT/log.jsonl)"
