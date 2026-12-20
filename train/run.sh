#!/usr/bin/env bash
# Launch self-play training detached, with settings picked for the local GPU.
#   train/run.sh                      # preset for this GPU
#   train/run.sh --num_simulations 32 # extra train.py flags override the preset
# Logs: train/runs/<gpu>-<date>/{stdout.log,log.jsonl}; checkpoint: .../ckpt.pkl
# Stop: pkill -f "train.py --out_dir runs/<name>"
set -euo pipefail
cd "$(dirname "$0")"

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
VRAM_GB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 ))
RAM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))

case "$GPU" in
  *5090*) TAG=5090; SP=4096; TB=2048; BUF=3000000 ;;   # 32 GB VRAM
  *4070*) TAG=4070; SP=1024; TB=1024; BUF=1500000 ;;   # 12 GB VRAM
  *)      TAG=gpu
          if   [ "$VRAM_GB" -ge 30 ]; then SP=4096; TB=2048; BUF=3000000
          elif [ "$VRAM_GB" -ge 20 ]; then SP=2048; TB=2048; BUF=2000000
          else                             SP=1024; TB=1024; BUF=1500000; fi ;;
esac

# replay buffer costs ~8 KB/sample of host RAM; keep it under half of RAM
MAX_BUF=$(( RAM_GB * 1024 * 1024 / 8 / 2 ))
[ "$BUF" -gt "$MAX_BUF" ] && BUF=$MAX_BUF

OUT="runs/${TAG}-$(date +%m%d-%H%M)"
mkdir -p "$OUT"
echo "GPU: $GPU (${VRAM_GB} GB), RAM ${RAM_GB} GB -> selfplay_batch=$SP train_batch=$TB buffer=$BUF, out=$OUT"
setsid nohup python train.py \
  --selfplay_batch "$SP" --train_batch "$TB" --buffer_capacity "$BUF" --min_buffer $(( BUF / 15 )) \
  "$@" --out_dir "$OUT" > "$OUT/stdout.log" 2>&1 < /dev/null &
echo "started pid $!  (tail -f train/$OUT/log.jsonl)"
