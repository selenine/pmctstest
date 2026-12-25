#!/usr/bin/env bash
# SPRTs against lc0 with stronger and stronger nets, until the first one that is not passed.
#   WEIGHTS=cuda/runs/5090-xxxx/ckpt.bin tools/lc0_ladder.sh [net.pb.gz ...]     # weakest first
# Bounds default to -10 / 0 (normalised Elo): passed when H1 (not weaker than the net) is accepted; H0
# (weaker) or no decision after ROUNDS ends the ladder. A one-sided rung takes ~150 games, a close one
# can take thousands. Other settings as in tools/sprt.sh. Results: runs/ladder-<date>/.
set -uo pipefail
cd "$(dirname "$0")/.."
export ELO0=${ELO0:--10} ELO1=${ELO1:-0} ROUNDS=${ROUNDS:-10000}
N=${LC0_NETS:-../lc0/nets}
NETS=("$@")
[ $# -gt 0 ] || NETS=($N/maia-1100.pb.gz $N/maia-1900.pb.gz $N/ld2.pb.gz $N/744706.pb.gz $N/t1-256x10.pb.gz \
                      $N/t1-512x15.pb.gz $N/t3-512x15.pb.gz $N/bt3-768.pb.gz $N/bt4-it332.pb.gz)
OUT=runs/ladder-$(date +%m%d-%H%M)
mkdir -p "$OUT"
for net in "${NETS[@]}"; do
  name=$(basename "$net" .pb.gz)
  LC0_NET=$net bash tools/sprt.sh > "$OUT/$name.log" 2>&1 < /dev/null
  crashes=$(grep -ciE "Finished game.*(disconnect|stall)" "$OUT/$name.log")
  [ "$crashes" = 0 ] || echo "note: $crashes game(s) of $name ended by a crash" | tee -a "$OUT/summary.txt"
  score=$(grep -E "^(Elo|Games|LLR)" "$OUT/$name.log" | tail -3 | tr '\n' ' ')
  if grep -q "H1 was accepted" "$OUT/$name.log"; then echo "PASS $name | $score" | tee -a "$OUT/summary.txt"; continue; fi
  if grep -q "H0 was accepted" "$OUT/$name.log"; then r=FAIL; else r="UNDECIDED or error (see $OUT/$name.log)"; fi
  echo "$r $name | $score" | tee -a "$OUT/summary.txt"
  break
done
echo "ladder finished $(date)" | tee -a "$OUT/summary.txt"
