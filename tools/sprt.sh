#!/usr/bin/env bash
# SPRT of the CUDA PMCTS engine against Stockfish or lc0 with fastchess (HANDOFF engine step 5).
#   WEIGHTS=cuda/runs/5090-xxxx/ckpt.bin tools/sprt.sh
# Settings (HANDOFF open decision 3: version, threads, TC and bounds are still to be agreed):
#   FASTCHESS  fastchess binary            (default: ./fastchess/fastchess, else fastchess on PATH)
#   STOCKFISH  Stockfish binary            (default: stockfish on PATH, else /usr/games/stockfish)
#   LC0_NET    play lc0 with this net instead of Stockfish (lc0 defaults otherwise)
#   LC0        lc0 binary                  (default: ../lc0/build/lc0)
#   MAX_NODES  engine tree capacity        (default: the engine's, ~90% of the free VRAM; 8000000 with lc0,
#              which needs VRAM of its own)
#   SF_THREADS Stockfish threads           (default 1)
#   SF_ELO     if set, UCI_LimitStrength + UCI_Elo (full strength otherwise)
#   TC         fastchess time control      (default 10+0.1)
#   PARTICLES  engine particles in flight  (default: the engine's, 512)
#   MINBATCH   engine particles per backup (default: the engine's, 32)
#   OPENINGS   EPD/PGN opening book        (default: none = every game from the start position)
#   ELO0/ELO1  SPRT bounds                 (default 0 / 10, alpha = beta = 0.05)
#   ROUNDS     maximum rounds (2 games each, colors swapped)   (default 10000)
# ENGINE overrides the engine command (default cuda/build/uci, e.g. a logging wrapper). An engine that crashes
# loses that game and is restarted (-recover): look for "disconnect" in the output.
# Concurrency is 1 so that one engine owns the GPU. PGN goes to runs/sprt-<date>.pgn; fastchess's
# resume file to runs/sprt-<date>.json (resume: fastchess -config file=runs/sprt-<date>.json).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${WEIGHTS:?set WEIGHTS to a PMCTSW1 checkpoint (cuda/runs/.../ckpt.bin or tools/export_jax.py output)}"
[ -f "$WEIGHTS" ] || { echo "no such file: $WEIGHTS" >&2; exit 1; }
if [ -z "${FASTCHESS:-}" ]; then
  if [ -x fastchess/fastchess ]; then FASTCHESS=$PWD/fastchess/fastchess; else FASTCHESS=fastchess; fi
fi
STOCKFISH=${STOCKFISH:-$(command -v stockfish || echo /usr/games/stockfish)}
TC=${TC:-10+0.1}
make -s -C cuda build/uci

OPP=(cmd="$STOCKFISH" name=stockfish)
SF_OPTS=(option.Threads="${SF_THREADS:-1}" option.Hash=64)
[ -n "${SF_ELO:-}" ] && SF_OPTS+=(option.UCI_LimitStrength=true option.UCI_Elo="$SF_ELO")
DESC="Stockfish (${SF_THREADS:-1} thread(s)${SF_ELO:+, Elo $SF_ELO})"
if [ -n "${LC0_NET:-}" ]; then
  [ -f "$LC0_NET" ] || { echo "no such file: $LC0_NET" >&2; exit 1; }
  NET=$(basename "$LC0_NET" .pb.gz)
  OPP=(cmd="$(realpath "${LC0:-../lc0/build/lc0}")" name="lc0-$NET")
  SF_OPTS=(option.WeightsFile="$(realpath "$LC0_NET")")
  DESC="lc0 $NET"
  MAX_NODES=${MAX_NODES:-8000000}
fi
BOOK=()
if [ -n "${OPENINGS:-}" ]; then
  case "$OPENINGS" in *.pgn) FMT=pgn ;; *) FMT=epd ;; esac
  BOOK=(-openings file="$OPENINGS" format=$FMT order=random)
fi
mkdir -p runs
RUN="runs/sprt-${NET:+$NET-}$(date +%m%d-%H%M)"
PGN="$RUN.pgn"
ENG_OPTS=(option.Weights="$(realpath "$WEIGHTS")")
[ -n "${PARTICLES:-}" ] && ENG_OPTS+=(option.Particles="$PARTICLES")
[ -n "${MAX_NODES:-}" ] && ENG_OPTS+=(option.MaxNodes="$MAX_NODES")
[ -n "${MINBATCH:-}" ] && ENG_OPTS+=(option.MinBatch="$MINBATCH")
echo "PMCTS (${PARTICLES:-512} in flight, $WEIGHTS) vs $DESC, tc $TC -> $PGN"
exec "$FASTCHESS" \
  -engine cmd="${ENGINE:-$PWD/cuda/build/uci}" name=pmcts "${ENG_OPTS[@]}" \
  -engine "${OPP[@]}" "${SF_OPTS[@]}" \
  -each proto=uci tc="$TC" \
  "${BOOK[@]}" -rounds "${ROUNDS:-10000}" -games 2 -repeat -concurrency 1 -recover \
  -sprt elo0="${ELO0:-0}" elo1="${ELO1:-10}" alpha=0.05 beta=0.05 \
  -pgnout file="$PGN" -config outname="$RUN.json"
