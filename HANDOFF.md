# PMCTS chess: handoff (2026-12-20)

**Goal:** test one config. A small transformer (now **1.17M parameters**, user decision) is trained by self-play RL, then plays through a CUDA engine. Search (Particle MCTS, arXiv 2605.08982), move generation and inference all run on the GPU. It's evaluated with a fastchess SPRT against Stockfish. This is an experiment, not a submission, so keep things lean.

**Working rule:** the user has cleared the approach with the PMCTS author, and has said deviations from the paper or the JAX model are fine when they help. Follow their lead; flag concrete engineering problems.

**Status:** the whole stack is direct CUDA (`cuda/`), training included, built for the RTX 5090. PMCTS is used for self-play and the engine. The JAX/PGX code in `train/` is the reference the CUDA parts are checked against (its `ModelConfig` defaults match the CUDA build); its checkpoints convert with `tools/export_jax.py`. Nothing is trained yet, and the SPRT waits on a checkpoint and open decision 3.

## Quick start (RTX 5090; any sm_120 GPU with CUDA ≥ 12.8)
```bash
sudo apt install g++-14              # nvcc 13 host compiler
make -C cuda -j                      # build/{test_chess,test_model,test_pmcts,train,uci}; model size: make D=128 L=4 (default)
cuda/run.sh                          # detached training with this GPU's preset; extra flags override
tail -f cuda/runs/<gpu>-<date>/log.jsonl
```
- **Model size** is a build parameter: `make D=… L=…` (width 128 or 256, heads of 32, MLP 2×). 128 × 4 layers = 1.17M parameters, of which 0.6M is the policy head. Changing it rebuilds everything; keep `train/model.py` `ModelConfig` in step for the JAX tools.
- **Preset** (`cuda/run.sh`, 5090): 4096 games, training batch 2048, 12M-sample replay buffer, training from 250K samples on; ~30 GB of the 32 GB. Everything, the replay buffer included, lives in VRAM.
- **Stop:** kill the printed pid. **Resume:** `cuda/run.sh --resume cuda/runs/<name>/ckpt.bin` (weights, AdamW state, step, sample count; the replay buffer refills).
- **Start from a JAX checkpoint:** `tools/export_jax.py ckpt.pkl w.bin` then `--init w.bin`, or `--opt` then `--resume`.
- **Smoke test (~1 min):**
  ```bash
  cuda/build/train --games 256 --iters 24 --cheap_iters 4 --seg_len 16 --min_buffer 2000 --train_batch 256 --max_segments 12 --buffer_capacity 200000 --out_dir runs/smoke
  ```
- **Search flags:** `--particles` (N, 4), `--iters` (M, 150: 600 playouts per full search), `--full_prob` (0.25), `--cheap_iters` (25: 100 playouts), `--eta` (1.5), `--random_plies` (8), `--nncache` (log2 entries, 20; 0 = off).
- **Training flags:** `--seg_len` (32), `--replay_ratio` (4), `--lr` (5e-4), `--warmup_steps` (2000), `--weight_decay` (0.01), `--grad_clip` (1), `--total_samples` (40M), `--ckpt_every_s` (1800), `--seed`, `--max_segments`.
- **Log line per segment:** buffer, samples, new, plies/s, evals/s, evals per ply, `full` (fraction of full searches), `reused` (share of the search budget inherited from the previous move's tree), `cache_hit`, games, average length, decisive fraction; when training: policy loss, policy KL to the target, value loss, grad norm.

## How self-play training works
- 4096 games run at once, one PMCTS tree each, asynchronously: every step does one PMCTS iteration on every tree. A tree whose root has received its budget of particle passes plays its move, re-roots on the chosen child (its subtree and statistics are kept: tree reuse, KataGo-style visit cap) and goes on; a finished game is labelled and replaced in its slot. New roots are evaluated in the same batch as everyone's leaves.
- **Playout-cap randomization (KataGo):** a move is a full search (600 playouts) with probability 0.25 and only those moves become training samples; the rest get 100 playouts and are played unrecorded. More games, and so more independent value targets, per GPU-hour.
- **A sample** is one recorded position: the network input (8-ply history), π_search at the root (top 64 moves) and, once the game ends, W/D/L from that position's side to move (from its own ply, since unrecorded moves leave gaps).
- Every segment (~32 moves per game), `replay_ratio × new samples / batch` optimizer steps run on uniform draws from the ring buffer; then the NN cache is invalidated (new weights).

## Engine
```bash
cuda/build/uci                       # UCI
WEIGHTS=cuda/runs/<name>/ckpt.bin tools/sprt.sh   # fastchess in fastchess/
```
- **Options:** Weights, Particles (cohort size, 64), Cohorts (in flight, 8), EvalBatch (128), EvalStreams (4), MaxNodes (0 = ~90% of free VRAM, ~16M nodes), MoveOverhead (50 ms), NNCache (20).
- **Search: the cohort pipeline** (the agreed continuous-batching design, `pmcts::Pipeline`). Cohorts of C particles, at most K in flight: cohort j is selected only after cohort j−K is backed up. New leaves of all cohorts go into one evaluation queue; a forward of exactly EvalBatch leaves runs as soon as that many are queued (CUDA graph per size and stream, on EvalStreams streams); when a cohort is due and some of its leaves are still queued, they are flushed in a smaller forward. A leaf whose evaluation is in flight is *pending*: later particles stop there and are backed up as duplicates of it. Tree updates run in a fixed order on one stream, so a search is reproducible. K = 1 is the paper's synchronous PMCTS (checked node for node).
- **Time per move:** time left / 25 + 0.75 × increment, capped at a quarter of the time left. Tree reuse between moves.
- **Nodes:** `nodes`/`nps` in the info lines, and the `go nodes` limit, count tree nodes *traversed* by the particles during selection, root and stopping node included (user decision; ~2.7M/s at the defaults, ~5.5 per particle). The `string` part has `sims` (particle simulations), `evals` (network evaluations), `tree` (nodes in the tree) and `cachehits`. `go nodes` may overshoot by a cohort or two.
- **Throughput** (startpos, 2 s, 1.17M net):

  | Particles × Cohorts, EvalBatch | cohorts/s | evals/s |
  |---|---|---|
  | 64 × 1 (synchronous) | 4.4K | 145K |
  | 256 × 1 (synchronous) | 3.5K | 463K |
  | 16 × 32, 128 | 19K | 158K |
  | 64 × 8, 128 (default) | 15.5K | 510K |
  | 128 × 8, 256 | 11K | 728K |

  Smaller cohorts make the search more sequential (better per evaluation) at lower throughput; the right point is an SPRT question.

## What's implemented (`cuda/`)
- **`chess.cuh`:** PGX chess, host and device: move generation (per-square generator shared by the serial and the warp-cooperative versions), PGX move labels, the flip per ply, Zobrist hashing with the exported keys, terminal rules, the observation, game history, UCI/FEN. Replicates PGX's `INIT_ZOBRIST_HASH` quirk.
- **`model.cuh`** (training path; matches JAX):
  - The `train/model.py` transformer, forward and backward, flax parameter layout; dimensions from the build.
  - bf16 cuBLASLt GEMMs (fused bias/GELU epilogues, per-shape autotuning, one workspace per stream), fp32 residual, LayerNorm and heads.
  - Custom kernels: selective-RoPE position module (fwd/bwd), register-resident tensor-core attention, **tensor-core attention backward** (FlashAttention-2 style, movmatrix transposes; 1.5× faster training step than the SIMT one, kept as a reference behind `PMCTS_ATTN_BWD_SIMT=1`), fused residual + LayerNorm + position projection, loss, AdamW.
- **`fused.cuh`** (inference path; self-play and engine): **bf16 residual stream** (user decision); out-projection + residual + LayerNorm 2 in one GEMM epilogue; down-projection + residual + next layer's LayerNorm 1 + l2-normaliser + position projection (fp32, as in JAX) in another; the position module fused into attention (one block per position); the last layer runs only on the two head rows.
- **`pmcts.cuh`:** batched PMCTS for G trees (select one warp per particle; dedup per tree; **expand one warp per leaf**, with lane-parallel move generation; evaluate; backup; finalize), tree reuse by GPU compaction, asynchronous self-play step, playout-cap randomization, the NN cache (direct-mapped, keyed by the exact network input, versioned per weights), evaluation in ≤16K-position forwards, repetition counts bounded by the halfmove clock (exact: positions only recur within an irreversibility segment), and the engine's cohort pipeline.
- **`train.cu`**, **`uci.cu`:** as above.

## Verified (re-run after changes)
| Check | Command | Result |
|---|---|---|
| Chess vs PGX | `tools/pgx_parity.py gen --games 2048 --out D`; `cuda/build/test_chess D`; `tools/pgx_parity.py cmp --out D` | 0 mismatches (mask / observation / hash / terminal / reward) on GPU and CPU: 700K states earlier, 87K states (256 games) re-run after the generator refactor. Perft 1–5 correct. |
| Move generation vs Stockfish | `cuda/build/test_chess --uci-dump > f`; `tools/uci_check.py f` | 6.4K positions identical to Stockfish `perft 1` (579 castling, 1004 promotions), after the refactor. |
| Transformer vs JAX (1.17M) | `test_model --layout D`; `model_parity.py gen D`; `test_model D`; `model_parity.py cmp D` | Training path: logits 5.3e-3, all gradients 1.8e-2 (seed 0) / 6.3e-3 (seed 1) rel. to JAX-fp32; JAX-bf16: 5.7e-3 / 1.4e-2 / 1.3e-2. Fused inference (bf16 residual): logits 6.5e-3. |
| PMCTS vs CPU reference | `cuda/build/test_pmcts` | Independent double-precision Algorithm 2: same trees node for node at N = 1, 4, 16, fresh, after re-rooting and re-rooted + more (\|Δv\| < 1.2e-7); NN-cache hits keep it exact; pipeline K = 1 identical; pipeline K = 4 reproducible with every particle accounted for; bounded repetition counts = full walk on 16K deep-tree nodes. |
| Engine in play | `WEIGHTS=… TC=3+0.05 ROUNDS=1 tools/sprt.sh` | Games through fastchess end normally (no illegal moves, no time losses). |

## Measured on the RTX 5090 (1.17M model)
- **Inference** (fused path): 859K positions/s at batch 16K (the 9.9M model managed 73K → 94K after the fusion work). **Training step:** 15 ms at batch 2048 (136K samples/s).
- **Self-play,** 4096 games, playout-cap randomization:

  | Budget (full / cheap playouts) | plies/s | evals per move | samples/s | 40M samples |
  |---|---|---|---|---|
  | 600 / 100 (default) | 3.6K | ~195 | ~0.9K | ~12.5 h |
  | 96 / 16 | 23K | 33 | 5.4K | ~2.3 h |

  Self-play is ~90% network time; the GPU is busy ~97% of the wall time. More games barely help (+4% at 16K games): the evaluator is saturated.
- **Precision experiments** (9.9M model): FP8 and fp16-accumulate GEMMs gained ~4% and were dropped.

## Open decisions
1. **SPRT settings:** Stockfish version (16 installed, `/usr/games/stockfish`), threads, TC, opening book, elo0/elo1. A 1.17M network will be far below full-strength Stockfish: consider `SF_ELO`.
2. ~~Training length~~: **decided, 40M samples** (~12.5 h at 600/100 playouts).
3. **Replay window:** 12M samples (~30% of the 40M run) fills the VRAM; it's also a training hyperparameter (staleness). Early on, training draws from all games so far, the untrained net's included.
4. **Engine cohort size / depth** (Particles, Cohorts, EvalBatch): untuned; strength vs throughput is for the SPRT.
5. **Unconfirmed defaults** inherited from the JAX model: W/D/L value head, GELU, no final LayerNorm.

## Deviations (deliberate)
- **bf16 residual in inference** (self-play and engine); training keeps JAX's fp32 residual.
- **Playout-cap randomization:** training samples come from full searches only.
- **Pipeline K > 1** differs from the paper: selection sees statistics up to K−1 cohorts stale, and particles stop at pending leaves.
- **Repetition counts** look back only within the halfmove-clock window (identical barring 64-bit hash collisions).
- **FEN ply** comes from the fullmove number (PGX's `from_fen` leaves it at 0), so ply/512 and the 512-ply draw match self-play.
- C++20 (nothing needed 23), `-ccbin g++-14`.

## Next steps
1. **Train:** `cuda/run.sh`; watch value loss, policy KL, decisive fraction, game length.
2. **SPRT:** settle the settings, then `tools/sprt.sh` on a checkpoint (fastchess commit 319f46b in `fastchess/`, gitignored; rebuild with `make -C fastchess -j`).
3. **Performance, if needed:**
   - Inference at width 128 is memory-bound (~1 KB per token row per layer kernel); a whole-network fused kernel per position block (activations in shared memory, weights from L2) is the next large step (~2× on the evaluator).
   - Tree memory: edge pools are sized for 218 moves per node (`EC = NC·218`); sizing for the average would free several GB or allow bigger trees.
   - Engine: per-cohort host overhead (~60 µs) caps small cohorts; a step graph or a persistent tree kernel would lift it.
