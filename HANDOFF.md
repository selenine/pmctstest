# PMCTS chess: handoff (2026-12-25)

**Goal:** test one config. A small transformer (now **1.17M parameters**, user decision) is trained by self-play RL, then plays through a CUDA engine. Search (Particle MCTS, arXiv 2605.08982), move generation and inference all run on the GPU. It's evaluated with a fastchess SPRT against Stockfish. This is an experiment, not a submission, so keep things lean.

**Working rule:** the user has cleared the approach with the PMCTS author, and has said deviations from the paper or the JAX model are fine when they help. Follow their lead; flag concrete engineering problems.

**Status:** the whole stack is direct CUDA (`cuda/`), training included, built for the RTX 5090. PMCTS is used for self-play and the engine. The JAX/PGX code in `train/` is the reference the CUDA parts are checked against (its `ModelConfig` defaults match the CUDA build); its checkpoints convert with `tools/export_jax.py`. Nothing is trained yet, and the SPRT waits on a checkpoint and open decision 3.

## Quick start (RTX 5090; any sm_120 GPU with CUDA 13.4, the version tested)
```bash
sudo apt install g++-14              # nvcc 13 host compiler
make -C cuda -j                      # build/{test_chess,test_model,test_pmcts,train,uci}; model depth: make L=4 (default)
cuda/run.sh                          # detached training with this GPU's preset; extra flags override
tail -f cuda/runs/<gpu>-<date>/log.jsonl
```
- **Model size:** width 128 (fixed; heads of 32, MLP 2×), depth is a build parameter: `make L=…`. 128 × 4 layers = 1.17M parameters, of which 0.6M is the policy head. Changing the depth rebuilds everything; keep `train/model.py` `ModelConfig` in step for the JAX tools.
- **Preset** (`cuda/run.sh`, 5090): 4096 games, training batch 2048, 12M-sample replay buffer, training from 250K samples on; ~24 GB of the 32 GB. Everything, the replay buffer included, lives in VRAM.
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
- **Options:** Weights, Particles (in flight, 512), MinBatch (particles per round of backups, 32), Workers (SMs that evaluate; 0 = 15/16 of them), Sync (false; true = the paper's synchronous PMCTS with N = Particles), MaxNodes (0 = ~90% of free VRAM), MoveOverhead (50 ms), NNCache (20).
- **Search: continuous batching of particles** (the user's design, `pmcts::Flow`; like LLM decode batching). There are no iterations or cohorts: each particle selects, waits for its own evaluation, backs up and is replaced independently.
  - *Evaluation workers:* one persistent kernel, a block per SM. Each takes the next queued leaf, runs the whole network on it, writes value and legal-move priors, and flags it as landed. No launches, no batch to fill.
  - *Rounds:* a CUDA graph on the remaining SMs, relaunched back to back: collect (waits until MinBatch particles can progress) → backup → finalize → select → dedup → expand (queues new leaves). MinBatch exists because PMCTS self-normalises importance weights over the particles backed up together; very small batches make them meaningless.
  - A particle reaching a leaf that is still being evaluated waits there and is backed up with it.
  - The tree depends on the order in which evaluations land, so searches are **not reproducible**; Sync mode is.
  - While the workers are resident, nothing may wait for the whole device (`cudaDeviceSynchronize`, first use of a kernel): see `Flow::start`.
- **Time per move:** time left / 25 + 0.75 × increment, capped at a quarter of the time left. Tree reuse between moves.
- **Nodes:** `nodes`/`nps` in the info lines, and the `go nodes` limit, count tree nodes *traversed* by the particles during selection, root and stopping node included (user decision; ~13M/s at the defaults, ~6 per particle). The `string` part has `sims` (particle simulations), `evals` (network evaluations: value + policy; cache hits excluded), `tree` (nodes in the tree) and `cachehits`. `go nodes` may overshoot by a round or two.
- **Throughput** (startpos, 1 s, 1.17M net, untrained):

  | Particles / MinBatch | evals/s | nodes/s |
  |---|---|---|
  | 64 / 8 | 0.51M | 2.5M |
  | 64, Sync | 0.60M | 3.2M |
  | 128 / 16 | 0.88M | 4.9M |
  | 256 / 32 | 1.60M | 9.1M |
  | 256, Sync | 1.33M | 7.6M |
  | 512 / 32 (default) | 2.28M | 13.5M |
  | 512, Sync | 1.40M | 8.0M |
  | 1024 / 32 | 2.31M | 13.2M |

  (The earlier cohort pipeline did 0.51M evals/s with 512 in flight.) 512 saturates the evaluator; fewer in flight means fresher statistics per selection but less throughput. Below ~128, Sync is faster. The right point is an SPRT question.

## What's implemented (`cuda/`)
- **CUDA C++ API:** the code uses CCCL's `cuda::` runtime API (`stream`, `launch`, `buffer`, `copy_bytes`, hierarchy queries, `atomic_ref`); shared helpers are in `common.cuh`. The C API remains only where 13.4 has no counterpart: graphs, stack limit, free-memory query, copying a `__device__` symbol, cuBLASLt. All work goes on explicit streams, so nothing synchronizes implicitly. In tuned kernels use `block_thread()`, not `gpu_thread.rank_as<int>(cuda::block)` (6% slower training step).
- **`chess.cuh`:** PGX chess, host and device: move generation (serial, and a warp-parallel bitboard version of the rules used by expand; same moves in the same order), PGX move labels, the flip per ply, Zobrist hashing with the exported keys, terminal rules, the observation, game history, UCI/FEN. Replicates PGX's `INIT_ZOBRIST_HASH` quirk.
- **`model.cuh`** (training path; matches JAX):
  - The `train/model.py` transformer, forward and backward, flax parameter layout; dimensions from the build.
  - bf16 cuBLASLt GEMMs (fused bias/GELU epilogues, per-shape autotuning, one workspace per stream), fp32 residual, LayerNorm and heads.
  - Custom kernels: selective-RoPE position module (fwd/bwd), register-resident tensor-core attention, **tensor-core attention backward** (FlashAttention-2 style, movmatrix transposes; 1.5× faster training step than the SIMT one, kept as a reference behind `PMCTS_ATTN_BWD_SIMT=1`), fused residual + LayerNorm + position projection, loss, AdamW.
- **`netk.cuh`** (inference; self-play and engine): the whole network as one kernel, one block per position. Residual stream fp32 in registers, activations fp16 in shared memory, only weights are read from global memory (pre-packed for the tensor cores); fp16 GEMMs with fp16 accumulation, about twice as fast on this GPU as bf16 with fp32 accumulation and more accurate here. Policy logits are computed for legal moves only. `-DNK_PROF` prints cycles per phase in `test_model`.
- **`pmcts.cuh`:** batched PMCTS for G trees (select one warp per particle; dedup per tree; **expand one warp per leaf**, with lane-parallel move generation; evaluate; backup; finalize), tree reuse by GPU compaction (self-play: in place, only the trees that moved), asynchronous self-play step, playout-cap randomization, the NN cache (direct-mapped, keyed by the exact network input, versioned per weights), repetition counts bounded by the halfmove clock (exact: positions only recur within an irreversibility segment), and the engine's continuous batching (`Flow`).
- **`train.cu`**, **`uci.cu`:** as above.

## Verified (re-run after changes)
| Check | Command | Result |
|---|---|---|
| Chess vs PGX | `tools/pgx_parity.py gen --games 2048 --out D`; `cuda/build/test_chess D`; `tools/pgx_parity.py cmp --out D` | 0 mismatches (mask / observation / hash / terminal / reward) on GPU and CPU: 700K states earlier, 87K states (256 games) re-run 2026-12-25. Perft 1–5 correct. `test_chess` alone also compares the warp-parallel rules with the serial ones: 0 mismatches on 652K positions. |
| Move generation vs Stockfish | `cuda/build/test_chess --uci-dump > f`; `tools/uci_check.py f` | 6.4K positions identical to Stockfish `perft 1` (579 castling, 1004 promotions), earlier; not re-run on 2026-12-25 (Stockfish isn't on this machine; the serial generator it checks is unchanged). |
| Transformer vs JAX (1.17M) | `test_model --layout D`; `model_parity.py gen D`; `test_model D`; `model_parity.py cmp D` | Training path: logits 5.3e-3, all gradients 1.8e-2 (seed 0) / 6.3e-3 (seed 1) rel. to JAX-fp32; JAX-bf16: 5.7e-3 / 1.4e-2 / 1.3e-2. Inference (net kernel): logits 1.1e-3 (the removed bf16 multi-kernel path had 6.5e-3). |
| PMCTS vs CPU reference | `cuda/build/test_pmcts` | Independent double-precision Algorithm 2: same trees node for node at N = 1, 4, 16, fresh, after re-rooting and re-rooted + more (\|Δv\| < 1.2e-7); NN-cache hits keep it exact; Flow in Sync mode identical; continuous mode: every particle accounted for, nothing left pending, with and without NN-cache hits; bounded repetition counts = full walk on 24K deep-tree nodes; queued observations and cache keys = the serial code on 24K leaves. |
| Engine in play | `WEIGHTS=… TC=3+0.05 ROUNDS=1 tools/sprt.sh` | Earlier version: games through fastchess end normally. Not re-run with the new scheduler (no fastchess / Stockfish here); instead 106 moves over 3 games driven by python-chess were legal, on time, with tree reuse, and stop / infinite / full node pool / mate in 1 behave. |

## Measured on the RTX 5090 (1.17M model)
- **Inference:** 2.85M positions/s at batch 16K (the removed multi-kernel path did 0.89M). **Training step:** 15 ms at batch 2048 (136K samples/s).
- **Self-play,** 4096 games, playout-cap randomization:

  | Budget (full / cheap playouts) | plies/s | evals per move | samples/s | 40M samples |
  |---|---|---|---|---|
  | 600 / 100 (default) | 12.9K (was 3.6K) | ~195 | ~2.9K (est.) | ~4 h (est.; was ~12.5 h) |
  | 96 / 16 | 75K (was 23K) | 33 | ~12K (est.) | ~1 h (est.) |

  2.5M evals/s (was 0.73M). Estimates: 1/4 of the plies are samples, plus replay_ratio 4 at 136K samples/s of training.
- **Precision experiments** on the old multi-kernel path (9.9M model): FP8 and fp16-accumulate GEMMs gained ~4%, because that path was memory-bound; the net kernel is not, and does use fp16.

## Open decisions
1. **SPRT settings:** Stockfish version (16 installed, `/usr/games/stockfish`), threads, TC, opening book, elo0/elo1. A 1.17M network will be far below full-strength Stockfish: consider `SF_ELO`.
2. ~~Training length~~: **decided, 40M samples** (~4 h at 600/100 playouts, estimated).
3. **Replay window:** 12M samples (~30% of the 40M run). There is now room for ~10M more, but it's a training hyperparameter (staleness). Early on, training draws from all games so far, the untrained net's included.
4. **Engine Particles / MinBatch:** untuned; strength vs throughput is for the SPRT.
5. **Unconfirmed defaults** inherited from the JAX model: W/D/L value head, GELU, no final LayerNorm.

## Deviations (deliberate)
- **fp16 GEMMs and activations in inference** (fp32 residual); training uses bf16 GEMMs as in JAX.
- **Playout-cap randomization:** training samples come from full searches only.
- **Continuous batching** differs from the paper: particles are backed up in groups of whichever have landed, selection sees statistics without the particles in flight, and particles wait at pending leaves. Sync = true is the paper's algorithm.
- **Repetition counts** look back only within the halfmove-clock window (identical barring 64-bit hash collisions).
- **FEN ply** comes from the fullmove number (PGX's `from_fen` leaves it at 0), so ply/512 and the 512-ply draw match self-play.
- C++20 (nothing needed 23), `-ccbin g++-14`.

## Next steps
1. **Train:** `cuda/run.sh`; watch value loss, policy KL, decisive fraction, game length.
2. **SPRT:** settle the settings, then `tools/sprt.sh` on a checkpoint (fastchess commit 319f46b in `fastchess/`, gitignored; rebuild with `make -C fastchess -j`).
3. **Performance, if needed:**
   - Net kernel: ~176K cycles per position against ~71K of pure tensor-core time; attention and the GEMM load/issue phases are the rest.
   - Tree memory: edge pools are sized for 218 moves per node (`EC = NC·218`); sizing for the average would free several GB or allow bigger trees.
   - Engine with few particles in flight: limited by one evaluation (~60 µs) plus the round (~40 µs); expand and select are the longest kernels.
