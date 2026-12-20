# PMCTS chess: handoff (2026-12-20)

**Goal:** test one config. A ~10M-parameter transformer is trained by self-play RL in JAX/PGX, then plays through a CUDA C++23 engine where search (Particle MCTS, arXiv 2605.08982), move generation and inference all run on the GPU. It's evaluated with a fastchess SPRT against Stockfish. This is an experiment, not a submission, so keep things lean.

**Working rule:** the user has cleared the approach with the PMCTS author. Follow their lead and don't re-argue feasibility; do flag concrete engineering problems.

## Training: quick start
```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r train/requirements.txt   # driver older than CUDA 13? use jax[cuda12]==0.12.1
python train/model.py                    # expect "params: 9.89M"
train/run.sh                             # detached run with this GPU's preset; extra flags override
tail -f train/runs/<gpu>-<date>/log.jsonl
```
- **Presets in `train/run.sh`:**
  - 4070: 1024 self-play games, training batch 1024, 1.5M-position buffer.
  - 5090: 4096 games, batch 2048, 3M buffer.
  - Other GPUs are sized by VRAM. The buffer is capped at half of host RAM (~8 KB per position).
- **The 5090's 4096 games is an estimate (~20 GB).** If it runs out of memory, use `train/run.sh --selfplay_batch 2048`.
- **Stop** with `pkill -f "train.py --out_dir runs/<name>"`. Resume with `--resume runs/<name>/ckpt.pkl`. Resume restores weights, optimizer state and step; the replay buffer refills from scratch.
- **Smoke test (~3 min):**
  ```bash
  cd train && python train.py --selfplay_batch 64 --num_simulations 4 --considered_actions 4 --seg_len 64 --min_buffer 100 --train_batch 64 --max_segments 10 --out_dir runs/smoke
  ```
- **Measured on the 4070:**
  - Self-play runs at **319 positions/s** (1024 games, 24 simulations), about 1.15M positions/hour. Training steps should cut that to roughly 0.85M new positions/hour.
  - That puts the 80M-position target at about **4 days on the 4070**, versus roughly **1 day on a 5090** (~3.5× the compute and bandwidth; not yet measured there).
  - Lower `--total_samples` for a quicker look.
  - Compilation takes about 40 s before the first segment.

## What's implemented
- **`train/model.py`:**
  - Vanilla transformer: d 256, 16 layers, 8 heads × 32, MLP 2× GELU.
  - Pre-norm LayerNorm × 1/√layer (LayerNorm Scaling), no final LayerNorm.
  - Input is PGX's 8×8×119 observation, one token per square, plus learnable VAL and POL tokens. POL → 4672 PGX move logits; VAL → W/D/L softmax.
  - Positions use Selective RoPE adapted to the board. Rotation angles come from the tokens (low-rank projection → 3×3 depthwise conv → SiLU → sigmoid gate), with running sums along rows for half of each head's rotation pairs and along columns for the other half. Decay comes from per-head forget gates (running sums of −log f give an attention bias of −|ΔΛx| − |ΔΛy|). VAL/POL are not rotated or decayed.
  - bf16 matrix multiplies, fp32 everywhere else.
- **`train/train.py`:**
  - Self-play is PGX chess with mctx Gumbel MuZero: 24 simulations, 8 considered moves, first 8 plies sampled.
  - Games run continuously in 32-ply segments. Finished games become samples: policy target = the Gumbel improved policy (top 64), value = the game's W/D/L from the mover's side.
  - Host-RAM replay buffer; AdamW at 5e-4 with warmup; each sample trained on ~4 times; target 80M positions.
  - Checkpoint every 30 min.
- **Verified:**
  - Unit check of the value targets (W/D/L alternate correctly back through each game).
  - Tiny end-to-end smoke test.
  - Forward pass: 99 ms per 1024 positions on the 4070.

## Open decisions
1. **Self-play search.** Training uses mctx Gumbel MCTS, not PMCTS. Using PMCTS in training means writing Algorithm 2 in JAX; there's no official code. The paper's AlphaZero experiment (N=4 particles, M=24, η=1.5) beat Gumbel MCTS in sample efficiency, at 4× the evaluations per move.
2. **Unconfirmed defaults:** W/D/L value head, GELU, no final LayerNorm.
3. **SPRT settings:** Stockfish version, threads, time control, elo0/elo1.

## Engine (not started): agreed design
- **One persistent kernel.**
  - Block 0 is the tree worker and the only writer of the tree: it samples particles, claims leaves, and finishes cohorts.
  - The other blocks evaluate: take a leaf from a GPU ring buffer, apply the move, generate moves, encode the PGX observation, run the whole transformer for 1–2 positions, and write priors and value.
  - Weights (~20 MiB FP16) stay in L2.
- **Continuous batching:** cohorts of C particles, each one PMCTS iteration, with K in flight; evaluators take leaves from any cohort. Cohort j is selected only after cohort j−K is backed up. That's deterministic, and K=1 is exactly the paper's synchronous PMCTS. Start with C=64, K=4.
- **PMCTS maths:**
  - Sample from π̂ ∝ π^(1/1.5), multiplying the weight by π/π̂. π is the regularised improved policy with β = (50 + max visits)·0.1 on completed, normalised Q values (mctx semantics).
  - Merging duplicate particles is a per-leaf count, and the post-expansion reweighting factor applies to the merged leaf.
  - Backup: one upward walk per unique leaf, carrying only the weight accumulated below each node and atomically adding (w, w·ν, w²) to per-node sums S₁, S₂, S₃. Then ν = S₂/S₁ and ESS = S₁²/S₃; v += (ν − v)·ESS/(M + ESS) and M += ESS.
  - Root move: argmax of the improved policy over visited moves.
- **The encoder must match PGX exactly** (`pgx/_src/games/chess.py`):
  - Squares numbered by file (a1=0, a2=1); the board is flipped to the side to move every ply.
  - Move label = from·73 + plane (e2e4 = 2426; castling 2364 and 2367).
  - Observation is `rot90(board)`; 8 history slots × (12 piece planes, rep0, rep1), then color, ply/512, 4 castling planes, halfmove/100.
  - Empty history slots have rep0 = 1.
  - The en-passant square is set after every double push and is part of the hash.
  - Hash keys come from `jax.random` seed 12345: export them, don't regenerate.
  - The game is a draw at ply 512.
  - Check by replaying random PGX games on the GPU and comparing masks, observations and hashes.
- **Toolchain:** with nvcc 13, C++23 needs `-ccbin g++-14` (it's silently ignored under gcc 13). Use `<cuda/std/bit>` in device code. The 5090 is sm_120 and needs nvcc ≥ 12.8.
- **Next steps:**
  1. Weight export.
  2. Move generation and encoder, with a PGX parity check.
  3. CUDA transformer, checked against JAX.
  4. PMCTS pipeline.
  5. Minimal UCI wrapper, then `fastchess ... -sprt elo0=0 elo1=10 alpha=0.05 beta=0.05` against Stockfish, with concurrency 1 so one engine owns the GPU.
