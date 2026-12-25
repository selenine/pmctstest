// Batched Particle MCTS (arXiv 2605.08982, Algorithm 2) on the GPU, for G independent trees.
//
// One iteration (all trees at once):
//   select   one warp per particle. From the root, sample a ~ pihat ∝ pi^(1/eta) (Gumbel-max),
//            record the ratio pi(a)/pihat(a), stop at an unexpanded edge (new leaf) or a terminal
//            node. pi is the regularised improved policy (mctx semantics):
//              pi ∝ exp(log prior + beta * qhat),  beta = (c_visit + max_a M(s,a)) * c_scale,
//              qhat = min-max normalised completed Q (unvisited edges take v_mix).
//   dedup    per tree: particles with the same leaf merge into one unique leaf with a count;
//            each new leaf gets a node.
//   expand   one warp per new node: play the move, terminal test (PGX rules incl. repetition
//            against the path and the game history), legal moves, compact observation.
//   forward  batched network evaluation of all new non-terminal nodes; priors -> log-softmax over
//            the node's legal moves, value = P(W) - P(L). New nodes start with v = value, M = 1.
//   backup   one warp per unique leaf: post-expansion reweighting of the last factor
//            (pi_{i+1}(a_T)/pi_i(a_T), pi_{i+1} computed on the tree after expansion; no
//            correction for terminal arrivals), then one upward walk carrying only the weight
//            accumulated below each node (common prefixes cancel in the per-node normalisation)
//            and atomically adding (w, w*nu, w^2) to S1, S2, S3; nu flips sign each ply and adds
//            the reward of the move into the child.
//   finalize per touched node: nu = S2/S1, ESS = S1^2/S3, v += (nu - v) * ESS / (M + ESS), M += ESS.
// After M iterations the root's pi (= pi_search, the policy target) is read out; the move is
// sampled from pi_search for the first plies, else argmax of pi restricted to visited edges.
//
// Tree reuse (self-play and engine): every node counts the particles that passed through it
// (npass). A move's budget is N*M particles through the root, the same as M fresh iterations; after
// a move the chosen child's subtree becomes the new tree with all its statistics, and only the
// missing particles are searched (KataGo-style visit cap). Re-rooting is a GPU compaction (mark the
// subtree, prefix sums, scatter): in place through a few scratch trees in self-play, where only the
// trees that moved are touched; into a second buffer set for the engine's one big tree. Self-play runs the G trees
// asynchronously: each step does one iteration on every tree; a tree that has reached its budget
// first plays its move, re-roots and goes on, so the evaluation batch stays full.
#pragma once
#include <cuda_fp16.h>
#include <climits>
#include <optional>
#include <vector>
#include <cub/block/block_scan.cuh>
#include "chess.cuh"
#include "common.cuh"
#include "netk.cuh"

namespace pmcts {
using namespace chess;

constexpr int MAXD = 128;  // max particle path length
constexpr int LE = 8;      // edges per lane (32 * 8 = 256 >= 218)
constexpr int POL_K = model::POL_K;
constexpr int CACHE_MOVES = 218;  // max legal moves: priors per NN-cache entry

struct Config {
  int N = 4;                // particles per iteration
  int M = 24;               // iterations per move
  float eta = 1.5f;         // proposal temperature: pihat ∝ pi^(1/eta)
  float c_visit = 50.f;
  float c_scale = 0.1f;
};

struct Sample {  // replay / staging record (800 bytes)
  ObsC obs;
  int16_t pidx[POL_K];
  __half pval[POL_K];
  int8_t wdl;     // 0 win, 1 draw, 2 loss (side to move)
  int8_t pad[15];
};
static_assert(sizeof(Sample) == 800, "Sample layout");

struct Trees {
  int G, NC, EC, P;  // trees, nodes / tree, edges / tree, particles (G * N)
  // nodes [G * NC]
  int* parent;
  int* edge0;
  int16_t* nedge;
  int16_t* depth;
  uint8_t* term;
  float *reward, *v, *Mm, *vraw, *S1, *S2, *S3;
  int* touched;
  int* npass;      // particles that passed through the node (tree-reuse budget)
  Pos* pos;
  // edges [G * EC]
  int16_t* eact;
  float* elogp;
  int* echild;
  int *nnodes, *nedges, *full;  // [G]
  int* wait;       // [G] root queued for evaluation in this step (self-play)
  int budget;      // particles through the root per move (INT_MAX: unlimited)
  // playout-cap randomization (self-play): each move is a full search (budget, recorded as a
  // training sample) with probability full_prob, else a cheap one (budget_cheap, not recorded)
  int budget_cheap;
  float full_prob;
  int* tbud;       // [G] budget of the current move
  int* nrec;       // [G] samples recorded in the current game
  // particles [P]
  int* pnode;      // [P * MAXD]
  int16_t* pedge;  // [P * MAXD] (edge index within the node)
  float* pratio;   // [P * MAXD]
  int* plen;       // [P]
  int* pkind;      // [P]: 0 new edge, 1 terminal node, 2 invalid, 3 pending leaf (Flow), -1 free slot (Flow)
  float* ppi;      // [P]: pi_i(a_T) of the last step
  // unique leaves [P]
  int* uq_part;
  int* uq_count;
  int* uq_node;    // new node (local) or -1
  // evaluation slots [P + G]
  int* ev_tree;
  int* ev_node;
  ObsC* ev_obs;
  uint64_t* ev_key; // [slots] cache key of the evaluated observation
  // Flow (engine, G = 1): a particle array index is a slot that is refilled as soon as its particle
  // is backed up; fslot != null switches select_k / expand_k to it
  int* fslot;                 // [P] free slots of this round, ascending
  int* nsel;                  // [0] free slots, [1] particles to start in this round
  long long* started;         // particles started so far
  int* pleaf;                 // [P] leaf node of the particle in flight
  int* evdone;                // [P] the slot's evaluation has landed
  int* evq;                   // ring [qmask + 1] of slots with a leaf to evaluate (-1: empty)
  unsigned long long* qtail;  // leaves queued so far
  int qmask;
  uint64_t* rseed;            // selection seed counter
  float fake_sharp;           // tests: logit scale of the stand-in evaluator (1 = the reference's)
  unsigned long long* trav;   // if set: += nodes traversed by the particles (selection visits)
  int* counters;   // [0] uniques, [1] evals, [2] touched count, [3] moves played (self-play step)
  // NN cache: direct-mapped, keyed by a 64-bit hash of the exact network input (ObsC), entries of
  // older weights versions are misses. cache_mask < 0: disabled.
  long cache_mask;
  uint32_t cache_version;
  uint64_t* ckey;
  uint32_t *cver, *ctag;
  float* cval;
  int16_t* cn;
  float* clp;      // [entries * CACHE_MOVES] log-priors in the node's edge order
  unsigned long long* cache_hits;
  int* touch_list; // [P * MAXD] global node ids
  GameHist* games; // [G] game (history before the root)
};

// the per-node and per-edge arrays that survive between iterations (double-buffered for re-rooting)
struct NodeBufs {
  int* parent;
  int* edge0;
  int16_t* nedge;
  int16_t* depth;
  uint8_t* term;
  float *reward, *v, *Mm, *vraw;
  int* npass;
  Pos* pos;
  int16_t* eact;
  float* elogp;
  int* echild;
};
inline NodeBufs get_bufs(const Trees& T) {
  return {T.parent, T.edge0, T.nedge, T.depth, T.term, T.reward, T.v, T.Mm, T.vraw, T.npass, T.pos, T.eact, T.elogp, T.echild};
}
inline void set_bufs(Trees& T, const NodeBufs& b) {
  T.parent = b.parent; T.edge0 = b.edge0; T.nedge = b.nedge; T.depth = b.depth; T.term = b.term;
  T.reward = b.reward; T.v = b.v; T.Mm = b.Mm; T.vraw = b.vraw; T.npass = b.npass; T.pos = b.pos;
  T.eact = b.eact; T.elogp = b.elogp; T.echild = b.echild;
}
inline NodeBufs alloc_bufs(DeviceMemory& mem, long NN, long NE) {
  NodeBufs b;
  b.parent = mem.alloc<int>(NN); b.edge0 = mem.alloc<int>(NN); b.nedge = mem.alloc<int16_t>(NN); b.depth = mem.alloc<int16_t>(NN);
  b.term = mem.alloc<uint8_t>(NN); b.reward = mem.alloc<float>(NN); b.v = mem.alloc<float>(NN); b.Mm = mem.alloc<float>(NN);
  b.vraw = mem.alloc<float>(NN); b.npass = mem.alloc<int>(NN); b.pos = mem.alloc<Pos>(NN);
  b.eact = mem.alloc<int16_t>(NE); b.elogp = mem.alloc<float>(NE); b.echild = mem.alloc<int>(NE);
  return b;
}

// ------------------------------------------------------------------ helpers

HD uint64_t mix64(uint64_t x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27; x *= 0x94d049bb133111ebull;
  x ^= x >> 31;
  return x;
}
HD float uniform01(uint64_t k) {  // (0, 1)
  return ((mix64(k) >> 40) + 0.5f) * (1.f / 16777216.f);
}

HD uint64_t select_key(uint64_t seed, int pidx, int d, int e) {
  return seed ^ ((uint64_t)pidx << 40) ^ ((uint64_t)d << 32) ^ ((uint64_t)e << 16) ^ 0x9e3779b97f4a7c15ull;
}

// deterministic stand-in for the network (search tests)
HD float fake_logit(uint64_t h, int a) {
  return ((mix64(h ^ ((uint64_t)a * 0x9e3779b97f4a7c15ull)) >> 40) * (1.f / 16777216.f) - 0.5f) * 4.f;
}
HD float fake_value(uint64_t h) { return ((mix64(h ^ 0x5bd1e995ull) >> 40) * (1.f / 16777216.f)) * 1.6f - 0.8f; }

__device__ __forceinline__ float wsum(float v) { return model::warp_sum(v); }
__device__ __forceinline__ float wmax(float v) { return model::warp_max(v); }
__device__ __forceinline__ float wmin(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fminf(v, cuda::device::warp_shuffle_xor(v, o).data);
  return v;
}

// Improved-policy logits of `node` (local id in tree g) for the edges this lane holds
// (e = lane + 32 k). Invalid slots get -inf. Returns logsumexp over edges via *lse.
// Also returns per-edge visited flags.
__device__ void node_logits(const Trees& T, const Config& C, int g, int node, int lane, float* l, bool* vis,
                            float* lse) {
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  const int n = T.nedge[nb + node], e0 = T.edge0[nb + node];
  float lp[LE], q[LE];
  float sumM = 0.f, maxM = 0.f, wq = 0.f, sp = 0.f;
#pragma unroll
  for (int k = 0; k < LE; k++) {
    const int e = lane + 32 * k;
    lp[k] = -INFINITY;
    q[k] = 0.f;
    vis[k] = false;
    if (e < n) {
      lp[k] = T.elogp[eb + e0 + e];
      const int ch = T.echild[eb + e0 + e];
      if (ch >= 0) {
        const float mc = T.Mm[nb + ch];
        q[k] = T.reward[nb + ch] - T.v[nb + ch];
        vis[k] = mc > 0.f;
        sumM += mc;
        maxM = fmaxf(maxM, mc);
        if (vis[k]) {
          const float p = fmaxf(__expf(lp[k]), 1.17549435e-38f);
          wq += p * q[k];
          sp += p;
        }
      }
    }
  }
  sumM = wsum(sumM);
  maxM = wmax(maxM);
  wq = wsum(wq);
  sp = wsum(sp);
  const float vmix = (T.vraw[nb + node] + (sp > 0.f ? sumM * wq / sp : 0.f)) / (sumM + 1.f);
  float qmin = INFINITY, qmax = -INFINITY;
#pragma unroll
  for (int k = 0; k < LE; k++) {
    if (lane + 32 * k < n) {
      if (!vis[k]) q[k] = vmix;
      qmin = fminf(qmin, q[k]);
      qmax = fmaxf(qmax, q[k]);
    }
  }
  qmin = wmin(qmin);
  qmax = wmax(qmax);
  const float inv = 1.f / fmaxf(qmax - qmin, 1e-8f);
  const float beta = (C.c_visit + maxM) * C.c_scale;
  float mx = -INFINITY;
#pragma unroll
  for (int k = 0; k < LE; k++) {
    l[k] = lane + 32 * k < n ? lp[k] + beta * (q[k] - qmin) * inv : -INFINITY;
    mx = fmaxf(mx, l[k]);
  }
  mx = wmax(mx);
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < LE; k++) s += lane + 32 * k < n ? __expf(l[k] - mx) : 0.f;
  *lse = mx + __logf(wsum(s));
}

// ------------------------------------------------------------------ per-move setup

__global__ void reset_trees_k(Trees T) {
  const int g = cuda::gpu_thread.rank_as<int>(cuda::grid);
  if (g >= T.G) return;
  T.nnodes[g] = 1;
  T.nedges[g] = 0;
  T.full[g] = 0;
  T.wait[g] = 0;
}

// hs[i]: hash of the position i plies before `node` (0 if before the game history); cnt[i]: its
// number of occurrences in the whole history up to node (the path root..node, then the game before
// the root). A position can only recur within its irreversibility segment, so the walk up the tree
// stops after max_i(i + halfmove_i) + 1 plies instead of chasing parents to the root (deep engine
// trees); the game history before the root is contiguous and scanned when the walk reaches it.
__device__ void history_counts(const Trees& T, int g, int node, uint64_t* hs, int* cnt) {
  const long nb = (long)g * T.NC;
  const GameHist& gh = T.games[g];
  const int dnode = T.depth[nb + node];
  long W = 1;  // plies (from node back) that can hold a repetition of hs[0..7]
  int x = node, n8 = 0;
  for (; n8 < 8; n8++) {
    if (n8 <= dnode) {
      const Pos& q = T.pos[nb + x];
      hs[n8] = q.hash;
      W = max(W, (long)n8 + q.halfmove + 1);
      if (x != 0) x = T.parent[nb + x];
    } else {
      const int ply = gh.cur.step - (n8 - dnode);
      if (ply < gh.hist_start) break;
      hs[n8] = gh.hashes[ply];
      W = LONG_MAX;  // halfmove clocks of the game history are not kept: scan all of it
    }
  }
  for (int i = n8; i < 8; i++) hs[i] = 0;
  for (int a = 0; a < 8; a++) {
    cnt[a] = 0;
    for (int b = 0; b < n8; b++) cnt[a] += hs[b] == hs[a];
  }
  // older tree nodes (x is the node 8 plies up when n8 == 8 and dnode >= 8)
  int k = n8;
  if (n8 == 8 && dnode >= 8) {
    for (; k <= dnode && k < W; k++) {
      const uint64_t h = T.pos[nb + x].hash;
#pragma unroll
      for (int a = 0; a < 8; a++) cnt[a] += h == hs[a];
      if (x != 0) x = T.parent[nb + x];
    }
    if (k <= dnode) return;  // stopped inside the tree
  }
  // the game history before the root, minus the entries already among the 8 newest
  const int skip = max(0, n8 - 1 - dnode);
  const long lo = W == LONG_MAX ? gh.hist_start : max((long)gh.hist_start, (long)gh.cur.step - (W - dnode - 1));
  for (long t = lo; t < gh.cur.step - skip; t++) {
    const uint64_t h = gh.hashes[t];
#pragma unroll
    for (int a = 0; a < 8; a++) cnt[a] += h == hs[a];
  }
}

// Compact observation of a tree node (history from the path, then from the game); hs / cnt from
// history_counts.
__device__ void node_obs(const Trees& T, int g, int node, ObsC& o, const uint64_t* hs, const int* cnt) {
  const long nb = (long)g * T.NC;
  const GameHist& gh = T.games[g];
  const Pos& p = T.pos[nb + node];
  const int dnode = T.depth[nb + node];
  o.rep1 = 0;
  int x = node;
  for (int i = 0; i < 8; i++) {
    const int8_t* src = nullptr;
    bool have = true;
    if (i <= dnode) {
      src = T.pos[nb + x].board;
      if (x != 0) x = T.parent[nb + x];
    } else {
      const int ply = gh.cur.step - (i - dnode);
      if (ply < gh.hist_start) have = false;
      else src = gh.ring[ply & 7];
    }
    if (!have) {
      for (int s = 0; s < 64; s++) o.boards[i][s] = 0;
      continue;
    }
    if (i & 1) flip_board(src, o.boards[i]);
    else for (int s = 0; s < 64; s++) o.boards[i][s] = src[s];
  }
  for (int i = 0; i < 8; i++)
    if (hs[i] != 0 && cnt[i] > 1) o.rep1 |= (uint8_t)(1 << i);
  o.castling = p.castling;
  o.color = p.color;
  o.ep = p.ep;
  o.halfmove = p.halfmove;
  o.step = p.step;
  for (int k = 0; k < 8; k++) o.pad[k] = 0;
}
__device__ void node_obs(const Trees& T, int g, int node, ObsC& o) {
  uint64_t hs[8];
  int cnt[8];
  history_counts(T, g, node, hs, cnt);
  node_obs(T, g, node, o, hs, cnt);
}

// Generate edges for a non-terminal node. Returns false on edge-pool overflow.
__device__ bool make_edges(const Trees& T, int g, int node) {
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  int16_t mv[MAX_MOVES];
  const int n = legal_moves(T.pos[nb + node], mv);
  const int e0 = fetch_add(T.nedges[g], n);
  if (e0 + n > T.EC) {
    T.full[g] = 1;
    T.nedge[nb + node] = 0;
    return false;
  }
  for (int i = 0; i < n; i++) {
    T.eact[eb + e0 + i] = mv[i];
    T.echild[eb + e0 + i] = -1;
    T.elogp[eb + e0 + i] = 0.f;
  }
  T.edge0[nb + node] = e0;
  T.nedge[nb + node] = (int16_t)n;
  return true;
}

__device__ void init_node_stats(const Trees& T, long gi) {
  T.S1[gi] = T.S2[gi] = T.S3[gi] = 0.f;
  T.touched[gi] = 0;
}

// NN-cache key of an observation: words are hashed independently, so a warp can share the work
HD uint64_t obs_key_word(uint64_t w, int i) { return mix64(w ^ 0x9e3779b97f4a7c15ull * (i + 1)); }
HD uint64_t obs_key(const ObsC& o) {
  const uint64_t* w = (const uint64_t*)&o;
  uint64_t h = 0;
  for (int i = 0; i < (int)(sizeof(ObsC) / 8); i++) h ^= obs_key_word(w[i], i);
  return mix64(h);
}

// cache hit: fill the node's priors and value from the cache
__device__ bool cache_lookup(const Trees& T, long nb, long eb, int node, uint64_t key) {
  if (T.cache_mask < 0) return false;
  const long i = (long)(key & (uint64_t)T.cache_mask);
  const int n = T.nedge[nb + node];
  if (device_atomic(T.ckey[i]).load(cuda::memory_order_acquire) != key || T.cver[i] != T.cache_version ||
      T.cn[i] != n)
    return false;
  const int e0 = T.edge0[nb + node];
  const float* lp = T.clp + i * CACHE_MOVES;
  for (int e = 0; e < n; e++) T.elogp[eb + e0 + e] = lp[e];
  T.vraw[nb + node] = T.v[nb + node] = T.cval[i];
  device_fence(cuda::memory_order_acquire);
  if (device_atomic(T.ckey[i]).load(cuda::memory_order_relaxed) != key) return false;  // being replaced
  fetch_add(*T.cache_hits, 1);
  return true;
}

// Root node 0 of a tree from the game's current position; queues its evaluation.
__device__ void root_init(const Trees& T, int g, int slot) {
  const long nb = (long)g * T.NC;
  T.nnodes[g] = 1;
  T.nedges[g] = 0;
  T.full[g] = 0;
  T.pos[nb] = T.games[g].cur;
  T.parent[nb] = -1;
  T.depth[nb] = 0;
  T.term[nb] = 0;
  T.reward[nb] = 0.f;
  T.Mm[nb] = 1.f;
  T.npass[nb] = 0;
  init_node_stats(T, nb);
  make_edges(T, g, 0);
  if (slot < 0) return;
  T.ev_tree[slot] = g;
  T.ev_node[slot] = 0;
  ObsC o;
  node_obs(T, g, 0, o);
  T.ev_obs[slot] = o;
  T.ev_key[slot] = obs_key(o);
}

// every tree (slot g)
__global__ void root_init_k(Trees T) {
  const int g = cuda::gpu_thread.rank_as<int>(cuda::grid);
  if (g < T.G) root_init(T, g, g);
}

// the trees in list[0 .. *count): eval slots from counters[1]; `wait` marks them for one step
__global__ void root_init_list_k(Trees T, const int* list, const int* count, int wait) {
  const int i = cuda::gpu_thread.rank_as<int>(cuda::grid);
  if (i >= *count) return;
  const int g = list[i];
  root_init(T, g, -1);
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  ObsC o;
  node_obs(T, g, 0, o);
  const uint64_t key = obs_key(o);
  if (cache_lookup(T, nb, eb, 0, key)) {
    T.wait[g] = 0;
    return;
  }
  const int slot = fetch_add(T.counters[1], 1);
  T.ev_tree[slot] = g;
  T.ev_node[slot] = 0;
  T.ev_obs[slot] = o;
  T.ev_key[slot] = key;
  T.wait[g] = wait;
}

// ------------------------------------------------------------------ iteration kernels

__global__ void select_k(Trees T, Config C, uint64_t seed) {
  int pidx = cuda::warp.rank_as<int>(cuda::grid);
  const int lane = cuda::gpu_thread.rank_as<int>(cuda::warp);
  if (pidx >= T.P) return;
  if (T.fslot) {  // Flow: refill the free slots
    const int i = pidx;
    if (i >= T.nsel[0]) return;
    pidx = T.fslot[i];
    if (i >= T.nsel[1]) {
      if (lane == 0) T.pkind[pidx] = -1;
      return;
    }
    seed = mix64(*T.rseed + 0x9e3779b97f4a7c15ull);
  }
  const int g = pidx / C.N;
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  int node = 0, d = 0, kind = 2, visits = 0;
  float pil = 0.f;
  const float ieta = 1.f / C.eta;
  // trees that have used their budget (waiting to move) or whose root awaits evaluation sit out
  const bool active = !T.wait[g] && T.npass[nb] < T.tbud[g];
  while (active) {
    if (lane == 0) fetch_add(T.npass[nb + node], 1);
    visits++;
    if (T.term[nb + node]) { kind = 1; break; }
    if (T.nedge[nb + node] == 0) { kind = 2; break; }  // edge-pool overflow node
    float l[LE], lse;
    bool vis[LE];
    node_logits(T, C, g, node, lane, l, vis, &lse);
    // pihat ∝ exp(l / eta): Gumbel-max sample, plus its log-normaliser
    float mx = -INFINITY, best = -INFINITY;
    int be = -1;
#pragma unroll
    for (int k = 0; k < LE; k++) {
      if (l[k] == -INFINITY) continue;
      const int e = lane + 32 * k;
      mx = fmaxf(mx, l[k] * ieta);
      const float u = uniform01(select_key(seed, pidx, d, e));
      const float z = l[k] * ieta - __logf(-__logf(u));
      if (z > best) { best = z; be = e; }
    }
    mx = wmax(mx);
    float s2 = 0.f;
#pragma unroll
    for (int k = 0; k < LE; k++) s2 += l[k] == -INFINITY ? 0.f : __expf(l[k] * ieta - mx);
    const float lse2 = mx + __logf(wsum(s2));
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ob = cuda::device::warp_shuffle_xor(best, o).data;
      const int oe = cuda::device::warp_shuffle_xor(be, o).data;
      if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; }
    }
    // l of the chosen edge
    float lc = -INFINITY;
#pragma unroll
    for (int k = 0; k < LE; k++)
      if (lane + 32 * k == be) lc = l[k];
    lc = wmax(lc);
    const float logpi = lc - lse, logpihat = lc * ieta - lse2;
    if (lane == 0) {
      T.pnode[(long)pidx * MAXD + d] = node;
      T.pedge[(long)pidx * MAXD + d] = (int16_t)be;
      T.pratio[(long)pidx * MAXD + d] = __expf(logpi - logpihat);
    }
    d++;
    const int ch = T.echild[eb + T.edge0[nb + node] + be];
    if (ch < 0) { kind = 0; pil = __expf(logpi); break; }
    if (T.Mm[nb + ch] == 0.f) {  // pending: expanded in an earlier round, evaluation in flight
      if (lane == 0) fetch_add(T.npass[nb + ch], 1);
      visits++;
      kind = 3;
      pil = __expf(logpi);
      break;
    }
    node = ch;
    if (d >= MAXD) { kind = 2; break; }
  }
  if (lane == 0) {
    if (T.trav && visits) fetch_add(*T.trav, visits);
    T.plen[pidx] = d;
    T.pkind[pidx] = kind;
    T.ppi[pidx] = pil;
    if (kind == 1) T.pnode[(long)pidx * MAXD + d] = node;  // terminal node stored after the path
  }
}

// one block per tree, one thread per particle
__global__ void dedup_k(Trees T, Config C) {
  const int g = cuda::block.rank_as<int>(cuda::grid), n = block_thread();
  extern __shared__ long long keys[];
  const int pidx = g * C.N + n;
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  long long key = -0x7fffffffffffffffll;
  const int kind = n < C.N ? T.pkind[pidx] : 2;
  const int d = n < C.N ? T.plen[pidx] : 0;
  if (kind == 0 || kind == 3) {
    const int node = T.pnode[(long)pidx * MAXD + d - 1];
    key = (long long)(T.edge0[nb + node] + T.pedge[(long)pidx * MAXD + d - 1]);
  } else if (kind == 1) {
    key = -1 - (long long)T.pnode[(long)pidx * MAXD + d];
  }
  if (n < C.N) keys[n] = key;
  __syncthreads();
  if (n >= C.N || kind == 2) return;
  int owner = n, count = 0;
  for (int j = 0; j < C.N; j++)
    if (keys[j] == key) {
      if (j < owner) owner = j;
      count++;
    }
  if (owner != n) return;
  int newnode = -1;
  if (kind == 0) {
    newnode = fetch_add(T.nnodes[g], 1);
    if (newnode >= T.NC) {  // node pool full: drop this leaf
      T.full[g] = 1;
      return;
    }
    const int pnode = T.pnode[(long)pidx * MAXD + d - 1];
    const int e = T.edge0[nb + pnode] + T.pedge[(long)pidx * MAXD + d - 1];
    T.echild[eb + e] = newnode;
    T.parent[nb + newnode] = pnode;
    T.depth[nb + newnode] = T.depth[nb + pnode] + 1;
    T.nedge[nb + newnode] = 0;
    T.term[nb + newnode] = 0;
    T.npass[nb + newnode] = count;
  }
  const int u = fetch_add(T.counters[0], 1);
  T.uq_part[u] = pidx;
  T.uq_count[u] = count;
  T.uq_node[u] = newnode;
}

// byte reversal
__device__ __forceinline__ uint32_t bswap32(uint32_t x) {
  uint32_t r;
  asm("prmt.b32 %0, %1, 0, 0x0123;" : "=r"(r) : "r"(x));
  return r;
}

// a file of a board seen from the other side (flip_board on 8 squares)
__device__ __forceinline__ uint64_t flip_file(uint64_t w) {
  const uint64_t r = (uint64_t)bswap32((uint32_t)w) << 32 | bswap32((uint32_t)(w >> 32));
  const uint64_t n = ~r, m = 0x7f7f7f7f7f7f7f7full;  // -x = ~x + 1 in every byte
  return ((n & m) + 0x0101010101010101ull) ^ (n & ~m);
}

// one warp per unique leaf: the new node's position, legal moves, terminal test, edges, observation,
// NN-cache lookup. Must agree with the serial rules / history_counts / node_obs (test_pmcts).
__global__ void expand_k(Trees T) {
  const int u = cuda::warp.rank_as<int>(cuda::grid), lane = cuda::gpu_thread.rank_as<int>(cuda::warp);
  if (u >= T.counters[0]) return;
  const int node = T.uq_node[u];
  if (node < 0) return;
  const int pidx = T.uq_part[u];
  const int g = pidx / (T.P / T.G);
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  const int pnode = T.parent[nb + node];
  const int e = T.edge0[nb + pnode] + T.pedge[(long)pidx * MAXD + T.plen[pidx] - 1];
  WarpPos p;
  warp_play(T.pos[nb + pnode], T.eact[eb + e], lane, p);
  warp_store(p, lane, T.pos[nb + node]);
  if (lane == 0) init_node_stats(T, nb + node);
  const Boards bb = warp_boards(p.c0, p.c1);
  int16_t mv[58];  // two squares: at most 2 * 27, + castling
  bool check;
  const int m = warp_moves(bb, p.castling, p.ep, lane, mv, &check);
  int incl = m;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = cuda::device::warp_shuffle_up(incl, o).data;
    if (lane >= o) incl += v;
  }
  const int n = cuda::device::warp_shuffle_idx(incl, 31).data, off = incl - m;
  __syncwarp();  // the node's position is visible to all lanes

  // the 8 newest positions: hashes hs, and the boards of this lane's observation words (lane l: file
  // l & 7 of history slots l / 8 and l / 8 + 4); then occurrences cnt of hs in the whole game
  const GameHist& gh = T.games[g];
  const int dnode = T.depth[nb + node];
  uint64_t hs[8];
  int cnt[8];
  const int8_t *b0 = nullptr, *b1 = nullptr;
  long W = 1;  // plies back from the node that can hold a repetition of hs[0..7]
  int x = node, n8 = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int8_t* src = nullptr;
    hs[i] = 0;
    if (i <= dnode) {
      const Pos& q = T.pos[nb + x];
      src = q.board;
      hs[i] = i == 0 ? p.hash : q.hash;
      W = max(W, (long)i + (i == 0 ? p.halfmove : q.halfmove) + 1);
      if (x != 0) x = T.parent[nb + x];
      n8 = i + 1;
    } else {
      const int ply = gh.cur.step - (i - dnode);
      if (ply >= gh.hist_start) {
        src = gh.ring[ply & 7];
        hs[i] = gh.hashes[ply];
        W = LONG_MAX;  // halfmove clocks of the game history are not kept: scan all of it
        n8 = i + 1;
      }
    }
    if (i == lane >> 3) b0 = src;
    if (i == (lane >> 3) + 4) b1 = src;
  }
#pragma unroll
  for (int a = 0; a < 8; a++) {
    cnt[a] = 0;
#pragma unroll
    for (int b = 0; b < 8; b++) cnt[a] += b < n8 && hs[b] == hs[a];
  }
  int k = n8;
  if (n8 == 8 && dnode >= 8)
    for (; k <= dnode && k < W; k++) {
      const uint64_t h = T.pos[nb + x].hash;
#pragma unroll
      for (int a = 0; a < 8; a++) cnt[a] += h == hs[a];
      if (x != 0) x = T.parent[nb + x];
    }
  if (k > dnode || dnode < 8) {  // the game before the root, minus the entries already among the 8 newest
    const int skip = max(0, n8 - 1 - dnode);
    const long lo = W == LONG_MAX ? gh.hist_start : max((long)gh.hist_start, (long)gh.cur.step - (W - dnode - 1));
    const long hi = gh.cur.step - skip;
    for (long t = lo; t < hi; t += 32) {
      const bool in = t + lane < hi;
      const uint64_t h = in ? gh.hashes[t + lane] : 0;
#pragma unroll
      for (int a = 0; a < 8; a++) cnt[a] += cuda::std::popcount(__ballot_sync(0xffffffffu, in && h == hs[a]));
    }
  }

  const bool term = n == 0 || p.halfmove >= 100 || insufficient_bb(bb) || cnt[0] >= 3 || p.step >= MAX_STEPS;
  if (lane == 0) {
    T.reward[nb + node] = n == 0 && check ? 1.f : 0.f;
    T.Mm[nb + node] = 1.f;
  }
  if (term) {
    if (lane == 0) {
      T.term[nb + node] = 1;
      T.v[nb + node] = 0.f;
      T.vraw[nb + node] = 0.f;
    }
    return;
  }
  int e0 = 0;
  if (lane == 0) e0 = fetch_add(T.nedges[g], n);
  e0 = cuda::device::warp_shuffle_idx(e0, 0).data;
  if (e0 + n > T.EC) {  // edge pool overflow: treat as a leaf with value 0 / no moves
    if (lane == 0) {
      T.full[g] = 1;
      T.nedge[nb + node] = 0;
      T.v[nb + node] = 0.f;
      T.vraw[nb + node] = 0.f;
    }
    return;
  }
  for (int i = 0; i < m; i++) T.eact[eb + e0 + off + i] = mv[i];
  for (int i = lane; i < n; i += 32) {
    T.echild[eb + e0 + i] = -1;
    T.elogp[eb + e0 + i] = 0.f;
  }
  if (lane == 0) {
    T.edge0[nb + node] = e0;
    T.nedge[nb + node] = (int16_t)n;
  }

  // observation (ObsC as 64-bit words: 64 of boards, then the scalars) and its cache key
  static_assert(offsetof(ObsC, rep1) == 512 && offsetof(ObsC, castling) == 513 && offsetof(ObsC, color) == 514 &&
                    offsetof(ObsC, ep) == 515 && offsetof(ObsC, halfmove) == 516 && offsetof(ObsC, step) == 518 &&
                    sizeof(ObsC) == 528, "ObsC layout");
  uint64_t w0 = b0 ? ((const uint64_t*)b0)[lane & 7] : 0, w1 = b1 ? ((const uint64_t*)b1)[lane & 7] : 0, w2 = 0;
  if (lane >> 3 & 1) { w0 = flip_file(w0); w1 = flip_file(w1); }
  if (lane == 0) {
    uint32_t rep1 = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) rep1 |= (uint32_t)(hs[i] != 0 && cnt[i] > 1) << i;
    w2 = (uint64_t)(uint16_t)p.step << 48 | (uint64_t)(uint16_t)p.halfmove << 32 |
         (rep1 | (uint32_t)(uint8_t)p.castling << 8 | (uint32_t)(uint8_t)p.color << 16 | (uint32_t)(uint8_t)p.ep << 24);
  }
  uint64_t key = obs_key_word(w0, lane) ^ obs_key_word(w1, lane + 32);
  if (lane < 2) key ^= obs_key_word(w2, 64 + lane);
  key = mix64(warp_xor64(key));

  if (T.cache_mask >= 0) {  // cache_lookup by a warp
    const long i = (long)(key & (uint64_t)T.cache_mask);
    bool hit = false;
    if (lane == 0)
      hit = device_atomic(T.ckey[i]).load(cuda::memory_order_acquire) == key && T.cver[i] == T.cache_version &&
            T.cn[i] == n;
    if (cuda::device::warp_shuffle_idx(hit, 0).data) {
      const float* lp = T.clp + i * CACHE_MOVES;
      for (int j = lane; j < n; j += 32) T.elogp[eb + e0 + j] = lp[j];
      const float cv = T.cval[i];
      device_fence(cuda::memory_order_acquire);
      __syncwarp();
      if (lane == 0) {
        hit = device_atomic(T.ckey[i]).load(cuda::memory_order_relaxed) == key;  // else: being replaced
        if (hit) {
          T.vraw[nb + node] = T.v[nb + node] = cv;
          fetch_add(*T.cache_hits, 1);
        }
      }
      if (cuda::device::warp_shuffle_idx(hit, 0).data) return;
    }
  }
  int slot = pidx;
  if (lane == 0) {
    T.Mm[nb + node] = 0.f;  // pending until evaluated
    if (!T.fslot) slot = fetch_add(T.counters[1], 1);
    T.ev_tree[slot] = g;
    T.ev_node[slot] = node;
    T.ev_key[slot] = key;
  }
  slot = cuda::device::warp_shuffle_idx(slot, 0).data;
  uint64_t* dst = (uint64_t*)&T.ev_obs[slot];
  dst[lane] = w0;
  dst[lane + 32] = w1;
  if (lane < 2) dst[64 + lane] = w2;
  if (T.fslot) {  // hand the leaf to the evaluation workers
    device_fence(cuda::memory_order_release);  // every lane wrote a part of it
    __syncwarp();
    if (lane == 0)
      device_atomic(T.evq[(int)fetch_add(*T.qtail, 1) & T.qmask]).store(slot, cuda::memory_order_release);
  }
}

// NN-cache insertion. Evaluations of different forwards, and lookups by expand_k, may run at the same
// time (engine), so an entry is written under a lock (skipped if busy) with its key cleared, and a
// lookup checks the key again after copying.
__device__ __forceinline__ bool cache_claim(const Trees& T, long i) {
  if (T.cache_mask < 0) return false;
  uint32_t unlocked = 0xffffffffu;
  if (!device_atomic(T.ctag[i]).compare_exchange_strong(unlocked, 0u, cuda::memory_order_acquire)) return false;
  device_atomic(T.ckey[i]).store(0, cuda::memory_order_relaxed);
  device_fence(cuda::memory_order_release);  // the key is cleared before the entry changes
  return true;
}
__device__ __forceinline__ void cache_commit(const Trees& T, long i, uint64_t key, int n, float val) {
  T.cver[i] = T.cache_version;
  T.cn[i] = (int16_t)n;
  T.cval[i] = val;
  device_atomic(T.ckey[i]).store(key, cuda::memory_order_release);
  device_atomic(T.ctag[i]).store(0xffffffffu, cuda::memory_order_release);
}

// one warp per evaluated node: log-softmax of the policy logits over the node's legal moves, value.
// xf: final VAL (even) / POL (odd) rows of a chunk of evaluation slots starting at slot0
__global__ void write_priors_k(Trees T, const model::HeadW H, const float* __restrict__ xf, int count, int slot0) {
  const int row = cuda::warp.rank_as<int>(cuda::grid), lane = cuda::gpu_thread.rank_as<int>(cuda::warp);
  if (row >= count) return;
  const int slot = slot0 + row;
  const int g = T.ev_tree[slot], node = T.ev_node[slot];
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  const int n = T.nedge[nb + node], e0 = T.edge0[nb + node];
  float x[LE], mx = -INFINITY;
  for (int k = 0; k < LE; k++) {
    x[k] = -INFINITY;
    if (32 * k < n) x[k] = model::move_logits(H, xf + (2l * row + 1) * model::D, T.eact + eb + e0, n, 32 * k, lane);
    mx = fmaxf(mx, x[k]);
  }
  mx = wmax(mx);
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < LE; k++) s += lane + 32 * k < n ? __expf(x[k] - mx) : 0.f;
  const float lse = mx + __logf(wsum(s));
  const float val = model::value_head(H, xf + 2l * row * model::D, lane);
  const uint64_t key = T.ev_key[slot];
  const long ci = (long)(key & (uint64_t)T.cache_mask);
  bool ins = false;
  if (lane == 0) ins = cache_claim(T, ci);
  ins = cuda::device::warp_shuffle_idx(ins, 0).data;
#pragma unroll
  for (int k = 0; k < LE; k++) {
    const int e = lane + 32 * k;
    if (e < n) {
      T.elogp[eb + e0 + e] = x[k] - lse;
      if (ins) T.clp[ci * CACHE_MOVES + e] = x[k] - lse;
    }
  }
  __syncwarp();
  if (lane == 0) {
    T.vraw[nb + node] = val;
    T.v[nb + node] = val;
    T.Mm[nb + node] = 1.f;
    if (ins) cache_commit(T, ci, key, n, val);
  }
}

// deterministic stand-in evaluation of a node (search tests): priors and value
__device__ void fake_eval(const Trees& T, int g, int node, uint64_t key) {
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  const int n = T.nedge[nb + node], e0 = T.edge0[nb + node];
  const uint64_t h = T.pos[nb + node].hash;
  float mx = -INFINITY;
  const float k = T.fake_sharp;
  for (int e = 0; e < n; e++) mx = fmaxf(mx, k * fake_logit(h, T.eact[eb + e0 + e]));
  float s = 0.f;
  for (int e = 0; e < n; e++) s += expf(k * fake_logit(h, T.eact[eb + e0 + e]) - mx);
  const float lse = mx + logf(s);
  for (int e = 0; e < n; e++) T.elogp[eb + e0 + e] = k * fake_logit(h, T.eact[eb + e0 + e]) - lse;
  T.vraw[nb + node] = T.v[nb + node] = fake_value(h);
  const long ci = (long)(key & (uint64_t)T.cache_mask);
  if (!cache_claim(T, ci)) return;
  for (int e = 0; e < n; e++) T.clp[ci * CACHE_MOVES + e] = T.elogp[eb + e0 + e];
  cache_commit(T, ci, key, n, T.v[nb + node]);
}
__global__ void fake_priors_k(Trees T, int count) {
  const int slot = cuda::gpu_thread.rank_as<int>(cuda::grid);
  if (slot >= count) return;
  fake_eval(T, T.ev_tree[slot], T.ev_node[slot], T.ev_key[slot]);
  T.Mm[(long)T.ev_tree[slot] * T.NC + T.ev_node[slot]] = 1.f;
}

__device__ __forceinline__ void touch(const Trees& T, long gi) {
  if (device_atomic(T.touched[gi]).exchange(1, cuda::memory_order_relaxed) == 0) {
    const int k = fetch_add(T.counters[2], 1);
    T.touch_list[k] = (int)gi;
  }
}

// one warp per unique leaf: post-expansion reweighting + upward walk
__global__ void backup_k(Trees T, Config C) {
  const int u = cuda::warp.rank_as<int>(cuda::grid), lane = cuda::gpu_thread.rank_as<int>(cuda::warp);
  if (u >= T.counters[0]) return;
  const int pidx = T.uq_part[u], count = T.uq_count[u];
  const int g = pidx / C.N;
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  const int d = T.plen[pidx], kind = T.pkind[pidx];
  const long pb = (long)pidx * MAXD;
  float w, nu;
  int t;
  if (kind == 0 || kind == 3) {  // new leaf, or a leaf that was pending (now evaluated)
    const int nodeT = T.pnode[pb + d - 1];
    const int e = T.pedge[pb + d - 1];
    const int child = T.echild[eb + T.edge0[nb + nodeT] + e];
    if (child < 0) return;  // dropped (node pool full)
    float l[LE], lse;
    bool vis[LE];
    node_logits(T, C, g, nodeT, lane, l, vis, &lse);
    float le = -INFINITY;
#pragma unroll
    for (int k = 0; k < LE; k++)
      if (lane + 32 * k == e) le = l[k];
    le = wmax(le);
    const float pinew = __expf(le - lse);
    // w_T = pi_{i+1}(a_T) / pihat_i(a_T) = ratio_T * pi_{i+1}(a_T) / pi_i(a_T)
    w = (float)count * T.pratio[pb + d - 1] * pinew / fmaxf(T.ppi[pidx], 1e-30f);
    nu = T.reward[nb + child] - T.v[nb + child];
    t = d - 1;
  } else {
    // terminal arrival: the terminal node itself is updated with nu = 0, no correction
    const int x = T.pnode[pb + d];
    w = (float)count;
    nu = 0.f;
    if (lane == 0) {
      const long gi = nb + x;
      fetch_add(T.S1[gi], w);
      fetch_add(T.S3[gi], w * w);
      touch(T, gi);
    }
    nu = T.reward[nb + x] - 0.f;
    if (d == 0) return;
    w *= T.pratio[pb + d - 1];
    t = d - 1;
  }
  if (lane != 0) return;
  for (; t >= 0; t--) {
    const int node = T.pnode[pb + t];
    const long gi = nb + node;
    fetch_add(T.S1[gi], w);
    fetch_add(T.S2[gi], w * nu);
    fetch_add(T.S3[gi], w * w);
    touch(T, gi);
    if (t > 0) {
      nu = T.reward[gi] - nu;
      w *= T.pratio[pb + t - 1];
    }
  }
}

__global__ void finalize_k(Trees T) {
  const int n = T.counters[2];
  for (long i = cuda::gpu_thread.rank_as<long>(cuda::grid); i < n; i += cuda::gpu_thread.count_as<long>(cuda::grid)) {
    const long gi = T.touch_list[i];
    const float s1 = T.S1[gi], s2 = T.S2[gi], s3 = T.S3[gi];
    if (s1 > 0.f && s3 > 0.f) {
      const float nu = s2 / s1, ess = s1 * s1 / s3, m = T.Mm[gi];
      T.v[gi] += (nu - T.v[gi]) * ess / (m + ess);
      T.Mm[gi] = m + ess;
    }
    T.S1[gi] = T.S2[gi] = T.S3[gi] = 0.f;
    T.touched[gi] = 0;
  }
}

// ------------------------------------------------------------------ re-rooting (tree reuse)
// newroot[g]: 0 keep the tree, r > 0 make node r the root (its subtree survives), -1 clear.

__global__ void mark_k(Trees T, const int* __restrict__ newroot, int* __restrict__ keep) {
  const long i = cuda::gpu_thread.rank_as<long>(cuda::grid);
  if (i >= (long)T.G * T.NC) return;
  const int g = (int)(i / T.NC), x = (int)(i % T.NC);
  const int r = newroot[g];
  int k = 0;
  if (x < min(T.nnodes[g], T.NC) && r >= 0) {
    if (r == 0) k = 1;
    else {
      const long nb = (long)g * T.NC;
      const int dr = T.depth[nb + r];
      int y = x, dy = T.depth[nb + x];
      while (dy > dr) { y = T.parent[nb + y]; dy--; }
      k = y == r;
    }
  }
  keep[i] = k;
}

// one block per tree: new node ids (creation order is kept, so the new root becomes node 0) and
// new edge offsets; writes the new node / edge counts
template <int BT>
__global__ void scan_k(Trees T, const int* __restrict__ keep, int* __restrict__ newidx, int* __restrict__ newe0) {
  using BS = cub::BlockScan<int, BT>;
  __shared__ typename BS::TempStorage tmp;
  __shared__ int carry_n, carry_e;
  const int g = cuda::block.rank_as<int>(cuda::grid);
  const long nb = (long)g * T.NC;
  const int n = min(T.nnodes[g], T.NC);
  if (block_thread() == 0) carry_n = carry_e = 0;
  __syncthreads();
  for (int base = 0; base < n; base += BT) {
    const int x = base + block_thread();
    const int k = x < n ? keep[nb + x] : 0;
    const int ne = k ? (int)T.nedge[nb + x] : 0;
    int pn, pe, tn, te;
    BS(tmp).ExclusiveSum(k, pn, tn);
    __syncthreads();
    BS(tmp).ExclusiveSum(ne, pe, te);
    if (x < n) {
      newidx[nb + x] = k ? carry_n + pn : -1;
      newe0[nb + x] = carry_e + pe;
    }
    __syncthreads();
    if (block_thread() == 0) { carry_n += tn; carry_e += te; }
    __syncthreads();
  }
  if (block_thread() == 0) {
    T.nnodes[g] = carry_n;
    T.nedges[g] = carry_e;
    T.full[g] = 0;
  }
}

__global__ void scatter_k(Trees T, NodeBufs A, const int* __restrict__ newroot, const int* __restrict__ keep,
                          const int* __restrict__ newidx, const int* __restrict__ newe0) {
  const long i = cuda::gpu_thread.rank_as<long>(cuda::grid);
  if (i >= (long)T.G * T.NC || !keep[i]) return;
  const int g = (int)(i / T.NC), x = (int)(i % T.NC);
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  const long j = nb + newidx[i];
  const int r = newroot[g];
  const int p = T.parent[i];
  A.parent[j] = (x == r || p < 0) ? -1 : newidx[nb + p];
  A.depth[j] = (int16_t)(T.depth[i] - (r > 0 ? T.depth[nb + r] : 0));
  A.term[j] = T.term[i];
  A.reward[j] = T.reward[i];
  A.v[j] = T.v[i];
  A.Mm[j] = T.Mm[i];
  A.vraw[j] = T.vraw[i];
  A.npass[j] = T.npass[i];
  A.pos[j] = T.pos[i];
  const int ne = T.nedge[i], e0 = T.edge0[i], f0 = newe0[i];
  A.nedge[j] = (int16_t)ne;
  A.edge0[j] = f0;
  for (int e = 0; e < ne; e++) {
    A.eact[eb + f0 + e] = T.eact[eb + e0 + e];
    A.elogp[eb + f0 + e] = T.elogp[eb + e0 + e];
    const int c = T.echild[eb + e0 + e];
    A.echild[eb + f0 + e] = c >= 0 ? newidx[nb + c] : -1;
  }
}

// The same for many small trees of which only a few move (self-play), in place: block b re-roots the
// trees list[b], list[b + rows], .. (newroot > 0) through its scratch row A[b], so the cost is that of the
// trees that move, not of all trees. idx, off: [rows * NC]
__global__ void reroot_list_k(Trees T, NodeBufs A, const int* __restrict__ newroot, const int* __restrict__ list,
                              const int* __restrict__ count, int* __restrict__ idx, int* __restrict__ off) {
  constexpr int BT = 256;
  using BS = cub::BlockScan<int, BT>;
  __shared__ typename BS::TempStorage tmp;
  __shared__ int carry_n, carry_e;
  const int t = block_thread(), moving = *count;
  const long ab = (long)cuda::block.rank_as<int>(cuda::grid) * T.NC, ae = (long)cuda::block.rank_as<int>(cuda::grid) * T.EC;
  for (int li = cuda::block.rank_as<int>(cuda::grid); li < moving; li += cuda::block.count_as<int>(cuda::grid)) {
    const int g = list[li], r = newroot[g];
    const long nb = (long)g * T.NC, eb = (long)g * T.EC;
    const int n = min(T.nnodes[g], T.NC), dr = T.depth[nb + r];
    if (t == 0) carry_n = carry_e = 0;
    __syncthreads();
    for (int base = 0; base < n; base += BT) {  // mark the subtree of r; new node ids and edge offsets
      const int x = base + t;
      int k = 0;
      if (x < n) {
        int y = x, dy = T.depth[nb + x];
        while (dy > dr) { y = T.parent[nb + y]; dy--; }
        k = y == r;
      }
      const int ne = k ? (int)T.nedge[nb + x] : 0;
      int pn, pe, tn, te;
      BS(tmp).ExclusiveSum(k, pn, tn);
      __syncthreads();
      BS(tmp).ExclusiveSum(ne, pe, te);
      if (x < n) {
        idx[ab + x] = k ? carry_n + pn : -1;
        off[ab + x] = carry_e + pe;
      }
      __syncthreads();
      if (t == 0) { carry_n += tn; carry_e += te; }
      __syncthreads();
    }
    for (int x = t; x < n; x += BT) {  // survivors -> scratch
      const int nx = idx[ab + x];
      if (nx < 0) continue;
      const long i = nb + x, j = ab + nx;
      A.parent[j] = x == r ? -1 : idx[ab + T.parent[i]];
      A.depth[j] = (int16_t)(T.depth[i] - dr);
      A.term[j] = T.term[i];
      A.reward[j] = T.reward[i];
      A.v[j] = T.v[i];
      A.Mm[j] = T.Mm[i];
      A.vraw[j] = T.vraw[i];
      A.npass[j] = T.npass[i];
      A.pos[j] = T.pos[i];
      const int ne = T.nedge[i], e0 = T.edge0[i], f0 = off[ab + x];
      A.nedge[j] = (int16_t)ne;
      A.edge0[j] = f0;
      for (int e = 0; e < ne; e++) {
        A.eact[ae + f0 + e] = T.eact[eb + e0 + e];
        A.elogp[ae + f0 + e] = T.elogp[eb + e0 + e];
        const int c = T.echild[eb + e0 + e];
        A.echild[ae + f0 + e] = c >= 0 ? idx[ab + c] : -1;
      }
    }
    __syncthreads();
    const int nn = carry_n, nne = carry_e;
    for (int x = t; x < nn; x += BT) {  // and back
      const long i = nb + x, j = ab + x;
      T.parent[i] = A.parent[j];
      T.edge0[i] = A.edge0[j];
      T.nedge[i] = A.nedge[j];
      T.depth[i] = A.depth[j];
      T.term[i] = A.term[j];
      T.reward[i] = A.reward[j];
      T.v[i] = A.v[j];
      T.Mm[i] = A.Mm[j];
      T.vraw[i] = A.vraw[j];
      T.npass[i] = A.npass[j];
      T.pos[i] = A.pos[j];
    }
    for (int e = t; e < nne; e += BT) {
      T.eact[eb + e] = A.eact[ae + e];
      T.elogp[eb + e] = A.elogp[ae + e];
      T.echild[eb + e] = A.echild[ae + e];
    }
    if (t == 0) {
      T.nnodes[g] = nn;
      T.nedges[g] = nne;
      T.full[g] = 0;
    }
    __syncthreads();
  }
}

// trees to re-root on a node
__global__ void list_moving_k(int G, const int* newroot, int* list, int* count) {
  const int g = cuda::gpu_thread.rank_as<int>(cuda::grid);
  if (g < G && newroot[g] > 0) list[fetch_add(*count, 1)] = g;
}

// node reached from the root by following `labels` (engine: the moves played since the last
// search), or -1
__global__ void follow_k(Trees T, const int* labels, int n, int* out) {
  int node = 0;
  for (int i = 0; i < n && node >= 0; i++) {
    const int e0 = T.edge0[node], ne = T.nedge[node];
    int next = -1;
    for (int e = 0; e < ne; e++)
      if (T.eact[e0 + e] == labels[i]) next = T.echild[e0 + e];
    node = next;
  }
  if (node > 0 && (T.term[node] || T.nedge[node] == 0)) node = -1;  // nothing to reuse
  *out = node;
}

// ------------------------------------------------------------------ root read-out

// pi_search at the root of tree g into probs (per lane slots); returns via the warp.
__device__ void root_policy(const Trees& T, const Config& C, int g, int lane, float* pr, bool* vis) {
  float l[LE], lse;
  node_logits(T, C, g, 0, lane, l, vis, &lse);
#pragma unroll
  for (int k = 0; k < LE; k++) pr[k] = l[k] == -INFINITY ? 0.f : __expf(l[k] - lse);
}

// Pick a move for tree g (whole warp): sample pi_search if the game is in its first
// `random_plies`, else argmax of pi_search over visited edges. Optionally writes a training sample
// (policy target = top-K of pi_search) to *smp unless it is null. Returns the edge index.
__device__ int choose_dev(const Trees& T, const Config& C, int g, int lane, int random_plies, uint64_t seed,
                          Sample* smp) {
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  const int n = T.nedge[nb], e0 = T.edge0[nb];
  float pr[LE];
  bool vis[LE];
  root_policy(T, C, g, lane, pr, vis);
  const int ply = T.games[g].cur.step;
  int be = -1;
  float best = -INFINITY;
  const bool sample = ply < random_plies;
#pragma unroll
  for (int k = 0; k < LE; k++) {
    const int e = lane + 32 * k;
    if (e >= n) continue;
    float z;
    if (sample) z = __logf(fmaxf(pr[k], 1e-30f)) - __logf(-__logf(uniform01(seed ^ ((uint64_t)g << 20) ^ (uint64_t)e)));
    else z = (vis[k] ? 2.f : 0.f) + pr[k];  // visited edges first, then by pi
    if (z > best) { best = z; be = e; }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ob = cuda::device::warp_shuffle_xor(best, o).data;
    const int oe = cuda::device::warp_shuffle_xor(be, o).data;
    if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; }
  }
  if (!smp) return be;
  // top-K of pi_search by repeated warp argmax (n <= 218)
  float rem[LE];
#pragma unroll
  for (int k = 0; k < LE; k++) rem[k] = lane + 32 * k < n ? pr[k] : -1.f;
  for (int j = 0; j < POL_K; j++) {
    float bv = -1.f;
    int bk = -1;
#pragma unroll
    for (int k = 0; k < LE; k++)
      if (rem[k] > bv) { bv = rem[k]; bk = lane + 32 * k; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = cuda::device::warp_shuffle_xor(bv, o).data;
      const int ok = cuda::device::warp_shuffle_xor(bk, o).data;
      if (ov > bv || (ov == bv && ok < bk)) { bv = ov; bk = ok; }
    }
    if (bv < 0.f) {  // fewer than K moves
      if (lane == 0) { smp->pidx[j] = 0; smp->pval[j] = __float2half(0.f); }
      continue;
    }
    if (lane == 0) {
      smp->pidx[j] = T.eact[eb + e0 + bk];
      smp->pval[j] = __float2half(bv);
    }
#pragma unroll
    for (int k = 0; k < LE; k++)
      if (lane + 32 * k == bk) rem[k] = -1.f;
  }
  if (lane == 0) {
    ObsC o;
    node_obs(T, g, 0, o);
    smp->obs = o;
  }
  return be;
}

// engine / tests: one move per tree
__global__ void choose_k(Trees T, Config C, int random_plies, uint64_t seed, int* action, float* root_v,
                         Sample* staging) {
  const int g = cuda::warp.rank_as<int>(cuda::grid), lane = cuda::gpu_thread.rank_as<int>(cuda::warp);
  if (g >= T.G) return;
  Sample* smp = staging ? staging + (long)g * (MAX_STEPS + 1) + T.games[g].cur.step : nullptr;
  const int be = choose_dev(T, C, g, lane, random_plies, seed, smp);
  if (lane == 0) {
    action[g] = T.eact[(long)g * T.EC + T.edge0[(long)g * T.NC] + be];
    if (root_v) root_v[g] = T.v[(long)g * T.NC];
  }
}

struct FinishedGames {  // self-play outputs of a step
  int* count;           // device counter (the caller zeroes it)
  int *game, *len;      // len: recorded samples, staging[game * 513 + 0 .. len)
  int* plies;           // game length
  float* result;        // reward of the last move for the player who made it
};

// Self-play, start of a step (one warp per tree). A tree whose root has used its budget plays its
// move (a full search writes the training sample) and re-roots on the chosen child; a finished game
// is reported, restarted and its tree cleared; a cleared tree gets a fresh root (root_init_list_k).
// The next move's budget is drawn here. stats[0] += particles inherited by reused roots,
// [1] += moves played, [2] += budgets of the moves played, [3] += full-search moves.
__global__ void advance_k(Trees T, Config C, int random_plies, uint64_t seed, Sample* staging, int* newroot,
                          int* rinit_list, int* rinit_count, FinishedGames fin, unsigned long long* stats) {
  const int g = cuda::warp.rank_as<int>(cuda::grid), lane = cuda::gpu_thread.rank_as<int>(cuda::warp);
  if (g >= T.G) return;
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  int nr = 0;
  if (T.wait[g]) {  // root was evaluated in the previous step: search from now on
    if (lane == 0) T.wait[g] = 0;
  } else if (T.nnodes[g] == 0) {
    nr = -1;
  } else if (T.npass[nb] >= T.tbud[g]) {
    const bool full = T.tbud[g] == T.budget;
    Sample* smp = staging && full ? staging + (long)g * (MAX_STEPS + 1) + T.nrec[g] : nullptr;
    const int be = choose_dev(T, C, g, lane, random_plies, seed, smp);
    __syncwarp();
    if (lane == 0) {
      const int e = T.edge0[nb] + be;
      const int child = T.echild[eb + e];
      if (smp) T.nrec[g]++;
      float r;
      const bool term = game_play(T.games[g], T.eact[eb + e], &r);
      fetch_add(T.counters[3], 1);
      fetch_add(stats[1], 1);
      fetch_add(stats[2], T.tbud[g]);
      if (full) fetch_add(stats[3], 1);
      T.tbud[g] = T.full_prob >= 1.f || uniform01(seed ^ ((uint64_t)g << 20) ^ (1ull << 60)) < T.full_prob
                      ? T.budget
                      : T.budget_cheap;
      if (term) {
        const int k = fetch_add(*fin.count, 1);
        fin.game[k] = g;
        fin.len[k] = T.nrec[g];
        fin.plies[k] = T.games[g].cur.step;
        fin.result[k] = r;
        T.nrec[g] = 0;
        game_init(T.games[g]);
        nr = -1;
      } else if (child > 0 && T.nedge[nb + child] > 0) {
        nr = child;
        fetch_add(stats[0], T.npass[nb + child]);
      } else {
        nr = -1;
      }
    }
  }
  if (lane == 0) {
    newroot[g] = nr;
    if (nr < 0) rinit_list[fetch_add(*rinit_count, 1)] = g;
  }
}

// ------------------------------------------------------------------ host-side driver

struct Search {
  cuda::stream_ref st{cuda::invalid_stream};  // all work of the search
  DeviceMemory mem;
  Trees T{};
  Config C;
  model::Model* net = nullptr;
  model::Work work;
  char* arena = nullptr;
  int Bmax = 0;   // evaluation slots
  std::optional<PinnedArray<int>> counters;  // host copy of T.counters
  uint64_t seed = 1;
  long evals = 0;
  bool fake = false;     // tests: deterministic stand-in evaluator instead of the network
  uint64_t last_seed = 0;
  NodeBufs alt{};        // second buffer set for re-rooting; scratch rows if rows > 0
  int rows = 0;
  int *keep = nullptr, *newidx = nullptr, *newe0 = nullptr;  // [G * NC]
  int *newroot = nullptr, *rinit_list = nullptr, *rinit_count = nullptr;
  unsigned long long* stats = nullptr;  // self-play: see advance_k
  long moves = 0;                       // self-play moves played (host total)

  // m: the network, on the same stream (null with fake).
  // G trees, node capacity NC, edge capacity EC per tree. scratch_rows > 0: re-root in place through that
  // many scratch trees instead of double-buffering all of them (many trees, few moving at a time)
  void init(cuda::stream_ref s, model::Model* m, int G, const Config& cfg, int NC, int EC, uint64_t sd, int scratch_rows = 0) {
    st = s;
    mem = DeviceMemory(st);
    rows = std::min(scratch_rows, G);
    net = m;
    C = cfg;
    seed = sd;
    T.G = G;
    T.NC = NC;
    T.EC = EC;
    T.P = G * C.N;
    const long NN = (long)G * NC, NE = (long)G * EC, P = T.P;
    set_bufs(T, alloc_bufs(mem, NN, NE));
    const long NA = rows ? (long)rows * NC : NN;
    alt = alloc_bufs(mem, NA, rows ? (long)rows * EC : NE);
    T.S1 = mem.alloc<float>(NN, 0); T.S2 = mem.alloc<float>(NN, 0); T.S3 = mem.alloc<float>(NN, 0);
    T.touched = mem.alloc<int>(NN, 0);
    T.nnodes = mem.alloc<int>(G, 0); T.nedges = mem.alloc<int>(G); T.full = mem.alloc<int>(G); T.wait = mem.alloc<int>(G, 0);
    keep = mem.alloc<int>(rows ? G + 1 : NN);  // rows: list of the moving trees, its length at [G]
    newidx = mem.alloc<int>(NA); newe0 = mem.alloc<int>(NA);
    newroot = mem.alloc<int>(G); rinit_list = mem.alloc<int>(G); rinit_count = mem.alloc<int>(1);
    stats = mem.alloc<unsigned long long>(4, 0);
    T.tbud = mem.alloc<int>(G);
    T.nrec = mem.alloc<int>(G, 0);
    set_budget(INT_MAX, INT_MAX, 1.f);
    T.pnode = mem.alloc<int>(P * (MAXD + 1)); T.pedge = mem.alloc<int16_t>(P * MAXD); T.pratio = mem.alloc<float>(P * MAXD);
    T.plen = mem.alloc<int>(P); T.pkind = mem.alloc<int>(P); T.ppi = mem.alloc<float>(P);
    T.uq_part = mem.alloc<int>(P); T.uq_count = mem.alloc<int>(P); T.uq_node = mem.alloc<int>(P);
    const long S = (std::max<long>(P, G) + 511) / 512 * 512 + G;
    T.ev_tree = mem.alloc<int>(S); T.ev_node = mem.alloc<int>(S); T.ev_key = mem.alloc<uint64_t>(S);
    T.ev_obs = mem.alloc<ObsC>(S + 512);  // + padding of the last forward
    T.cache_mask = -1;
    T.fake_sharp = 1.f;
    T.cache_hits = mem.alloc<unsigned long long>(1, 0);
    T.counters = mem.alloc<int>(4);
    T.touch_list = mem.alloc<int>(P * (MAXD + 1));
    T.games = mem.alloc<GameHist>(G);
    counters.emplace(st, 4);
    Bmax = (int)std::max<long>(P, G);
    Bmax = (Bmax + 511) / 512 * 512;
  }
  // NN cache with 2^log2 entries (~0.9 KB each); 0 disables
  // per-move budget (particles through the root); full_prob < 1: playout-cap randomization
  void set_budget(int full, int cheap, float full_prob) {
    T.budget = full;
    T.budget_cheap = cheap;
    T.full_prob = full_prob;
    upload(st, std::vector<int>(T.G, full), T.tbud);
  }

  void enable_cache(int log2) {
    if (log2 <= 0) return;
    const long n = 1l << log2;
    T.cache_mask = n - 1;
    T.cache_version = 1;
    T.ckey = mem.alloc<uint64_t>(n); T.cver = mem.alloc<uint32_t>(n, 0); T.ctag = mem.alloc<uint32_t>(n, 0xff);
    T.cval = mem.alloc<float>(n); T.cn = mem.alloc<int16_t>(n); T.clp = mem.alloc<float>(n * CACHE_MOVES);
  }
  void invalidate_cache() { T.cache_version++; }  // after a weights update
  unsigned long long cache_hits() const { return read(st, T.cache_hits); }
  size_t work_bytes() const { return model::Work::bytes(Bmax, false); }
  void set_arena(char* a) {
    arena = a;
    work.carve(arena, Bmax, false);
  }

  void evaluate(int count) {
    if (count == 0) return;
    if (fake) {
      cuda::launch(st, cuda::distribute<64>(count), fake_priors_k, T, count);
      evals += count;
      return;
    }
    for (int off = 0; off < count; off += Bmax) {
      const int n = std::min(Bmax, count - off);
      model::forward_infer(*net, work, n, st, T.ev_obs + off);
      cuda::launch(st, cuda::distribute<256>(n * 32), write_priors_k, T, model::head_w(*net), work.xfs, n, off);
    }
    evals += count;
  }

  // new trees at the games' current positions (root evaluated)
  void begin() {
    cuda::launch(st, cuda::distribute<256>(T.G), reset_trees_k, T);
    cuda::launch(st, cuda::distribute<64>(T.G), root_init_k, T);
    evaluate(T.G);
  }
  // one PMCTS iteration on all trees; returns the number of new evaluations
  int iterate() {
    fill(st, T.counters, 4, 0);
    last_seed = mix64_host(seed++);
    cuda::launch(st, cuda::distribute<256>((long)T.P * 32), select_k, T, C, last_seed);
    cuda::launch(st,
                 cuda::make_config(cuda::block_dims((C.N + 31) / 32 * 32), cuda::grid_dims(T.G),
                                   cuda::dynamic_shared_memory<long long[]>(C.N)),
                 dedup_k, T, C);
    cuda::launch(st, cuda::distribute<256>((long)T.P * 32), expand_k, T);
    download(st, T.counters, 4, counters->data());
    const int leaves = (*counters)[0], n = (*counters)[1];
    evaluate(n);
    backup(leaves);
    return n;
  }

  // re-root every tree on d_newroot[g] (0 keep, r > 0 subtree of node r, -1 clear)
  void compact(const int* d_newroot) {
    if (rows) {  // cleared trees (-1) get their new root from root_init_list_k
      fill(st, keep + T.G, 1, 0);
      cuda::launch(st, cuda::distribute<256>(T.G), list_moving_k, T.G, d_newroot, keep, keep + T.G);
      cuda::launch(st, blocks<256>(rows), reroot_list_k, T, alt, d_newroot, keep, keep + T.G, newidx, newe0);
      return;
    }
    const long NN = (long)T.G * T.NC;
    cuda::launch(st, cuda::distribute<256>(NN), mark_k, T, d_newroot, keep);
    if (T.NC <= 256) cuda::launch(st, blocks<128>(T.G), scan_k<128>, T, keep, newidx, newe0);
    else cuda::launch(st, blocks<1024>(T.G), scan_k<1024>, T, keep, newidx, newe0);
    cuda::launch(st, cuda::distribute<256>(NN), scatter_k, T, alt, d_newroot, keep, newidx, newe0);
    const NodeBufs cur = get_bufs(T);
    set_bufs(T, alt);
    alt = cur;
  }

  // engine / tests: re-root (host array, same convention); cleared trees get a fresh, evaluated root
  void reroot(const std::vector<int>& h_newroot) {
    upload(st, h_newroot, newroot);
    compact(newroot);
    std::vector<int> list;
    for (int g = 0; g < T.G; g++)
      if (h_newroot[g] < 0) list.push_back(g);
    if (list.empty()) return;
    const int n = (int)list.size();
    upload(st, list, rinit_list);
    upload(st, &n, 1, rinit_count);
    fill(st, T.counters, 4, 0);
    cuda::launch(st, cuda::distribute<64>(n), root_init_list_k, T, rinit_list, rinit_count, 0);
    evaluate(n);
  }

  // Self-play: one step of the asynchronous search (see advance_k). Returns the evaluations done;
  // moves played in the step are added to `moves`.
  int step(int random_plies, uint64_t move_seed, Sample* staging, const FinishedGames& fin) {
    fill(st, T.counters, 4, 0);
    fill(st, rinit_count, 1, 0);
    cuda::launch(st, cuda::distribute<256>((long)T.G * 32), advance_k, T, C, random_plies, move_seed, staging, newroot,
                 rinit_list, rinit_count, fin, stats);
    compact(newroot);
    cuda::launch(st, cuda::distribute<128>(T.G), root_init_list_k, T, rinit_list, rinit_count, 1);
    last_seed = mix64_host(seed++);
    cuda::launch(st, cuda::distribute<256>((long)T.P * 32), select_k, T, C, last_seed);
    cuda::launch(st,
                 cuda::make_config(cuda::block_dims((C.N + 31) / 32 * 32), cuda::grid_dims(T.G),
                                   cuda::dynamic_shared_memory<long long[]>(C.N)),
                 dedup_k, T, C);
    cuda::launch(st, cuda::distribute<256>((long)T.P * 32), expand_k, T);
    download(st, T.counters, 4, counters->data());
    const int leaves = (*counters)[0], n = (*counters)[1];
    moves += (*counters)[3];
    evaluate(n);
    backup(leaves);
    return n;
  }
  void backup(int leaves) {
    if (leaves == 0) return;  // every tree waits (first self-play step)
    cuda::launch(st, cuda::distribute<256>((long)leaves * 32), backup_k, T, C);
    cuda::launch(st, cuda::distribute<256>((long)T.P * MAXD), finalize_k, T);
  }

  // full search (C.M iterations) for all G trees
  void run() {
    begin();
    for (int it = 0; it < C.M; it++) iterate();
  }

  static uint64_t mix64_host(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  }
};

// ------------------------------------------------------------------ continuous batching (engine)
// One tree (G = 1), F particle slots, no iterations: every particle goes through select -> expand ->
// evaluate -> back up on its own, like sequences in LLM continuous batching.
//   workers   one persistent kernel, a block per SM: each takes the next queued leaf, runs the
//             network on it, writes the priors of its legal moves and flags the slot as landed.
//             No launches and no batch to wait for: an SM is never idle while a leaf is queued.
//   rounds    a CUDA graph launched back to back on the tree stream (the remaining SMs):
//     collect   waits until min_batch slots can make progress (or nothing is being evaluated);
//               publishes landed evaluations (M = 1); a slot whose leaf has a value (landed, cache
//               hit, terminal, or evaluated for another particle) is ready
//     backup    the ready particles, as one importance-weighted batch (those on the same leaf merge);
//               min_batch keeps it large enough for the self-normalised weights to mean something
//     select    a new particle in every free slot; it stops at a leaf that is still pending
//     expand    new leaves; the ones that need the network are queued
// The host only keeps rounds enqueued and watches the clock. sync: collect waits for all slots, i.e.
// the paper's synchronous PMCTS with N = F (checked node for node). Otherwise the tree depends on the
// order in which evaluations land, so searches are not bit-reproducible.
struct FlowCtl {  // pinned, shared with the device
  template <class T>
  using atomic = cuda::atomic<T, cuda::thread_scope_system>;
  atomic<long long> target{0};           // host -> device: total particles that may be started
  atomic<int> inflight{0}, full{0};      // device -> host, after a round
  atomic<long long> started{0};
  atomic<unsigned long long> evals{0}, trav{0};
  atomic<unsigned long long> seq{0};     // rounds finished; released after the fields above
};

__global__ void collect_k(Trees T, int minb, const FlowCtl* ctl) {
  extern __shared__ int sm[];
  const int F = T.P, p = block_thread();
  int* key = sm;             // [F] -2 free, -1 waiting, else leaf * 2 + (terminal arrival)
  int* cnt = sm + F;         // slots: [0] can make progress, [1] waiting for an evaluation, [2] may start
  const int kind = p < F ? T.pkind[p] : -1, leaf = kind >= 0 ? T.pleaf[p] : -1;
  const bool pend = kind >= 0 && T.Mm[leaf] == 0.f;
  if (p == 0) {
    T.counters[0] = T.counters[2] = 0;
    cnt[2] = (int)min((long long)F, max(0ll, ctl->target.load(cuda::memory_order_relaxed) - *T.started));
  }
  bool landed = false;
  while (true) {
    if (p == 0) cnt[0] = cnt[1] = 0;
    if (kind == 0 && pend && !landed)
      landed = device_atomic(T.evdone[p]).load(cuda::memory_order_acquire);
    __syncthreads();
    if (p < F) {
      if (pend && kind == 0 && !landed) block_atomic(cnt[1]).fetch_add(1, cuda::memory_order_relaxed);
      if (kind < 0 ? cnt[2] > 0 : !pend || landed)  // free (and refillable), or ready
        block_atomic(cnt[0]).fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();
    // a waiting slot always has an owner (kind 0) whose evaluation is queued or running
    const bool go = cnt[1] == 0 || cnt[0] >= minb;
    __syncthreads();
    if (go) break;
  }
  if (landed) {
    device_atomic(T.evdone[p]).store(0, cuda::memory_order_relaxed);
    T.Mm[leaf] = 1.f;
  }
  __syncthreads();
  if (p < F) key[p] = kind < 0 ? -2 : T.Mm[leaf] == 0.f ? -1 : leaf * 2 + (kind == 1);
  __syncthreads();
  int before = 0, count = 0, owner = p;
  if (p < F)
    for (int q = 0; q < F; q++) {
      const int k = key[q];
      before += q < p && k != -1;
      if (k >= 0 && k == key[p]) {
        count++;
        if (q < owner) owner = q;
      }
    }
  if (p < F && key[p] != -1) T.fslot[before] = p;
  if (count && owner == p) {
    const int u = fetch_add(T.counters[0], 1);
    T.uq_part[u] = p;
    T.uq_count[u] = count;
  }
  if (p == F - 1) {
    const int nf = before + (key[p] != -1);
    T.nsel[0] = nf;
    T.nsel[1] = min(nf, cnt[2]);
    *T.started += T.nsel[1];
  }
}

// new particles with the same new leaf merge; the first one owns the leaf's evaluation
__global__ void dedup_flow_k(Trees T) {
  extern __shared__ int sm[];
  const int i = block_thread(), n = T.nsel[1], F = T.P;
  int *edge = sm, *newn = sm + F;
  const int p = i < n ? T.fslot[i] : -1;
  const int kind = i < n ? T.pkind[p] : 2, d = i < n ? T.plen[p] : 0;
  int e = -1, pn = -1;
  if (kind == 0 || kind == 3) {
    pn = T.pnode[(long)p * MAXD + d - 1];
    e = T.edge0[pn] + T.pedge[(long)p * MAXD + d - 1];
  }
  if (i == 0) T.counters[0] = 0;
  if (i < F) edge[i] = kind == 0 ? e : -1;
  __syncthreads();
  int owner = i, count = 0;
  if (kind == 0) {
    for (int j = 0; j < n; j++)
      if (edge[j] == e) {
        if (j < owner) owner = j;
        count++;
      }
    if (owner == i) {
      int x = fetch_add(T.nnodes[0], 1);
      if (x >= T.NC) {  // node pool full: drop this leaf
        T.full[0] = 1;
        x = -1;
      } else {
        T.echild[e] = x;
        T.parent[x] = pn;
        T.depth[x] = T.depth[pn] + 1;
        T.pos[x] = T.pos[pn];
        T.nedge[x] = 0;
        T.term[x] = 0;
        T.npass[x] = count;
        const int u = fetch_add(T.counters[0], 1);
        T.uq_part[u] = p;
        T.uq_node[u] = x;
      }
      newn[i] = x;
    }
  }
  __syncthreads();
  if (i >= n) return;
  int leaf = -1;
  if (kind == 0) {
    leaf = newn[owner];
    if (owner != i) T.pkind[p] = 3;  // waits for the owner's evaluation
  } else if (kind == 3) {
    leaf = T.echild[e];
  } else if (kind == 1) {
    leaf = T.pnode[(long)p * MAXD + d];
  }
  T.pleaf[p] = leaf;
  if (leaf < 0) T.pkind[p] = -1;
}

// end of a round: report to the host
__global__ void status_k(Trees T, FlowCtl* ctl) {
  __shared__ int nf;
  const int p = block_thread();
  if (p == 0) nf = 0;
  __syncthreads();
  if (p < T.P && T.pkind[p] >= 0) block_atomic(nf).fetch_add(1, cuda::memory_order_relaxed);
  __syncthreads();
  if (p == 0) {
    constexpr auto relaxed = cuda::memory_order_relaxed;
    ctl->inflight.store(nf, relaxed);
    ctl->started.store(*T.started, relaxed);
    ctl->full.store(T.full[0], relaxed);
    ctl->evals.store(*T.qtail, relaxed);
    ctl->trav.store(T.trav ? *T.trav : 0, relaxed);
    *T.rseed += T.nsel[1] > 0;
    ctl->seq.store(ctl->seq.load(relaxed) + 1, cuda::memory_order_release);
  }
}

// Persistent evaluation workers, one position per block at a time, until *stop. What the tree kernels
// write while a worker runs is published by the release store of the queue entry (expand_k) and read
// after the acquire fence that follows taking it; results are published by evdone, for collect_k.
template <bool FAKE>
__global__ void __launch_bounds__(model::NW * 32, 1)
    worker_k(const model::NetW W, const model::HeadW H, Trees T, unsigned long long* qhead, int* stop) {
  using namespace model;
  extern __shared__ __align__(128) char nk_sm[];
  __shared__ int s_slot, s_node, s_n, s_e0, s_ins;
  __shared__ uint64_t s_key;
  __shared__ float s_val;
  char* sm = nk_sm;
  const int tid = block_thread(), w = tid >> 5, lane = tid & 31, g = lane >> 2;
  while (true) {
    if (tid == 0) {
      const auto q = device_atomic(T.evq[(int)fetch_add(*qhead, 1) & T.qmask]);
      int s = -1;
      while ((s = q.load(cuda::memory_order_relaxed)) < 0 && !device_atomic(*stop).load(cuda::memory_order_relaxed))
        __nanosleep(200);
      s_slot = s;
      if (s >= 0) {
        device_fence(cuda::memory_order_acquire);
        q.store(-1, cuda::memory_order_relaxed);
        const int nd = T.pleaf[s];
        s_node = nd;
        s_key = T.ev_key[s];
        s_n = T.nedge[nd];
        s_e0 = T.edge0[nd];
      }
    }
    __syncthreads();
    if (s_slot < 0) return;
    if constexpr (FAKE) {
      if (tid == 0) fake_eval(T, 0, s_node, s_key);
    } else {
      chess::ObsC* obs = (chess::ObsC*)(sm + SM_LAM);  // free until the position module
      for (int i = tid; i < (int)sizeof(chess::ObsC) / 4; i += NW * 32)
        ((uint32_t*)obs)[i] = ((const uint32_t*)&T.ev_obs[s_slot])[i];
      __syncthreads();
      float x[NTT][4];
      nk_body<true>(W, obs, nullptr, nullptr, sm, x);
      __syncthreads();
      const int node = s_node, n = s_n, e0 = s_e0;  // (not kept in registers during the network)
      float* row = (float*)sm;  // [2][D] final VAL, POL rows
      float2* red = (float2*)(row + 2 * D);
      int16_t* acts = (int16_t*)(red + NW);
      if ((lane & 3) == 0) {
        float* d = row + w * 16 + g;
        d[0] = x[NTT - 1][0]; d[D] = x[NTT - 1][1]; d[8] = x[NTT - 1][2]; d[D + 8] = x[NTT - 1][3];
      }
      if (tid < n) acts[tid] = T.eact[e0 + tid];
      __syncthreads();
      float l = -INFINITY;
      if (32 * w < n) l = move_logits(H, row + D, acts, n, 32 * w, lane);  // warp w: moves 32 w ..
      const float wm = warp_max(l), ws = warp_sum(tid < n ? __expf(l - wm) : 0.f);
      if (lane == 0) red[w] = make_float2(wm, ws);
      const long ci = (long)(s_key & (uint64_t)T.cache_mask);
      if (w == 0) {
        const float v = value_head(H, row, lane);
        if (lane == 0) { s_val = v; s_ins = cache_claim(T, ci); }
      }
      __syncthreads();
      float mx = -INFINITY, sum = 0.f;
#pragma unroll
      for (int i = 0; i < NW; i++) mx = fmaxf(mx, red[i].x);
#pragma unroll
      for (int i = 0; i < NW; i++) sum += 32 * i < n ? red[i].y * __expf(red[i].x - mx) : 0.f;
      if (tid < n) {
        const float lp = l - mx - __logf(sum);
        T.elogp[e0 + tid] = lp;
        if (s_ins) T.clp[ci * CACHE_MOVES + tid] = lp;
      }
      device_fence(cuda::memory_order_release);  // every thread wrote priors
      __syncthreads();
      if (tid == 0) {
        T.vraw[node] = T.v[node] = s_val;
        if (s_ins) cache_commit(T, ci, s_key, n, s_val);
      }
    }
    if (tid == 0) device_atomic(T.evdone[s_slot]).store(1, cuda::memory_order_release);
    __syncthreads();
  }
}

struct Flow {
  Search* S = nullptr;
  int F = 0, minb = 0, workers = 0;
  Trees base{};                  // Flow fields (the node buffers are taken from S->T)
  DeviceMemory mem;
  std::optional<PinnedArray<std::byte>> ctl_mem;
  FlowCtl* ctl = nullptr;
  unsigned long long* qhead = nullptr;
  int* stop = nullptr;
  cuda::stream ts{cuda::no_init}, ws{cuda::no_init}, cs{cuda::no_init};  // tree rounds, workers, control
  struct RoundGraph { int* key = nullptr; GraphExec g; } graphs[2];  // one per node buffer set (re-rooting swaps them)
  unsigned long long rounds = 0;
  bool running = false;
  static constexpr int DEPTH = 2;  // rounds enqueued ahead

  // S must have been initialised with G = 1 and C.N = particles. sync: min_batch is ignored
  void init(Search& s, int particles, int min_batch, bool sync, int nworkers = 0) {
    S = &s;
    F = particles;
    minb = sync ? INT_MAX : std::max(1, std::min(min_batch, F));
    if (S->T.G != 1 || S->T.P != F || F > 1024) { fprintf(stderr, "Flow: bad Search shape\n"); exit(1); }
    const int sms = S->st.device().attribute(cuda::device_attributes::multiprocessor_count);
    // a worker fills its SM; the tree kernels need some of their own or they could never run
    workers = std::max(1, std::min({nworkers > 0 ? nworkers : sms * 15 / 16, sms - std::min(8, sms / 2), F}));
    int q = 1;
    while (q < 2 * F) q <<= 1;
    mem = DeviceMemory(S->st);
    base.fslot = mem.alloc<int>(F);
    base.nsel = mem.alloc<int>(2);
    base.started = mem.alloc<long long>(1, 0);
    base.pleaf = mem.alloc<int>(F);
    base.evdone = mem.alloc<int>(F, 0);
    base.evq = mem.alloc<int>(q, 0xff);
    base.qtail = mem.alloc<unsigned long long>(1, 0);
    base.rseed = mem.alloc<uint64_t>(1);
    base.qmask = q - 1;
    qhead = mem.alloc<unsigned long long>(1);
    stop = mem.alloc<int>(1);
    upload(S->st, &S->seed, 1, base.rseed);
    fill(S->st, S->T.pkind, F, 0xff);  // all slots free
    ctl_mem.emplace(S->st, sizeof(FlowCtl));
    ctl = new (ctl_mem->data()) FlowCtl;
    ts = cuda::stream(DEVICE, -5);
    ws = cuda::stream(DEVICE);
    cs = cuda::stream(DEVICE);
    S->st.sync();
  }

  Trees view() const {
    Trees v = S->T;
    v.fslot = base.fslot; v.nsel = base.nsel; v.started = base.started; v.pleaf = base.pleaf;
    v.evdone = base.evdone; v.evq = base.evq; v.qtail = base.qtail; v.rseed = base.rseed; v.qmask = base.qmask;
    return v;
  }

  const GraphExec& graph() {
    const Trees v = view();
    int gi = 0;
    for (; gi < 2; gi++)
      if (!graphs[gi].key || graphs[gi].key == v.parent) break;
    if (gi == 2) { fprintf(stderr, "Flow: unknown node buffers\n"); exit(1); }
    if (!graphs[gi].key) {
      const int T1 = (F + 31) / 32 * 32, W = cdiv((long)F * 32, 256);
      graphs[gi].g = capture_graph(ts, [&] {
        cuda::launch(ts,
                     cuda::make_config(cuda::block_dims(T1), cuda::grid_dims(1), cuda::dynamic_shared_memory<int[]>(F + 3)),
                     collect_k, v, minb, ctl);
        cuda::launch(ts, blocks<256>(W), backup_k, v, S->C);
        cuda::launch(ts, blocks<256>(4), finalize_k, v);
        cuda::launch(ts, blocks<256>(W), select_k, v, S->C, 0);
        cuda::launch(ts,
                     cuda::make_config(cuda::block_dims(T1), cuda::grid_dims(1), cuda::dynamic_shared_memory<int[]>(2 * F)),
                     dedup_flow_k, v);
        cuda::launch(ts, blocks<256>(W), expand_k, v);
        cuda::launch(ts, cuda::make_config(cuda::block_dims(T1), cuda::grid_dims(1)), status_k, v, ctl);
      });
      graphs[gi].key = v.parent;
    }
    return graphs[gi].g;
  }

  // spin until round r has finished (GPU errors are reported instead of hanging)
  void wait_round(unsigned long long r) {
    for (long i = 1; ctl->seq.load(cuda::memory_order_acquire) < r; i++) {
      __builtin_ia32_pause();
      if (i % 1000000 == 0)
        for (cuda::stream_ref s : {cuda::stream_ref(ts), cuda::stream_ref(ws)}) (void)s.is_done();  // throws on error
    }
  }
  void launch_round() {
    graph().launch(ts);
    rounds++;
  }

  // The search runs between start() and finish(). While the workers are resident nothing may wait for
  // the whole device (cudaDeviceSynchronize, first use of a kernel).
  void start() {
    S->st.sync();
    ctl->target = ctl->started.load();  // an empty round first: loads the graph before the workers occupy the GPU
    launch_round();
    ts.sync();
    fill(ws, stop, 1, 0);
    copy(ws, base.qtail, 1, qhead);
    const Trees v = view();
    static const model::NetW none{};
    if (S->fake) cuda::launch(ws, blocks<model::NW * 32>(workers), worker_k<true>, none, model::HeadW{}, v, qhead,
                 stop);
    else
      cuda::launch(ws,
                   blocks<model::NW * 32>(workers, shared_bytes<model::NK_SMEM_ALLOC>()),
                   worker_k<false>, *S->net->netk, model::head_w(*S->net), v, qhead, stop);
    running = true;
    ctl->target = LLONG_MAX;
  }
  // keep DEPTH rounds enqueued; returns when the oldest one has finished
  void step() {
    launch_round();
    wait_round(rounds - (DEPTH - 1));
  }
  // everything in flight lands and is backed up; the workers exit
  void finish() {
    if (!running) return;
    if (ctl->target > ctl->started) ctl->target = 0;
    wait_round(rounds);
    while (ctl->inflight > 0) {
      launch_round();
      wait_round(rounds);
    }
    fill(cs, stop, 1, 1);
    ws.sync();
    ts.sync();
    running = false;
  }
  // start exactly n more particles and back all of them up (tests)
  void run(long n) {
    const long long t = ctl->started + n;
    start();
    ctl->target = t;
    while (ctl->started < t) step();
    finish();
  }
  long evals() const { return (long)ctl->evals; }
  long sims() const { return (long)ctl->started; }
};

}  // namespace pmcts
