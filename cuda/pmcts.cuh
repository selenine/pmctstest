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
//   expand   one thread per new node: play the move, terminal test (PGX rules incl. repetition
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
// subtree, per-tree prefix sums, scatter into a second buffer set, swap). Self-play runs the G trees
// asynchronously: each step does one iteration on every tree; a tree that has reached its budget
// first plays its move, re-roots and goes on, so the evaluation batch stays full.
#pragma once
#include <cuda_fp16.h>
#include <climits>
#include <deque>
#include <vector>
#include <cub/block/block_scan.cuh>
#include "chess.cuh"
#include "common.cuh"
#include "fused.cuh"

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
  int* pkind;      // [P]: 0 new edge, 1 terminal node, 2 invalid, 3 pending leaf (cohort pipeline)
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
  // cohort pipeline (engine): new leaves go to a ring of qcap slots (power of two) at *qtail
  unsigned long long* qtail;  // null: slots from counters[1] (synchronous iterations)
  int qcap;
  float fake_sharp;           // tests: logit scale of the stand-in evaluator (1 = the reference's)
  unsigned long long* trav;   // if set: += nodes traversed by the particles (selection visits)
  int* counters;   // [0] uniques, [1] evals, [2] touched count, [3] moves played (self-play step)
  // NN cache: direct-mapped, keyed by a 64-bit hash of the exact network input (ObsC), entries of
  // older weights versions are misses. cache_mask < 0: disabled.
  long cache_mask;
  uint32_t cache_version, cache_stamp;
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
inline NodeBufs alloc_bufs(long NN, long NE) {
  NodeBufs b;
  b.parent = dalloc<int>(NN); b.edge0 = dalloc<int>(NN); b.nedge = dalloc<int16_t>(NN); b.depth = dalloc<int16_t>(NN);
  b.term = dalloc<uint8_t>(NN); b.reward = dalloc<float>(NN); b.v = dalloc<float>(NN); b.Mm = dalloc<float>(NN);
  b.vraw = dalloc<float>(NN); b.npass = dalloc<int>(NN); b.pos = dalloc<Pos>(NN);
  b.eact = dalloc<int16_t>(NE); b.elogp = dalloc<float>(NE); b.echild = dalloc<int>(NE);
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
  for (int o = 16; o; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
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
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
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
  const int e0 = atomicAdd(&T.nedges[g], n);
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

HD uint64_t obs_key(const ObsC& o) {
  const uint64_t* w = (const uint64_t*)&o;
  uint64_t h = 0x84222325cbf29ce4ull;
  for (int i = 0; i < (int)(sizeof(ObsC) / 8); i++) h = mix64(h ^ (w[i] + 0x9e3779b97f4a7c15ull * (i + 1)));
  return h;
}

// cache hit: fill the node's priors and value from the cache
__device__ bool cache_lookup(const Trees& T, long nb, long eb, int node, uint64_t key) {
  if (T.cache_mask < 0) return false;
  const long i = (long)(key & (uint64_t)T.cache_mask);
  const int n = T.nedge[nb + node];
  if (T.ckey[i] != key || T.cver[i] != T.cache_version || T.cn[i] != n) return false;
  const int e0 = T.edge0[nb + node];
  const float* lp = T.clp + i * CACHE_MOVES;
  for (int e = 0; e < n; e++) T.elogp[eb + e0 + e] = lp[e];
  T.vraw[nb + node] = T.v[nb + node] = T.cval[i];
  atomicAdd(T.cache_hits, 1ull);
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
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g < T.G) root_init(T, g, g);
}

// the trees in list[0 .. *count): eval slots from counters[1]; `wait` marks them for one step
__global__ void root_init_list_k(Trees T, const int* list, const int* count, int wait) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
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
  const int slot = atomicAdd(&T.counters[1], 1);
  T.ev_tree[slot] = g;
  T.ev_node[slot] = 0;
  T.ev_obs[slot] = o;
  T.ev_key[slot] = key;
  T.wait[g] = wait;
}

// ------------------------------------------------------------------ iteration kernels

__global__ void select_k(Trees T, Config C, uint64_t seed) {
  const int pidx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (pidx >= T.P) return;
  const int g = pidx / C.N;
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  int node = 0, d = 0, kind = 2, visits = 0;
  float pil = 0.f;
  const float ieta = 1.f / C.eta;
  // trees that have used their budget (waiting to move) or whose root awaits evaluation sit out
  const bool active = !T.wait[g] && T.npass[nb] < T.tbud[g];
  while (active) {
    if (lane == 0) atomicAdd(&T.npass[nb + node], 1);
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
      const float ob = __shfl_xor_sync(0xffffffffu, best, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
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
    if (T.Mm[nb + ch] == 0.f) {  // pending: expanded by an earlier cohort, evaluation in flight
      if (lane == 0) atomicAdd(&T.npass[nb + ch], 1);
      visits++;
      kind = 3;
      pil = __expf(logpi);
      break;
    }
    node = ch;
    if (d >= MAXD) { kind = 2; break; }
  }
  if (lane == 0) {
    if (T.trav && visits) atomicAdd(T.trav, (unsigned long long)visits);
    T.plen[pidx] = d;
    T.pkind[pidx] = kind;
    T.ppi[pidx] = pil;
    if (kind == 1) T.pnode[(long)pidx * MAXD + d] = node;  // terminal node stored after the path
  }
}

// one block per tree, one thread per particle
__global__ void dedup_k(Trees T, Config C) {
  const int g = blockIdx.x, n = threadIdx.x;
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
    newnode = atomicAdd(&T.nnodes[g], 1);
    if (newnode >= T.NC) {  // node pool full: drop this leaf
      T.full[g] = 1;
      return;
    }
    const int pnode = T.pnode[(long)pidx * MAXD + d - 1];
    const int e = T.edge0[nb + pnode] + T.pedge[(long)pidx * MAXD + d - 1];
    T.echild[eb + e] = newnode;
    T.parent[nb + newnode] = pnode;
    T.depth[nb + newnode] = T.depth[nb + pnode] + 1;
    T.pos[nb + newnode] = T.pos[nb + pnode];
    T.nedge[nb + newnode] = 0;
    T.term[nb + newnode] = 0;
    T.npass[nb + newnode] = count;
  }
  const int u = atomicAdd(&T.counters[0], 1);
  T.uq_part[u] = pidx;
  T.uq_count[u] = count;
  T.uq_node[u] = newnode;
}

// one thread per unique leaf: create the new node's position, terminal test, edges, observation
// one warp per unique leaf: create the new node's position, terminal test, edges, observation.
// The serial parts run in lockstep on all lanes (uniform control flow, broadcast loads); legal move
// generation is split over the lanes (lane l: squares 2l, 2l+1; stitched in square order with a
// warp prefix sum, castling last: legal_moves' order exactly).
__global__ void expand_k(Trees T) {
  const int u = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (u >= T.counters[0]) return;
  const int node = T.uq_node[u];
  if (node < 0) return;
  const int pidx = T.uq_part[u];
  const int g = pidx / (T.P / T.G);
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  const int pnode = T.parent[nb + node];
  const int e = T.edge0[nb + pnode] + T.pedge[(long)pidx * MAXD + T.plen[pidx] - 1];
  Pos p = T.pos[nb + node];
  play(p, T.eact[eb + e]);
  if (lane == 0) {
    T.pos[nb + node] = p;
    init_node_stats(T, nb + node);
  }
  // legal moves, per lane
  int8_t b[64];
  for (int s = 0; s < 64; s++) b[s] = p.board[s];
  const int ksq = king_square(b);
  int16_t mv[58];  // two squares: at most 2 * 27, + castling
  int m = gen_square(p, b, ksq, 2 * lane, mv, false);
  m += gen_square(p, b, ksq, 2 * lane + 1, mv + m, false);
  if (lane == 31) m += gen_castling(p, b, mv + m);
  int incl = m;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  const int n = __shfl_sync(0xffffffffu, incl, 31), off = incl - m;
  __syncwarp();  // the node's position is visible to all lanes
  uint64_t hs[8];
  int cnt[8];
  history_counts(T, g, node, hs, cnt);
  bool mate;
  const bool term = is_terminal_n(p, cnt[0] - 1, n, &mate);
  if (lane == 0) {
    T.reward[nb + node] = mate ? 1.f : 0.f;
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
  if (lane == 0) e0 = atomicAdd(&T.nedges[g], n);
  e0 = __shfl_sync(0xffffffffu, e0, 0);
  if (e0 + n > T.EC) {  // edge pool overflow: treat as a leaf with value 0 / no moves
    if (lane == 0) {
      T.full[g] = 1;
      T.nedge[nb + node] = 0;
      T.v[nb + node] = 0.f;
      T.vraw[nb + node] = 0.f;
    }
    return;
  }
  for (int i = 0; i < m; i++) {
    const long ei = eb + e0 + off + i;
    T.eact[ei] = mv[i];
    T.echild[ei] = -1;
    T.elogp[ei] = 0.f;
  }
  if (lane == 0) {
    T.edge0[nb + node] = e0;
    T.nedge[nb + node] = (int16_t)n;
  }
  ObsC o;
  node_obs(T, g, node, o, hs, cnt);
  const uint64_t key = obs_key(o);
  __syncwarp();  // edges written before the cache copies priors into them
  bool hit = false;
  if (lane == 0) hit = cache_lookup(T, nb, eb, node, key);
  if (__shfl_sync(0xffffffffu, hit, 0)) return;
  int slot = 0;
  if (lane == 0) {
    T.Mm[nb + node] = 0.f;  // pending until write_priors_k
    slot = atomicAdd(&T.counters[1], 1);
    if (T.qtail) slot = (int)(atomicAdd(T.qtail, 1ull) & (unsigned long long)(T.qcap - 1));
    T.ev_tree[slot] = g;
    T.ev_node[slot] = node;
    T.ev_key[slot] = key;
  }
  slot = __shfl_sync(0xffffffffu, slot, 0);
  static_assert(sizeof(ObsC) % 4 == 0, "ObsC words");
  const uint32_t* src = (const uint32_t*)&o;
  uint32_t* dst = (uint32_t*)&T.ev_obs[slot];
  for (int w = lane; w < (int)(sizeof(ObsC) / 4); w += 32) dst[w] = src[w];
}

// claim cache entry i for this evaluation round (first writer of the round wins)
__device__ __forceinline__ bool cache_claim(const Trees& T, long i) {
  return atomicExch(&T.ctag[i], T.cache_stamp) != T.cache_stamp;
}

// one warp per evaluated node: log-softmax of the policy logits over the node's legal moves
// pol / wdl rows 0 .. count of a chunk of evaluation slots starting at slot0
__global__ void write_priors_k(Trees T, const float* __restrict__ pol, const float* __restrict__ wdl, int count,
                               int slot0) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= (count < 0 ? T.counters[1] : count)) return;  // count < 0: this round's evaluations
  const int slot = T.qtail ? (slot0 + row) & (T.qcap - 1) : slot0 + row;
  const int g = T.ev_tree[slot], node = T.ev_node[slot];
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  const int n = T.nedge[nb + node], e0 = T.edge0[nb + node];
  const float* lg = pol + (long)row * model::NA;
  float x[LE], mx = -INFINITY;
#pragma unroll
  for (int k = 0; k < LE; k++) {
    const int e = lane + 32 * k;
    x[k] = e < n ? lg[T.eact[eb + e0 + e]] : -INFINITY;
    mx = fmaxf(mx, x[k]);
  }
  mx = wmax(mx);
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < LE; k++) s += lane + 32 * k < n ? __expf(x[k] - mx) : 0.f;
  const float lse = mx + __logf(wsum(s));
  const uint64_t key = T.ev_key[slot];
  const long ci = (long)(key & (uint64_t)T.cache_mask);
  bool ins = false;
  if (T.cache_mask >= 0 && lane == 0) ins = cache_claim(T, ci);
  ins = __shfl_sync(0xffffffffu, ins, 0);
#pragma unroll
  for (int k = 0; k < LE; k++) {
    const int e = lane + 32 * k;
    if (e < n) {
      T.elogp[eb + e0 + e] = x[k] - lse;
      if (ins) T.clp[ci * CACHE_MOVES + e] = x[k] - lse;
    }
  }
  if (lane == 0) {
    const float* w = wdl + (long)row * 3;
    const float m3 = fmaxf(w[0], fmaxf(w[1], w[2]));
    const float a = __expf(w[0] - m3), b = __expf(w[1] - m3), c = __expf(w[2] - m3);
    const float val = (a - c) / (a + b + c);
    T.vraw[nb + node] = val;
    T.v[nb + node] = val;
    T.Mm[nb + node] = 1.f;
    if (ins) {
      T.ckey[ci] = key;
      T.cver[ci] = T.cache_version;
      T.cn[ci] = (int16_t)n;
      T.cval[ci] = val;
    }
  }
}

__global__ void fake_priors_k(Trees T, int count, int slot0 = 0) {  // count < 0: this round's evaluations
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= (count < 0 ? T.counters[1] : count)) return;
  const int slot = T.qtail ? (slot0 + row) & (T.qcap - 1) : slot0 + row;
  const int g = T.ev_tree[slot], node = T.ev_node[slot];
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
  T.Mm[nb + node] = 1.f;
  if (T.cache_mask < 0) return;
  const uint64_t key = T.ev_key[slot];
  const long ci = (long)(key & (uint64_t)T.cache_mask);
  if (!cache_claim(T, ci)) return;
  for (int e = 0; e < n; e++) T.clp[ci * CACHE_MOVES + e] = T.elogp[eb + e0 + e];
  T.ckey[ci] = key;
  T.cver[ci] = T.cache_version;
  T.cn[ci] = (int16_t)n;
  T.cval[ci] = T.v[nb + node];
}

__device__ __forceinline__ void touch(const Trees& T, long gi) {
  if (atomicExch(&T.touched[gi], 1) == 0) {
    const int k = atomicAdd(&T.counters[2], 1);
    T.touch_list[k] = (int)gi;
  }
}

// one warp per unique leaf: post-expansion reweighting + upward walk
__global__ void backup_k(Trees T, Config C) {
  const int u = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (u >= T.counters[0]) return;
  const int pidx = T.uq_part[u], count = T.uq_count[u];
  const int g = pidx / C.N;
  const long nb = (long)g * T.NC, eb = (long)g * T.EC;
  const int d = T.plen[pidx], kind = T.pkind[pidx];
  const long pb = (long)pidx * MAXD;
  float w, nu;
  int t;
  if (kind == 0 || kind == 3) {  // new leaf, or a leaf expanded by an earlier cohort (now evaluated)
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
      atomicAdd(&T.S1[gi], w);
      atomicAdd(&T.S3[gi], w * w);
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
    atomicAdd(&T.S1[gi], w);
    atomicAdd(&T.S2[gi], w * nu);
    atomicAdd(&T.S3[gi], w * w);
    touch(T, gi);
    if (t > 0) {
      nu = T.reward[gi] - nu;
      w *= T.pratio[pb + t - 1];
    }
  }
}

__global__ void finalize_k(Trees T) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T.counters[2]) return;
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

// ------------------------------------------------------------------ re-rooting (tree reuse)
// newroot[g]: 0 keep the tree, r > 0 make node r the root (its subtree survives), -1 clear.

__global__ void mark_k(Trees T, const int* __restrict__ newroot, int* __restrict__ keep) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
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
  const int g = blockIdx.x;
  const long nb = (long)g * T.NC;
  const int n = min(T.nnodes[g], T.NC);
  if (threadIdx.x == 0) carry_n = carry_e = 0;
  __syncthreads();
  for (int base = 0; base < n; base += BT) {
    const int x = base + threadIdx.x;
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
    if (threadIdx.x == 0) { carry_n += tn; carry_e += te; }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    T.nnodes[g] = carry_n;
    T.nedges[g] = carry_e;
    T.full[g] = 0;
  }
}

__global__ void scatter_k(Trees T, NodeBufs A, const int* __restrict__ newroot, const int* __restrict__ keep,
                          const int* __restrict__ newidx, const int* __restrict__ newe0) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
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
    const float ob = __shfl_xor_sync(0xffffffffu, best, o);
    const int oe = __shfl_xor_sync(0xffffffffu, be, o);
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
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int ok = __shfl_xor_sync(0xffffffffu, bk, o);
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
  const int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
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
  const int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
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
      atomicAdd(&T.counters[3], 1);
      atomicAdd(&stats[1], 1ull);
      atomicAdd(&stats[2], (unsigned long long)T.tbud[g]);
      if (full) atomicAdd(&stats[3], 1ull);
      T.tbud[g] = T.full_prob >= 1.f || uniform01(seed ^ ((uint64_t)g << 20) ^ (1ull << 60)) < T.full_prob
                      ? T.budget
                      : T.budget_cheap;
      if (term) {
        const int k = atomicAdd(fin.count, 1);
        fin.game[k] = g;
        fin.len[k] = T.nrec[g];
        fin.plies[k] = T.games[g].cur.step;
        fin.result[k] = r;
        T.nrec[g] = 0;
        game_init(T.games[g]);
        nr = -1;
      } else if (child > 0 && T.nedge[nb + child] > 0) {
        nr = child;
        atomicAdd(&stats[0], (unsigned long long)T.npass[nb + child]);
      } else {
        nr = -1;
      }
    }
  }
  if (lane == 0) {
    newroot[g] = nr;
    if (nr < 0) rinit_list[atomicAdd(rinit_count, 1)] = g;
  }
}

// ------------------------------------------------------------------ host-side driver

struct Search {
  Trees T{};
  Config C;
  model::Model* net = nullptr;
  model::Work work;
  char* arena = nullptr;
  int Bmax = 0;   // evaluation slots
  int Bwork = 0;  // positions per forward
  static constexpr int EV_CHUNK = 16384;
  int* h_counters = nullptr;  // pinned
  uint64_t seed = 1;
  long evals = 0;
  bool fake = false;     // tests: deterministic stand-in evaluator instead of the network
  uint64_t last_seed = 0;
  NodeBufs alt{};        // second buffer set for re-rooting
  int *keep = nullptr, *newidx = nullptr, *newe0 = nullptr;  // [G * NC]
  int *newroot = nullptr, *rinit_list = nullptr, *rinit_count = nullptr;
  unsigned long long* stats = nullptr;  // self-play: see advance_k
  long moves = 0;                       // self-play moves played (host total)

  // G trees, node capacity NC, edge capacity EC per tree
  void init(model::Model* m, int G, const Config& cfg, int NC, int EC, uint64_t sd) {
    net = m;
    C = cfg;
    seed = sd;
    T.G = G;
    T.NC = NC;
    T.EC = EC;
    T.P = G * C.N;
    const long NN = (long)G * NC, NE = (long)G * EC, P = T.P;
    set_bufs(T, alloc_bufs(NN, NE));
    alt = alloc_bufs(NN, NE);
    T.S1 = dalloc<float>(NN); T.S2 = dalloc<float>(NN); T.S3 = dalloc<float>(NN);
    T.touched = dalloc<int>(NN);
    CK(cudaMemset(T.S1, 0, NN * 4)); CK(cudaMemset(T.S2, 0, NN * 4)); CK(cudaMemset(T.S3, 0, NN * 4));
    CK(cudaMemset(T.touched, 0, NN * 4));
    T.nnodes = dalloc<int>(G); T.nedges = dalloc<int>(G); T.full = dalloc<int>(G); T.wait = dalloc<int>(G);
    CK(cudaMemset(T.nnodes, 0, G * 4)); CK(cudaMemset(T.wait, 0, G * 4));
    keep = dalloc<int>(NN); newidx = dalloc<int>(NN); newe0 = dalloc<int>(NN);
    newroot = dalloc<int>(G); rinit_list = dalloc<int>(G); rinit_count = dalloc<int>(1);
    stats = dalloc<unsigned long long>(4);
    CK(cudaMemset(stats, 0, 32));
    T.tbud = dalloc<int>(G);
    T.nrec = dalloc<int>(G);
    CK(cudaMemset(T.nrec, 0, G * 4));
    set_budget(INT_MAX, INT_MAX, 1.f);
    T.pnode = dalloc<int>(P * (MAXD + 1)); T.pedge = dalloc<int16_t>(P * MAXD); T.pratio = dalloc<float>(P * MAXD);
    T.plen = dalloc<int>(P); T.pkind = dalloc<int>(P); T.ppi = dalloc<float>(P);
    T.uq_part = dalloc<int>(P); T.uq_count = dalloc<int>(P); T.uq_node = dalloc<int>(P);
    const long S = (std::max<long>(P, G) + 511) / 512 * 512 + G;
    T.ev_tree = dalloc<int>(S); T.ev_node = dalloc<int>(S); T.ev_key = dalloc<uint64_t>(S);
    T.ev_obs = dalloc<ObsC>(S + 512);  // + padding of the last forward
    T.cache_mask = -1;
    T.fake_sharp = 1.f;
    T.cache_hits = dalloc<unsigned long long>(1);
    CK(cudaMemset(T.cache_hits, 0, 8));
    T.counters = dalloc<int>(4);
    T.touch_list = dalloc<int>(P * (MAXD + 1));
    T.games = dalloc<GameHist>(G);
    CK(cudaMallocHost(&h_counters, 16));
    Bmax = (int)std::max<long>(P, G);
    Bmax = (Bmax + 511) / 512 * 512;
    Bwork = std::min(Bmax, EV_CHUNK);
  }
  // NN cache with 2^log2 entries (~0.9 KB each); 0 disables
  // per-move budget (particles through the root); full_prob < 1: playout-cap randomization
  void set_budget(int full, int cheap, float full_prob) {
    T.budget = full;
    T.budget_cheap = cheap;
    T.full_prob = full_prob;
    std::vector<int> h(T.G, full);
    CK(cudaMemcpy(T.tbud, h.data(), T.G * 4, cudaMemcpyHostToDevice));
  }

  void enable_cache(int log2) {
    if (log2 <= 0) return;
    const long n = 1l << log2;
    T.cache_mask = n - 1;
    T.cache_version = 1;
    T.cache_stamp = 0;
    T.ckey = dalloc<uint64_t>(n); T.cver = dalloc<uint32_t>(n); T.ctag = dalloc<uint32_t>(n);
    T.cval = dalloc<float>(n); T.cn = dalloc<int16_t>(n); T.clp = dalloc<float>(n * CACHE_MOVES);
    CK(cudaMemset(T.cver, 0, n * 4));
    CK(cudaMemset(T.ctag, 0xff, n * 4));
  }
  void invalidate_cache() { T.cache_version++; }  // after a weights update
  unsigned long long cache_hits() const {
    unsigned long long h = 0;
    CK(cudaMemcpy(&h, T.cache_hits, 8, cudaMemcpyDeviceToHost));
    return h;
  }
  size_t work_bytes() const { return model::Work::bytes(Bwork, false); }
  void set_arena(char* a) {
    arena = a;
    work.carve(arena, Bwork, false);
  }

  void evaluate(int count) {
    if (count == 0) return;
    T.cache_stamp++;  // passed by value to the prior-writing kernels
    if (fake) {
      fake_priors_k<<<cdiv(count, 64), 64>>>(T, count);
      evals += count;
      return;
    }
    cudaStream_t s = net->st;
    // forwards of at most Bwork positions (throughput is flat beyond ~16K, and the workspace stays
    // fixed however many trees there are)
    for (int off = 0; off < count; off += Bwork) {
      const int n = std::min(Bwork, count - off);
      // bucket batch sizes so only a few dozen GEMM shapes are ever tuned (padding costs < 3%)
      const int q = n <= 256 ? 32 : n <= 2048 ? 128 : 512;
      const int B = std::min((n + q - 1) / q * q, Bwork);
      if (B > n) CK(cudaMemsetAsync(T.ev_obs + off + n, 0, (size_t)(B - n) * sizeof(ObsC), s));
      model::encode_obs_k<<<B, 256, 0, s>>>(T.ev_obs + off, B, work.obs);
      model::forward_infer(*net, work, B);
      write_priors_k<<<cdiv(n * 32, 256), 256, 0, s>>>(T, work.pol, work.wdl, n, off);
    }
    evals += count;
  }

  // new trees at the games' current positions (root evaluated)
  void begin() {
    cudaStream_t s = stream();
    reset_trees_k<<<cdiv(T.G, 256), 256, 0, s>>>(T);
    root_init_k<<<cdiv(T.G, 64), 64, 0, s>>>(T);
    evaluate(T.G);
  }
  // one PMCTS iteration on all trees; returns the number of new evaluations
  int iterate() {
    cudaStream_t s = stream();
    CK(cudaMemsetAsync(T.counters, 0, 16, s));
    last_seed = mix64_host(seed++);
    select_k<<<cdiv((long)T.P * 32, 256), 256, 0, s>>>(T, C, last_seed);
    dedup_k<<<T.G, (C.N + 31) / 32 * 32, C.N * sizeof(long long), s>>>(T, C);
    expand_k<<<cdiv((long)T.P * 32, 256), 256, 0, s>>>(T);
    CK(cudaMemcpyAsync(h_counters, T.counters, 16, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    const int n = h_counters[1];
    evaluate(n);
    backup_k<<<cdiv((long)h_counters[0] * 32, 256), 256, 0, s>>>(T, C);
    finalize_k<<<cdiv((long)T.P * MAXD, 256), 256, 0, s>>>(T);
    return n;
  }
  cudaStream_t stream() const { return fake ? 0 : net->st; }

  // re-root every tree on d_newroot[g] (0 keep, r > 0 subtree of node r, -1 clear)
  void compact(const int* d_newroot) {
    cudaStream_t s = stream();
    const long NN = (long)T.G * T.NC;
    mark_k<<<cdiv(NN, 256), 256, 0, s>>>(T, d_newroot, keep);
    if (T.NC <= 256) scan_k<128><<<T.G, 128, 0, s>>>(T, keep, newidx, newe0);
    else scan_k<1024><<<T.G, 1024, 0, s>>>(T, keep, newidx, newe0);
    scatter_k<<<cdiv(NN, 256), 256, 0, s>>>(T, alt, d_newroot, keep, newidx, newe0);
    const NodeBufs cur = get_bufs(T);
    set_bufs(T, alt);
    alt = cur;
  }

  // engine / tests: re-root (host array, same convention); cleared trees get a fresh, evaluated root
  void reroot(const std::vector<int>& h_newroot) {
    cudaStream_t s = stream();
    CK(cudaMemcpyAsync(newroot, h_newroot.data(), T.G * 4, cudaMemcpyHostToDevice, s));
    compact(newroot);
    std::vector<int> list;
    for (int g = 0; g < T.G; g++)
      if (h_newroot[g] < 0) list.push_back(g);
    if (list.empty()) return;
    const int n = (int)list.size();
    CK(cudaMemcpyAsync(rinit_list, list.data(), n * 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(rinit_count, &n, 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemsetAsync(T.counters, 0, 16, s));
    root_init_list_k<<<cdiv(n, 64), 64, 0, s>>>(T, rinit_list, rinit_count, 0);
    CK(cudaStreamSynchronize(s));  // list / n are host locals
    evaluate(n);
  }

  // Self-play: one step of the asynchronous search (see advance_k). Returns the evaluations done;
  // moves played in the step are added to `moves`.
  int step(int random_plies, uint64_t move_seed, Sample* staging, const FinishedGames& fin) {
    cudaStream_t s = stream();
    CK(cudaMemsetAsync(T.counters, 0, 16, s));
    CK(cudaMemsetAsync(rinit_count, 0, 4, s));
    advance_k<<<cdiv((long)T.G * 32, 256), 256, 0, s>>>(T, C, random_plies, move_seed, staging, newroot, rinit_list,
                                                        rinit_count, fin, stats);
    compact(newroot);
    root_init_list_k<<<cdiv(T.G, 128), 128, 0, s>>>(T, rinit_list, rinit_count, 1);
    last_seed = mix64_host(seed++);
    select_k<<<cdiv((long)T.P * 32, 256), 256, 0, s>>>(T, C, last_seed);
    dedup_k<<<T.G, (C.N + 31) / 32 * 32, C.N * sizeof(long long), s>>>(T, C);
    expand_k<<<cdiv((long)T.P * 32, 256), 256, 0, s>>>(T);
    CK(cudaMemcpyAsync(h_counters, T.counters, 16, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    const int n = h_counters[1];
    moves += h_counters[3];
    evaluate(n);
    if (h_counters[0] > 0) {  // zero when every tree waits (first step)
      backup_k<<<cdiv((long)h_counters[0] * 32, 256), 256, 0, s>>>(T, C);
      finalize_k<<<cdiv((long)T.P * MAXD, 256), 256, 0, s>>>(T);
    }
    return n;
  }

  // full search (C.M iterations) for all G trees
  void run() {
    begin();
    for (int it = 0; it < C.M; it++) iterate();
    CK(cudaGetLastError());
  }

  static uint64_t mix64_host(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  }
};

// ------------------------------------------------------------------ cohort pipeline (engine)
// Continuous batching for one tree (G = 1). Cohorts of Cc particles, at most K in flight: cohort j
// is selected only after cohort j-K has been backed up, so selection sees statistics at most K-1
// cohorts stale; a leaf expanded by a cohort whose evaluation is still in flight is "pending"
// (M = 0) and later particles stop at it (backed up like duplicates of that leaf). New leaves of
// all cohorts go into one evaluation queue (ring); a forward of exactly Bq leaves runs on one of E
// evaluation streams as soon as that many are queued, overlapping the tree work; when a cohort is
// due for backup and some of its leaves are still queued, they are flushed in a smaller forward.
// Priors and backups are applied in a fixed order on the tree stream, and every decision depends
// only on leaf counts, so the search is reproducible (up to the float summation order of the
// backups' atomics, as in the synchronous search). K = 1 is the paper's synchronous PMCTS.
struct Pipeline {
  Search* S = nullptr;
  int Cc = 0, K = 0, Bq = 0, E = 0, R = 0, Q = 0;
  Config Cv;
  int* counters = nullptr;               // [K * 4]
  unsigned long long* qtail = nullptr;   // device queue tail (total leaves queued)
  unsigned long long* h_tail = nullptr;  // pinned [K]: queue tail after each cohort's expansion
  std::vector<cudaEvent_t> cnt_ev;       // [K] recorded after each cohort's expansion
  int L = 1;                             // the host learns a cohort's leaf count L steps later
  std::vector<std::vector<cudaGraphExec_t>> fgraph;  // [stream][B / 32 - 1]: encode + forward
  int* ev_tree = nullptr;                // queue ring [Q]
  int* ev_node = nullptr;
  ObsC* ev_obs = nullptr;
  uint64_t* ev_key = nullptr;
  std::vector<cudaStream_t> est;
  std::vector<model::Work> ework;
  std::vector<ObsC*> estage;             // a forward's queue range, contiguous
  std::vector<float*> opol, owdl;        // output ring [R]
  std::vector<cudaEvent_t> odone, owrit; // per output slot: forward done / priors written
  struct Fwd { long a; int n, slot; };
  std::deque<Fwd> fwds;                  // launched forwards not completely written back yet
  long written = 0;                      // queue index up to which priors are written
  std::vector<long> cend;                // per cohort slot: queue end of its leaves
  std::vector<char> inflight;
  long seq = 0, launched = 0, known = 0, nfwd = 0, learned = 0;
  cudaEvent_t last_cnt{};                // event of the latest learned cohort (its leaves exist)
  long sims = 0;                         // particles selected
  unsigned long long* h_trav = nullptr;  // pinned [K]: T.trav after each cohort's selection
  unsigned long long trav_known = 0;     // T.trav as of the latest learned cohort (if T.trav is set)

  // cohorts of cc particles, k in flight, forwards of bq leaves on e streams. The Search must have
  // been initialised with G = 1 and C.N >= cc * k (particle arrays).
  void init(Search& s, int cc, int k, int bq, int e) {
    S = &s;
    Cc = cc; K = k; Bq = std::max(32, (bq + 31) / 32 * 32); E = e;
    if (S->T.G != 1 || S->C.N < Cc * K) { fprintf(stderr, "Pipeline: bad Search shape\n"); exit(1); }
    Cv = S->C;
    Cv.N = Cc;
    Q = 1;
    while (Q < 2 * (K * Cc + Bq) + 64) Q <<= 1;
    R = (K * Cc + Bq - 1) / Bq + 3;
    counters = dalloc<int>(4 * K);
    qtail = dalloc<unsigned long long>(1);
    CK(cudaMemset(qtail, 0, 8));
    CK(cudaMallocHost(&h_tail, 8 * K));
    CK(cudaMallocHost(&h_trav, 8 * K));
    L = K > 1 ? 1 : 0;
    cnt_ev.resize(K);
    for (auto& ev : cnt_ev) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    ev_tree = dalloc<int>(Q); ev_node = dalloc<int>(Q); ev_key = dalloc<uint64_t>(Q);
    ev_obs = dalloc<ObsC>(Q);
    CK(cudaMemset(ev_obs, 0, sizeof(ObsC) * Q));
    est.resize(E); ework.resize(E); estage.resize(E);
    for (int i = 0; i < E; i++) {
      if (!S->fake) {
        CK(cudaStreamCreateWithFlags(&est[i], cudaStreamNonBlocking));
        ework[i].carve(dalloc<char>(model::Work::bytes(Bq, false)), Bq, false);
      }
      estage[i] = dalloc<ObsC>(Bq);
      CK(cudaMemset(estage[i], 0, sizeof(ObsC) * Bq));
    }
    opol.resize(R); owdl.resize(R); odone.resize(R); owrit.resize(R);
    for (int i = 0; i < R; i++) {
      if (!S->fake) { opol[i] = dalloc<float>((size_t)Bq * model::NA); owdl[i] = dalloc<float>((size_t)Bq * 3); }
      CK(cudaEventCreateWithFlags(&odone[i], cudaEventDisableTiming));
      CK(cudaEventCreateWithFlags(&owrit[i], cudaEventDisableTiming));
      CK(cudaEventRecord(owrit[i], S->stream()));
    }
    cend.assign(K, 0);
    inflight.assign(K, 0);
  }

  Trees view(int k) const {
    Trees v = S->T;
    v.P = Cc;
    const long po = (long)k * Cc;
    v.pnode = S->T.pnode + po * MAXD; v.pedge = S->T.pedge + po * MAXD; v.pratio = S->T.pratio + po * MAXD;
    v.plen = S->T.plen + po; v.pkind = S->T.pkind + po; v.ppi = S->T.ppi + po;
    v.uq_part = S->T.uq_part + po; v.uq_count = S->T.uq_count + po; v.uq_node = S->T.uq_node + po;
    v.touch_list = S->T.touch_list + po * (MAXD + 1);
    v.counters = counters + 4 * k;
    v.ev_tree = ev_tree; v.ev_node = ev_node; v.ev_obs = ev_obs; v.ev_key = ev_key;
    v.qtail = qtail;
    v.qcap = Q;
    return v;
  }

  void launch_fwd(long a, int n) {
    const int slot = (int)(nfwd % R), e = (int)(nfwd % E);
    for (const Fwd& f : fwds)
      if (f.slot == slot) { fprintf(stderr, "Pipeline: output ring overrun\n"); exit(1); }
    if (!S->fake) {
      cudaStream_t es = est[e];
      CK(cudaStreamWaitEvent(es, last_cnt));       // leaves produced
      CK(cudaStreamWaitEvent(es, owrit[slot]));    // output slot free
      const int a0 = (int)(a & (Q - 1)), n1 = std::min(n, Q - a0);
      CK(cudaMemcpyAsync(estage[e], ev_obs + a0, sizeof(ObsC) * n1, cudaMemcpyDeviceToDevice, es));
      if (n1 < n) CK(cudaMemcpyAsync(estage[e] + n1, ev_obs, sizeof(ObsC) * (n - n1), cudaMemcpyDeviceToDevice, es));
      const int B = std::min(Bq, (n + 31) / 32 * 32);  // rows past n: stale, ignored
      if (!fgraph.empty()) {
        CK(cudaGraphLaunch(fgraph[e][B / 32 - 1], es));
      } else {
        model::encode_obs_k<<<B, 256, 0, es>>>(estage[e], B, ework[e].obs);
        model::forward_infer(*S->net, ework[e], B, es);
      }
      CK(cudaMemcpyAsync(opol[slot], ework[e].pol, sizeof(float) * n * model::NA, cudaMemcpyDeviceToDevice, es));
      CK(cudaMemcpyAsync(owdl[slot], ework[e].wdl, sizeof(float) * n * 3, cudaMemcpyDeviceToDevice, es));
      CK(cudaEventRecord(odone[slot], es));
    }
    fwds.push_back({a, n, slot});
    launched = a + n;
    nfwd++;
  }

  // apply evaluations up to queue index `upto` to the tree (tree stream), oldest forward first. A
  // cohort's leaves stop being pending exactly at its backup, whatever their order in the queue.
  void write_upto(long upto) {
    cudaStream_t ts = S->stream();
    while (written < upto && !fwds.empty()) {
      const Fwd f = fwds.front();
      const long lo = std::max(written, f.a), hi = std::min(upto, f.a + f.n);
      if (hi > lo) {
        Trees v = view(0);
        v.cache_stamp = ++S->T.cache_stamp;
        const int cnt = (int)(hi - lo), s0 = (int)(lo & (Q - 1)), r0 = (int)(lo - f.a);
        if (S->fake) {
          fake_priors_k<<<cdiv(cnt, 64), 64, 0, ts>>>(v, cnt, s0);
        } else {
          CK(cudaStreamWaitEvent(ts, odone[f.slot]));
          write_priors_k<<<cdiv(cnt * 32, 256), 256, 0, ts>>>(v, opol[f.slot] + (long)r0 * model::NA,
                                                             owdl[f.slot] + (long)r0 * 3, cnt, s0);
        }
        written = hi;
      }
      if (written >= f.a + f.n) {
        CK(cudaEventRecord(owrit[f.slot], ts));
        fwds.pop_front();
      } else {
        break;
      }
    }
  }

  // back up the cohort in slot k (all its leaves evaluated first)
  // the host learns cohort j's queue end (its expansion has completed); launches full forwards
  void learn(long j) {
    const int k = (int)(j % K);
    CK(cudaEventSynchronize(cnt_ev[k]));
    last_cnt = cnt_ev[k];
    known = (long)h_tail[k];
    if (S->T.trav) trav_known = h_trav[k];
    cend[k] = known;
    learned = j + 1;
    while (known - launched >= Bq) launch_fwd(launched, Bq);
  }

  void finish(int k) {
    while (launched < cend[k]) launch_fwd(launched, (int)std::min<long>(Bq, cend[k] - launched));
    write_upto(cend[k]);
    cudaStream_t ts = S->stream();
    const Trees v = view(k);
    backup_k<<<cdiv((long)Cc * 32, 256), 256, 0, ts>>>(v, Cv);
    finalize_k<<<cdiv((long)Cc * MAXD, 256), 256, 0, ts>>>(v);
    inflight[k] = 0;
  }

  // select (and expand) the next cohort; back up the one that has to make room first. Every
  // decision depends only on leaf counts learned at fixed points (cohort seq - L at step seq).
  void step() {
    const int k = (int)(seq % K);
    if (seq - L >= learned && seq - L >= 0) learn(seq - L);
    if (inflight[k]) {
      while (learned <= seq - K) learn(learned);
      finish(k);
    }
    cudaStream_t ts = S->stream();
    const Trees v = view(k);
    CK(cudaMemsetAsync(v.counters, 0, 16, ts));
    S->last_seed = Search::mix64_host(S->seed++);
    select_k<<<cdiv((long)Cc * 32, 256), 256, 0, ts>>>(v, Cv, S->last_seed);
    dedup_k<<<1, (Cc + 31) / 32 * 32, Cc * sizeof(long long), ts>>>(v, Cv);
    expand_k<<<cdiv((long)Cc * 32, 256), 256, 0, ts>>>(v);
    CK(cudaMemcpyAsync(h_tail + k, qtail, 8, cudaMemcpyDeviceToHost, ts));
    if (S->T.trav) CK(cudaMemcpyAsync(h_trav + k, S->T.trav, 8, cudaMemcpyDeviceToHost, ts));
    CK(cudaEventRecord(cnt_ev[k], ts));
    inflight[k] = 1;
    seq++;
    sims += Cc;
    if (L == 0) learn(seq - 1);
  }

  // first-use costs outside the clock: GEMM autotuning of every forward size, per-stream workspaces
  // then every (stream, size) forward is captured as a CUDA graph: one launch per forward
  void warmup() {
    if (S->fake) return;
    for (int B = 32; B <= Bq; B += 32) model::forward_infer(*S->net, ework[0], B, est[0]);
    for (int i = 0; i < E; i++) model::forward_infer(*S->net, ework[i], Bq, est[i]);
    CK(cudaDeviceSynchronize());
    fgraph.assign(E, std::vector<cudaGraphExec_t>(Bq / 32));
    for (int i = 0; i < E; i++)
      for (int B = 32; B <= Bq; B += 32) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(est[i], cudaStreamCaptureModeThreadLocal));
        model::encode_obs_k<<<B, 256, 0, est[i]>>>(estage[i], B, ework[i].obs);
        model::forward_infer(*S->net, ework[i], B, est[i]);
        CK(cudaStreamEndCapture(est[i], &g));
        CK(cudaGraphInstantiate(&fgraph[i][B / 32 - 1], g, 0));
        CK(cudaGraphDestroy(g));
      }
  }

  // back up everything in flight (before reading the root, moving or re-rooting)
  void drain() {
    while (learned < seq) learn(learned);
    for (int i = 0; i < K; i++) {
      const int k = (int)((seq + i) % K);
      if (inflight[k]) finish(k);
    }
    write_upto(launched);
  }
  long evals() const { return known; }
};

}  // namespace pmcts
