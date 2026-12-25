// Checks the GPU PMCTS against an independent CPU implementation of Algorithm 2 written straight
// from the paper's equations (full particle weights, explicit per-node normalisation over unique
// leaves, double precision). Both use the same random numbers and a deterministic stand-in
// evaluator, so the trees must agree node by node (same nodes, same v and M, same pi_search).
#include <array>
#include <cmath>
#include <algorithm>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "pmcts.cuh"

using namespace chess;
using namespace pmcts;

struct RNode {
  Pos pos;
  int parent = -1, depth = 0, action = -1;
  bool term = false;
  double reward = 0, v = 0, M = 1, vraw = 0;
  int npass = 0;
  std::vector<int16_t> acts;
  std::vector<double> logp;
  std::vector<int> child;
};

struct RTree {
  std::vector<RNode> nodes;
  const GameHist* game;
  Config C;

  int reps(int node, uint64_t h) const {
    int c = 0;
    for (int x = node;; x = nodes[x].parent) {
      c += nodes[x].pos.hash == h;
      if (x == 0) break;
    }
    for (int t = game->hist_start; t < game->cur.step; t++) c += game->hashes[t] == h;
    return c;
  }
  void evaluate(int x) {
    RNode& n = nodes[x];
    bool mate = false;
    n.term = x != 0 && is_terminal(n.pos, reps(x, n.pos.hash) - 1, &mate);
    n.reward = mate ? 1.0 : 0.0;
    n.M = 1;
    if (n.term) { n.v = n.vraw = 0; return; }
    int16_t mv[MAX_MOVES];
    const int k = legal_moves(n.pos, mv);
    n.acts.assign(mv, mv + k);
    n.child.assign(k, -1);
    double mx = -1e300;
    for (int i = 0; i < k; i++) mx = std::max(mx, (double)fake_logit(n.pos.hash, mv[i]));
    double s = 0;
    for (int i = 0; i < k; i++) s += std::exp((double)fake_logit(n.pos.hash, mv[i]) - mx);
    n.logp.resize(k);
    for (int i = 0; i < k; i++) n.logp[i] = (double)fake_logit(n.pos.hash, mv[i]) - mx - std::log(s);
    n.v = n.vraw = fake_value(n.pos.hash);
  }
  std::vector<double> logits(int x) const {
    const RNode& n = nodes[x];
    const int k = (int)n.acts.size();
    std::vector<double> q(k, 0.0), Mc(k, 0.0);
    double sumM = 0, maxM = 0, wq = 0, sp = 0;
    for (int i = 0; i < k; i++) {
      if (n.child[i] < 0) continue;
      const RNode& c = nodes[n.child[i]];
      Mc[i] = c.M;
      q[i] = c.reward - c.v;
      sumM += c.M;
      maxM = std::max(maxM, c.M);
      if (c.M > 0) { wq += std::exp(n.logp[i]) * q[i]; sp += std::exp(n.logp[i]); }
    }
    const double vmix = (n.vraw + (sp > 0 ? sumM * wq / sp : 0)) / (sumM + 1);
    double qmin = 1e300, qmax = -1e300;
    for (int i = 0; i < k; i++) {
      if (!(Mc[i] > 0)) q[i] = vmix;
      qmin = std::min(qmin, q[i]);
      qmax = std::max(qmax, q[i]);
    }
    const double beta = (C.c_visit + maxM) * C.c_scale;
    std::vector<double> l(k);
    for (int i = 0; i < k; i++) l[i] = n.logp[i] + beta * (q[i] - qmin) / std::max(qmax - qmin, 1e-8);
    return l;
  }
  static double lse(const std::vector<double>& l, double scale = 1.0) {
    double mx = -1e300, s = 0;
    for (double x : l) mx = std::max(mx, x * scale);
    for (double x : l) s += std::exp(x * scale - mx);
    return mx + std::log(s);
  }

  struct Part {
    std::vector<int> nodes, edges;
    double w_prefix = 1;  // product of pi/pihat over all steps but the last new-edge step
    double pihat_last = 0;
    int kind = 2;         // 0 new edge, 1 terminal node
    double w = 0;         // final particle weight
  };

  void iteration(int g, uint64_t seed) {
    std::vector<Part> parts(C.N);
    for (int n = 0; n < C.N; n++) {
      Part& P = parts[n];
      const int pidx = g * C.N + n;
      int x = 0, d = 0;
      while (true) {
        nodes[x].npass++;
        if (nodes[x].term) { P.kind = 1; P.nodes.push_back(x); break; }
        const auto l = logits(x);
        const double L1 = lse(l), L2 = lse(l, 1.0 / C.eta);
        int be = -1;
        double best = -1e300;
        for (int e = 0; e < (int)l.size(); e++) {
          const float u = uniform01(select_key(seed, pidx, d, e));
          const double z = l[e] / C.eta - std::log(-std::log((double)u));
          if (z > best) { best = z; be = e; }
        }
        const double logpi = l[be] - L1, logpihat = l[be] / C.eta - L2;
        P.nodes.push_back(x);
        P.edges.push_back(be);
        d++;
        if (nodes[x].child[be] < 0) { P.kind = 0; P.pihat_last = std::exp(logpihat); break; }
        P.w_prefix *= std::exp(logpi - logpihat);
        x = nodes[x].child[be];
      }
    }
    // expansion of the unique new edges
    for (auto& P : parts) {
      if (P.kind != 0) continue;
      const int x = P.nodes.back(), e = P.edges.back();
      if (nodes[x].child[e] >= 0) continue;
      RNode c;
      c.pos = nodes[x].pos;
      play(c.pos, nodes[x].acts[e]);
      c.parent = x;
      c.depth = nodes[x].depth + 1;
      c.action = nodes[x].acts[e];
      for (auto& Q : parts) c.npass += Q.kind == 0 && Q.nodes.back() == x && Q.edges.back() == e;
      nodes.push_back(c);
      const int id = (int)nodes.size() - 1;
      nodes[x].child[e] = id;
      evaluate(id);
    }
    // weights: last factor pi_{i+1}(a_T) / pihat_i(a_T) on the expanded tree; terminal arrivals as is
    for (auto& P : parts) {
      if (P.kind == 0) {
        const auto l = logits(P.nodes.back());
        P.w = P.w_prefix * std::exp(l[P.edges.back()] - lse(l)) / P.pihat_last;
      } else {
        P.w = P.w_prefix;
      }
    }
    // unique leaves with merged weights
    std::map<std::pair<int, int>, std::pair<double, int>> uniq;
    for (int n = 0; n < C.N; n++) {
      const Part& P = parts[n];
      const auto key = P.kind == 0 ? std::make_pair(P.nodes.back(), P.edges.back()) : std::make_pair(P.nodes.back(), -1);
      auto it = uniq.find(key);
      if (it == uniq.end()) uniq[key] = {P.w, n};
      else it->second.first += P.w;
    }
    // per node over unique leaves through it: normalised weights, nu, ESS
    std::map<int, std::array<double, 3>> acc;
    for (auto& kv : uniq) {
      const Part& P = parts[kv.second.second];
      const double w = kv.second.first;
      double nu;
      int t = (int)P.nodes.size() - 1;
      if (P.kind == 0) {
        const RNode& c = nodes[nodes[P.nodes.back()].child[P.edges.back()]];
        nu = c.reward - c.v;
      } else {
        nu = 0.0;  // the terminal node itself
      }
      for (; t >= 0; t--) {
        const int x = P.nodes[t];
        auto& a = acc[x];
        a[0] += w; a[1] += w * nu; a[2] += w * w;
        nu = nodes[x].reward - nu;
      }
    }
    for (auto& kv : acc) {
      const auto& a = kv.second;
      RNode& n = nodes[kv.first];
      const double nu = a[1] / a[0], ess = a[0] * a[0] / a[2];
      n.v += (nu - n.v) * ess / (n.M + ess);
      n.M += ess;
    }
  }
};

// subtree of node c becomes the tree (creation order kept)
static void reroot(RTree& R, int c) {
  std::vector<int> map(R.nodes.size(), -1);
  std::vector<RNode> out;
  for (size_t x = 0; x < R.nodes.size(); x++) {
    bool in = (int)x == c || (R.nodes[x].parent >= 0 && map[R.nodes[x].parent] >= 0);
    if (!in) continue;
    map[x] = (int)out.size();
    out.push_back(R.nodes[x]);
  }
  for (auto& n : out) {
    n.parent = n.parent >= 0 && map[n.parent] >= 0 ? map[n.parent] : -1;
    n.depth -= R.nodes[c].depth;
    for (auto& ch : n.child) ch = ch >= 0 ? map[ch] : -1;
  }
  out[0].action = -1;
  R.nodes = out;
}

static std::string path_of(const std::vector<int>& parent, const std::vector<int>& action, int x) {
  std::string s;
  while (x > 0) { s = std::to_string(action[x]) + "," + s; x = parent[x]; }
  return s;
}

// brute-force repetition counts (full walk to the root + whole game history) vs history_counts
__global__ void check_history_k(Trees T, int* bad, int* checked, int* deep) {
  const int g = blockIdx.y, node = blockIdx.x * blockDim.x + threadIdx.x;
  if (node >= T.nnodes[g]) return;
  const long nb = (long)g * T.NC;
  uint64_t hs[8];
  int cnt[8];
  history_counts(T, g, node, hs, cnt);
  const GameHist& gh = T.games[g];
  const int dnode = T.depth[nb + node];
  // reference hashes of the 8 newest positions
  uint64_t rh[8];
  int x = node;
  for (int i = 0; i < 8; i++) {
    if (i <= dnode) { rh[i] = T.pos[nb + x].hash; if (x != 0) x = T.parent[nb + x]; }
    else { const int ply = gh.cur.step - (i - dnode); rh[i] = ply < gh.hist_start ? 0 : gh.hashes[ply]; }
  }
  int nb_bad = 0;
  for (int i = 0; i < 8; i++) {
    if (rh[i] != hs[i]) { nb_bad++; continue; }
    if (!rh[i]) continue;
    int c = 0;
    for (int y = node;; y = T.parent[nb + y]) { c += T.pos[nb + y].hash == rh[i]; if (y == 0) break; }
    for (int t = gh.hist_start; t < gh.cur.step; t++) c += gh.hashes[t] == rh[i];
    nb_bad += c != cnt[i];
  }
  atomicAdd(checked, 1);
  if (nb_bad) atomicAdd(bad, 1);
  if (dnode >= 8) atomicAdd(deep, 1);
}

// the observations and cache keys that expand_k queued vs the serial node_obs / obs_key
__global__ void check_obs_k(Trees T, int* bad, int* checked, int* reps) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= T.counters[1]) return;
  ObsC o;
  node_obs(T, T.ev_tree[slot], T.ev_node[slot], o);
  const uint8_t *a = (const uint8_t*)&o, *b = (const uint8_t*)&T.ev_obs[slot];
  bool same = T.ev_key[slot] == obs_key(o);
  for (int i = 0; i < (int)sizeof(ObsC); i++) same &= a[i] == b[i];
  atomicAdd(checked, 1);
  if (!same) atomicAdd(bad, 1);
  if (o.rep1) atomicAdd(reps, 1);
}

int main() {
  setenv("CUDA_MODULE_LOADING", "EAGER", 0);  // no kernel loading while Flow's workers are resident
  // positions: start, random openings, a mate-in-1 for the side to move, a few random middlegames
  const int G = 16;  // trees 12..15 repeat the games of trees 0, 2, 6, 7 (NN-cache hits)
  std::vector<GameHist> games(G);
  std::mt19937_64 rng(5);
  for (int g = 0; g < G; g++) {
    game_init(games[g]);
    if (g >= 12) {
      const int src[4] = {0, 2, 6, 7};
      games[g] = games[src[g - 12]];
      continue;
    }
    int plies = g == 0 ? 0 : g < 6 ? (int)(rng() % 12) : 20 + (int)(rng() % 60);
    if (g == 1) {  // 1. f3 e5 2. g4 -> black mates with Qh4
      const char* mv[3] = {"f2f3", "e7e5", "g2g4"};
      for (auto m : mv) { float r; game_play(games[g], from_uci(games[g].cur, m), &r); }
      continue;
    }
    for (int i = 0; i < plies; i++) {
      int16_t mv[MAX_MOVES];
      const int n = legal_moves(games[g].cur, mv);
      float r;
      GameHist save = games[g];
      if (game_play(games[g], mv[rng() % n], &r)) { games[g] = save; break; }
    }
  }
  bool all_ok = true;
  for (int N : {1, 4, 16}) {
    Config C;
    C.N = N;
    C.M = 10;
    Search S;
    S.fake = true;
    const int NC = 1 + C.N * (2 * C.M + 1), EC = NC * 218;
    S.init(nullptr, G, C, NC, EC, 1234 + N, N == 1 ? 0 : N == 4 ? 3 : 5);
    S.enable_cache(14);
    std::vector<GameHist> gm = games;
    CK(cudaMemcpy(S.T.games, gm.data(), sizeof(GameHist) * G, cudaMemcpyHostToDevice));
    std::vector<RTree> R(G);
    for (int g = 0; g < G; g++) {
      R[g].game = &gm[g];
      R[g].C = C;
      RNode root;
      root.pos = gm[g].cur;
      R[g].nodes.push_back(root);
      R[g].evaluate(0);
    }
    auto iterate_both = [&](int iters) {
      for (int it = 0; it < iters; it++) {
        const uint64_t sd = Search::mix64_host(S.seed);
        S.iterate();
        for (int g = 0; g < G; g++) R[g].iteration(g, sd);
      }
      CK(cudaDeviceSynchronize());
    };
    // GPU tree dump + node-by-node comparison (matched by action path)
    std::vector<int> nnodes(G);
    std::vector<int> parent, edge0, echild, npass;
    std::vector<int16_t> nedge, eact;
    auto dump = [&]() {
      const long NN = (long)G * NC, NE = (long)G * EC;
      parent.resize(NN); edge0.resize(NN); echild.resize(NE); npass.resize(NN); nedge.resize(NN); eact.resize(NE);
      CK(cudaMemcpy(parent.data(), S.T.parent, NN * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(edge0.data(), S.T.edge0, NN * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(nedge.data(), S.T.nedge, NN * 2, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(eact.data(), S.T.eact, NE * 2, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(echild.data(), S.T.echild, NE * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(npass.data(), S.T.npass, NN * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(nnodes.data(), S.T.nnodes, G * 4, cudaMemcpyDeviceToHost));
    };
    auto compare = [&](const char* what) {
      dump();
      const long NN = (long)G * NC;
      std::vector<float> v(NN), Mm(NN);
      CK(cudaMemcpy(v.data(), S.T.v, NN * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(Mm.data(), S.T.Mm, NN * 4, cudaMemcpyDeviceToHost));
      double max_dv = 0, max_dm = 0;
      int node_mismatch = 0, pass_mismatch = 0, total = 0;
      for (int g = 0; g < G; g++) {
        const long nb = (long)g * NC, eb = (long)g * EC;
        std::vector<int> par(nnodes[g]), act(nnodes[g], -1);
        for (int x = 0; x < nnodes[g]; x++) {
          par[x] = parent[nb + x];
          for (int e = 0; e < nedge[nb + x]; e++) {
            const int c = echild[eb + edge0[nb + x] + e];
            if (c >= 0) act[c] = eact[eb + edge0[nb + x] + e];
          }
        }
        std::map<std::string, int> gpu;
        for (int x = 0; x < nnodes[g]; x++) gpu[path_of(par, act, x)] = x;
        const auto& RN = R[g].nodes;
        std::vector<int> rpar(RN.size()), ract(RN.size());
        for (size_t x = 0; x < RN.size(); x++) { rpar[x] = RN[x].parent; ract[x] = RN[x].action; }
        total += (int)RN.size();
        node_mismatch += std::abs((int)RN.size() - nnodes[g]);
        for (size_t x = 0; x < RN.size(); x++) {
          auto it = gpu.find(path_of(rpar, ract, (int)x));
          if (it == gpu.end()) { node_mismatch++; continue; }
          max_dv = std::max(max_dv, std::fabs(RN[x].v - v[nb + it->second]));
          max_dm = std::max(max_dm, std::fabs(RN[x].M - Mm[nb + it->second]) / RN[x].M);
          pass_mismatch += RN[x].npass != npass[nb + it->second];
        }
      }
      const bool ok = node_mismatch == 0 && pass_mismatch == 0 && max_dv < 2e-3 && max_dm < 2e-3;
      all_ok &= ok;
      printf("N=%2d %-28s %5d nodes, node mismatches %d, pass mismatches %d, max |dv| %.2e, max rel dM %.2e  %s\n", N,
             what, total, node_mismatch, pass_mismatch, max_dv, max_dm, ok ? "OK" : "MISMATCH");
    };
    S.begin();
    iterate_both(C.M);
    compare("fresh search, M=10:");
    if (N == 16) {  // mate in one: the root should rate Qh4# best
      const auto l = R[1].logits(0);
      int be = 0;
      for (int e = 1; e < (int)l.size(); e++)
        if (l[e] > l[be]) be = e;
      printf("  mate-in-1 test: best move %s (root v %.3f)\n", to_uci(gm[1].cur, R[1].nodes[0].acts[be]).c_str(),
             R[1].nodes[0].v);
    }
    // tree reuse: per tree keep (g % 4 == 2), clear after the move (g % 4 == 3, or if the chosen
    // child cannot be reused), else move to the most-visited child and keep its subtree
    std::vector<int> nr(G, 0);
    for (int g = 0; g < G; g++) {
      if (g % 4 == 2) continue;
      const RNode& root = R[g].nodes[0];
      int be = -1;
      for (int e = 0; e < (int)root.acts.size(); e++)
        if (root.child[e] >= 0 && (be < 0 || R[g].nodes[root.child[e]].M > R[g].nodes[root.child[be]].M)) be = e;
      if (be < 0) continue;
      const int a = root.acts[be], c = root.child[be];
      float r;
      if (game_play(gm[g], a, &r)) { game_init(gm[g]); }
      int gc = -1;
      const long nb = (long)g * NC, eb = (long)g * EC;
      for (int e = 0; e < nedge[nb]; e++)
        if (eact[eb + edge0[nb] + e] == a) gc = echild[eb + edge0[nb] + e];
      const bool reuse = g % 4 != 3 && !R[g].nodes[c].term && gm[g].cur.step > 0;
      if (reuse) {
        nr[g] = gc;
        reroot(R[g], c);
      } else {
        nr[g] = -1;
        R[g].nodes.clear();
        RNode rt;
        rt.pos = gm[g].cur;
        R[g].nodes.push_back(rt);
        R[g].evaluate(0);
      }
    }
    CK(cudaMemcpy(S.T.games, gm.data(), sizeof(GameHist) * G, cudaMemcpyHostToDevice));
    S.reroot(nr);
    CK(cudaDeviceSynchronize());
    compare("after re-rooting:");
    iterate_both(C.M);
    compare("re-rooted + M more:");
    printf("  NN-cache hits: %llu of %ld evaluations\n", S.cache_hits(), S.evals + (long)S.cache_hits());
    {
      int* dc = dalloc<int>(3);
      CK(cudaMemset(dc, 0, 12));
      check_history_k<<<dim3(cdiv(NC, 128), G), 128>>>(S.T, dc, dc + 1, dc + 2);
      int hc[3];
      CK(cudaMemcpy(hc, dc, 12, cudaMemcpyDeviceToHost));
      const bool ok = hc[0] == 0;
      all_ok &= ok;
      printf("  repetition counts vs full walk: %d nodes (%d deeper than 8), %d mismatches  %s\n", hc[1], hc[2], hc[0],
             ok ? "OK" : "MISMATCH");
    }
  }

  // ---- continuous batching (engine, one tree): sync mode must equal the CPU reference exactly;
  // otherwise the order of evaluations is free, and the finished tree must be consistent: every
  // particle accounted for at every node, no pending node or statistics left, finite values in [-1, 1]
  {
    struct Dump {
      int n;
      std::vector<float> v, M, S1;
      std::vector<int> npass, parent, touched;
      std::vector<int16_t> nedge;
      std::vector<uint8_t> term;
      std::vector<std::string> path;
    };
    auto dump1 = [](Search& S, int NC, int EC) {
      Dump d;
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(&d.n, S.T.nnodes, 4, cudaMemcpyDeviceToHost));
      d.v.resize(NC); d.M.resize(NC); d.npass.resize(NC);
      CK(cudaMemcpy(d.v.data(), S.T.v, NC * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(d.M.data(), S.T.Mm, NC * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(d.npass.data(), S.T.npass, NC * 4, cudaMemcpyDeviceToHost));
      std::vector<int> &parent = d.parent, edge0(NC), echild(EC);
      std::vector<int16_t> &nedge = d.nedge, eact(EC);
      parent.resize(NC); nedge.resize(NC); d.S1.resize(NC); d.touched.resize(NC); d.term.resize(NC);
      CK(cudaMemcpy(d.S1.data(), S.T.S1, NC * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(d.touched.data(), S.T.touched, NC * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(d.term.data(), S.T.term, NC, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(parent.data(), S.T.parent, NC * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(edge0.data(), S.T.edge0, NC * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(nedge.data(), S.T.nedge, NC * 2, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(eact.data(), S.T.eact, (size_t)EC * 2, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(echild.data(), S.T.echild, (size_t)EC * 4, cudaMemcpyDeviceToHost));
      std::vector<int> act(d.n, -1), par(d.n);
      for (int x = 0; x < d.n; x++) {
        par[x] = parent[x];
        for (int e = 0; e < nedge[x]; e++)
          if (echild[edge0[x] + e] >= 0) act[echild[edge0[x] + e]] = eact[edge0[x] + e];
      }
      for (int x = 0; x < d.n; x++) d.path.push_back(path_of(par, act, x));
      return d;
    };
    for (int gsel : {0, 1, 7, 9}) {
      for (int mode = 0; mode < 3; mode++) {  // sync; continuous; continuous with the NN cache
        const bool sync = mode == 0;
        const int F = sync ? 16 : 64, sims = sync ? 16 * 14 : 6000;
        RTree R;
        GameHist gm = games[gsel];
        Config C;
        C.N = F;
        Search S;
        S.fake = true;
        const int NC = 1 + sims + 2 * F, EC = NC * 218;
        S.init(nullptr, 1, C, NC, EC, 777 + gsel);
        if (mode == 2) S.enable_cache(12);  // small: entries are replaced while others read them
        CK(cudaMemcpy(S.T.games, &gm, sizeof(GameHist), cudaMemcpyHostToDevice));
        S.begin();
        Flow flow;
        flow.init(S, F, sync ? F : 8, sync);
        if (sync) {
          R.game = &gm;
          R.C = C;
          RNode root;
          root.pos = gm.cur;
          R.nodes.assign(1, root);
          R.evaluate(0);
          flow.run(sims);
          for (int it = 0; it < sims / F; it++) R.iteration(0, Search::mix64_host(S.seed + it));
        } else {
          for (int rep = 0; rep < (mode == 2 ? 2 : 1); rep++) {  // cache: the same search again
            if (rep) S.begin();
            flow.run(sims);
          }
        }
        const Dump d = dump1(S, NC, EC);
        if (sync) {  // match nodes by action path
          std::map<std::string, int> gpu;
          for (int x = 0; x < d.n; x++) gpu[d.path[x]] = x;
          std::vector<int> rpar(R.nodes.size()), ract(R.nodes.size());
          for (size_t x = 0; x < R.nodes.size(); x++) { rpar[x] = R.nodes[x].parent; ract[x] = R.nodes[x].action; }
          int mism = std::abs((int)R.nodes.size() - d.n), pm = 0;
          double dv = 0, dm = 0;
          for (size_t x = 0; x < R.nodes.size(); x++) {
            auto itn = gpu.find(path_of(rpar, ract, (int)x));
            if (itn == gpu.end()) { mism++; continue; }
            dv = std::max(dv, (double)std::fabs(R.nodes[x].v - d.v[itn->second]));
            dm = std::max(dm, (double)std::fabs(R.nodes[x].M - d.M[itn->second]) / R.nodes[x].M);
            pm += R.nodes[x].npass != d.npass[itn->second];
          }
          const bool ok = mism == 0 && pm == 0 && dv < 2e-3 && dm < 2e-3;
          all_ok &= ok;
          printf("flow sync tree %d vs reference: %4d nodes, node mismatches %d, pass mismatches %d, max |dv| %.2e  %s\n",
                 gsel, d.n, mism, pm, dv, ok ? "OK" : "MISMATCH");
        } else {
          // passes: a node's particles either stopped at it (its expansion batch, duplicates and
          // pending arrivals; terminal arrivals) or went on to a child
          std::vector<long> below(d.n, 0);
          for (int x = 1; x < d.n; x++) below[d.parent[x]] += d.npass[x];
          int bad_pass = 0, bad_node = 0;
          for (int x = 0; x < d.n; x++) {
            if (below[x] > d.npass[x] || (x == 0 && below[x] != sims)) bad_pass++;
            if (!std::isfinite(d.v[x]) || std::fabs(d.v[x]) > 1.f || d.M[x] < 1.f || d.S1[x] != 0.f || d.touched[x] ||
                (!d.term[x] && d.nedge[x] == 0) || (x > 0 && d.npass[x] < 1))
              bad_node++;
          }
          const bool ok = bad_pass == 0 && bad_node == 0 && d.npass[0] == sims && flow.ctl->inflight == 0 &&
                          (mode != 2 || S.cache_hits() > 100);
          all_ok &= ok;
          printf("flow%s tree %d: %5d nodes, root passes %d of %d, %llu rounds, %llu cache hits, bad passes %d, bad nodes %d  %s\n",
                 mode == 2 ? " + cache" : "", gsel, d.n, d.npass[0], sims, flow.rounds,
                 mode == 2 ? S.cache_hits() : 0ull, bad_pass, bad_node, ok ? "OK" : "FAIL");
        }
      }
    }
  }
  // deep trees (engine-like): the bounded repetition walk against the full walk
  for (int gsel : {0, 7, 9, 11}) {
    Config C;
    C.N = 2;
    Search S;
    S.fake = true;
    const int iters = 3000, NC = 1 + C.N * (iters + 2), EC = NC * 64;
    S.init(nullptr, 1, C, NC, EC, 99 + gsel);
    S.T.fake_sharp = 6.f;  // peaked priors: deep lines, as in engine trees
    GameHist gm = games[gsel];
    CK(cudaMemcpy(S.T.games, &gm, sizeof(GameHist), cudaMemcpyHostToDevice));
    S.begin();
    int* dc = dalloc<int>(6);
    CK(cudaMemset(dc, 0, 24));
    CK(cudaDeviceSynchronize());
    for (int it = 0; it < iters; it++) {
      S.iterate();
      CK(cudaDeviceSynchronize());
      check_obs_k<<<1, 32>>>(S.T, dc + 3, dc + 4, dc + 5);
      CK(cudaDeviceSynchronize());
    }
    check_history_k<<<dim3(cdiv(NC, 128), 1), 128>>>(S.T, dc, dc + 1, dc + 2);
    int hc[6];
    CK(cudaMemcpy(hc, dc, 24, cudaMemcpyDeviceToHost));
    std::vector<int16_t> depth(NC);
    CK(cudaMemcpy(depth.data(), S.T.depth, NC * 2, cudaMemcpyDeviceToHost));
    const int maxd = *std::max_element(depth.begin(), depth.begin() + hc[1]);
    const bool ok = hc[0] == 0 && hc[3] == 0 && hc[4] > iters;
    all_ok &= ok;
    printf("deep tree %2d: repetition counts vs full walk: %d nodes (%d deeper than 8, max depth %d), %d mismatches; "
           "%d observations (%d with repetitions), %d mismatches  %s\n",
           gsel, hc[1], hc[2], maxd, hc[0], hc[4], hc[5], hc[3], ok ? "OK" : "MISMATCH");
  }
  printf(all_ok ? "PMCTS PARITY OK\n" : "PMCTS PARITY FAILED\n");
  return all_ok ? 0 : 1;
}
