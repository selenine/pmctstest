// UCI engine: the CUDA transformer + GPU PMCTS (pmcts.cuh), one game tree.
//
// Search: the cohort pipeline (pmcts::Pipeline): cohorts of Particles particles with Cohorts of
// them in flight, their new leaves evaluated in forwards of EvalBatch from a shared queue on
// EvalStreams streams (Cohorts = 1: the paper's synchronous PMCTS), until the time or node budget
// is used. The move is the argmax of the improved policy over visited root moves.
//
// Options: Weights (checkpoint path), Particles (cohort size), Cohorts (in flight), EvalBatch,
// EvalStreams, MaxNodes (tree capacity), MoveOverhead (ms), NNCache (log2 entries).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "pmcts.cuh"

using namespace chess;
using Clock = std::chrono::steady_clock;

struct Engine {
  std::string weights = "weights.bin";
  int particles = 64;   // cohort size      (5090, 1.17M net: ~500K evals/s, ~15K cohorts/s)
  int cohorts = 8;      // cohorts in flight
  int eval_batch = 128; // leaves per forward
  int eval_streams = 4;
  long max_nodes = 0;   // tree capacity; 0: fill ~90% of the free VRAM
  int overhead_ms = 50;
  int nncache = 20;  // log2 entries
  bool ready = false;
  cudaStream_t st{};
  model::Model net;
  pmcts::Search search;
  pmcts::Pipeline pipe;
  char* arena = nullptr;
  GameHist game;
  // tree reuse between moves: the position the current tree was searched from
  std::string start_key, tree_start;
  std::vector<int> moves, tree_moves;
  bool have_tree = false;
  int* d_labels = nullptr;
  int* d_node = nullptr;
  int* d_action = nullptr;
  float* d_v = nullptr;
  std::atomic<bool> stop{false};

  void setup() {
    if (ready) return;
    CK(cudaStreamCreate(&st));
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 8192));
    net.init(st, false);
    if (!net.load(weights.c_str(), false)) {
      std::cout << "info string cannot load weights '" << weights << "', using random init" << std::endl;
      net.init_params(1);
    }
    pmcts::Config cfg;
    cfg.N = particles * cohorts;  // particle arrays for all cohorts in flight
    const int EC_PER = 64;  // average edges per node budget (legal moves average ~35)
    if (max_nodes <= 0) {   // nodes (double-buffered for re-rooting) + their edges
      size_t free_b, total_b;
      CK(cudaMemGetInfo(&free_b, &total_b));
      const double per_node = 2.0 * (sizeof(Pos) + 33) + 16 + EC_PER * 10.0 * 2;
      const double reserve = 4e9;  // workspaces, NN cache, pipeline buffers
      max_nodes = (long)std::max(1e6, std::min(30e6, (free_b - reserve) * 0.9 / per_node));
      std::cout << "info string tree capacity " << max_nodes << " nodes" << std::endl;
    }
    search.init(&net, 1, cfg, (int)max_nodes, (int)std::min<long>(max_nodes * EC_PER, 0x7fffffffL), 12345);
    search.enable_cache(nncache);
    search.T.trav = dalloc<unsigned long long>(1);  // nodes traversed, for the info lines
    CK(cudaMemset(search.T.trav, 0, 8));
    arena = dalloc<char>(search.work_bytes());
    search.set_arena(arena);
    d_action = dalloc<int>(1);
    d_v = dalloc<float>(1);
    d_labels = dalloc<int>(MAX_STEPS + 1);
    d_node = dalloc<int>(1);
    // warm-up: the first use of each batch shape autotunes its GEMMs; do it outside the clock
    game_init(game);
    CK(cudaMemcpy(search.T.games, &game, sizeof(GameHist), cudaMemcpyHostToDevice));
    search.begin();
    pipe.init(search, particles, cohorts, eval_batch, eval_streams);
    pipe.warmup();
    for (int i = 0; i < 4 * cohorts; i++) pipe.step();
    pipe.drain();
    std::vector<int> keep_all(1, 0);
    search.reroot(keep_all);  // also warms up the re-rooting kernels
    CK(cudaDeviceSynchronize());
    have_tree = false;
    ready = true;
  }

  void set_position(const std::vector<std::string>& tok) {
    size_t i = 1;
    Pos p;
    start_key = "startpos";
    if (i < tok.size() && tok[i] == "startpos") {
      init_pos(p);
      i++;
    } else if (i < tok.size() && tok[i] == "fen") {
      std::string fen;
      for (i++; i < tok.size() && tok[i] != "moves"; i++) fen += tok[i] + " ";
      if (!parse_fen(fen, p)) { std::cout << "info string bad fen" << std::endl; init_pos(p); }
      else start_key = fen;
    } else {
      init_pos(p);
    }
    game_reset(game, p);
    moves.clear();
    if (i < tok.size() && tok[i] == "moves")
      for (i++; i < tok.size(); i++) {
        const int a = from_uci(game.cur, tok[i]);
        if (a < 0) { std::cout << "info string illegal move " << tok[i] << std::endl; break; }
        float r;
        game_play(game, a, &r);
        moves.push_back(a);
      }
  }

  static int score_cp(float v) {
    v = std::max(-0.999f, std::min(0.999f, v));
    return (int)std::lround(111.714640912 * std::tan(1.5620688421 * v));
  }

  void go(const std::vector<std::string>& tok) {
    setup();
    long wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1, nodes = -1, movestogo = 0;
    bool infinite = false;
    for (size_t i = 1; i < tok.size(); i++) {
      auto num = [&]() { return i + 1 < tok.size() ? std::stol(tok[++i]) : 0L; };
      if (tok[i] == "wtime") wtime = num();
      else if (tok[i] == "btime") btime = num();
      else if (tok[i] == "winc") winc = num();
      else if (tok[i] == "binc") binc = num();
      else if (tok[i] == "movetime") movetime = num();
      else if (tok[i] == "nodes") nodes = num();
      else if (tok[i] == "movestogo") movestogo = num();
      else if (tok[i] == "infinite") infinite = true;
    }
    const bool white = game.cur.color == 0;
    const long left = white ? wtime : btime, inc = white ? winc : binc;
    double budget_ms = 1e18;
    if (movetime >= 0) budget_ms = std::max(1L, movetime - overhead_ms);
    else if (left >= 0) {
      const double mtg = movestogo > 0 ? movestogo : 25.0;
      budget_ms = left / mtg + 0.75 * inc - overhead_ms;
      budget_ms = std::max(5.0, std::min(budget_ms, left * 0.25 - overhead_ms));
    } else if (nodes < 0 && !infinite) {
      budget_ms = 1000;
    }
    stop = false;
    const auto t0 = Clock::now();
    CK(cudaMemcpy(search.T.games, &game, sizeof(GameHist), cudaMemcpyHostToDevice));
    // reuse the subtree of the current position if it was reached from the last searched root
    int reuse = -1;
    if (have_tree && start_key == tree_start && moves.size() >= tree_moves.size() &&
        std::equal(tree_moves.begin(), tree_moves.end(), moves.begin())) {
      const int k = (int)(moves.size() - tree_moves.size());
      if (k == 0) reuse = 0;
      else {
        CK(cudaMemcpy(d_labels, moves.data() + tree_moves.size(), k * 4, cudaMemcpyHostToDevice));
        pmcts::follow_k<<<1, 1>>>(search.T, d_labels, k, d_node);
        CK(cudaMemcpy(&reuse, d_node, 4, cudaMemcpyDeviceToHost));
      }
    }
    int reused_nodes = 0;
    if (reuse >= 0) {
      search.reroot(std::vector<int>(1, reuse));
      CK(cudaMemcpy(&reused_nodes, search.T.nnodes, 4, cudaMemcpyDeviceToHost));
    } else {
      search.begin();
    }
    tree_start = start_key;
    tree_moves = moves;
    have_tree = true;
    if (reused_nodes > 1) std::cout << "info string reused " << reused_nodes << " nodes" << std::endl;
    const long evals0 = pipe.evals(), sims0 = pipe.sims;
    trav0 = traversed();
    int iters = 0;
    int nlegal = 0;
    {
      int16_t mv[MAX_MOVES];
      nlegal = legal_moves(game.cur, mv);
    }
    auto elapsed_ms = [&]() { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
    double last_info = 0;
    while (nlegal > 1 && !stop) {
      pipe.step();
      iters++;
      if (nodes > 0 && pipe.trav_known >= trav0 + (unsigned long long)nodes) break;  // nodes = traversed
      const double el = elapsed_ms();
      if (!infinite && el >= budget_ms) break;
      if (iters % 16 == 0) {
        int full = 0;
        CK(cudaMemcpyAsync(&full, search.T.full, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (full) break;
      }
      if (el - last_info > 1000) {
        report(pipe.evals() - evals0, pipe.sims - sims0, el);
        last_info = el;
      }
    }
    pipe.drain();
    while (infinite && !stop) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    pmcts::choose_k<<<1, 32, 0, st>>>(search.T, search.C, 0, 0, d_action, d_v, nullptr);
    int a;
    CK(cudaMemcpy(&a, d_action, 4, cudaMemcpyDeviceToHost));
    report(pipe.evals() - evals0, pipe.sims - sims0, elapsed_ms());
    std::cout << "bestmove " << to_uci(game.cur, a) << std::endl;
  }

  unsigned long long trav0 = 0;
  unsigned long long traversed() const {
    unsigned long long t;
    CK(cudaMemcpy(&t, search.T.trav, 8, cudaMemcpyDeviceToHost));
    return t;
  }

  // nodes / nps: tree nodes traversed by the particles during selection (root and stopping node
  // included). info string: sims (particles), evals (network evaluations), tree (nodes in the tree)
  void report(long evals, long sims, double ms) {
    const unsigned long long trav = traversed() - trav0;
    float v;
    CK(cudaMemcpy(&v, search.T.v, 4, cudaMemcpyDeviceToHost));
    int nn;
    CK(cudaMemcpy(&nn, search.T.nnodes, 4, cudaMemcpyDeviceToHost));
    std::cout << "info depth " << sims / particles << " nodes " << trav << " nps " << (long)(trav * 1000.0 / std::max(ms, 1.0))
              << " time " << (long)ms << " score cp " << score_cp(v) << " string sims " << sims << " evals " << evals
              << " tree " << nn << " cachehits " << search.cache_hits()
              << std::endl;
  }
};

int main() {
  std::ios::sync_with_stdio(false);
  Engine eng;
  if (const char* w = getenv("PMCTS_WEIGHTS")) eng.weights = w;
  std::string line;
  std::thread worker;
  auto join = [&]() {
    if (worker.joinable()) worker.join();
  };
  while (std::getline(std::cin, line)) {
    std::istringstream is(line);
    std::vector<std::string> tok;
    for (std::string t; is >> t;) tok.push_back(t);
    if (tok.empty()) continue;
    const std::string& c = tok[0];
    if (c == "uci") {
      std::cout << "id name PMCTS-CUDA\nid author pmctstest\n"
                << "option name Weights type string default " << eng.weights << "\n"
                << "option name Particles type spin default " << eng.particles << " min 1 max 1024\n"
                << "option name Cohorts type spin default " << eng.cohorts << " min 1 max 64\n"
                << "option name EvalBatch type spin default " << eng.eval_batch << " min 32 max 4096\n"
                << "option name EvalStreams type spin default " << eng.eval_streams << " min 1 max 8\n"
                << "option name MaxNodes type spin default " << eng.max_nodes << " min 0 max 50000000\n"
                << "option name MoveOverhead type spin default " << eng.overhead_ms << " min 0 max 5000\n"
                << "option name NNCache type spin default " << eng.nncache << " min 0 max 24\n"
                << "uciok" << std::endl;
    } else if (c == "setoption") {
      std::string name, value;
      size_t i = 1;
      if (i < tok.size() && tok[i] == "name") i++;
      for (; i < tok.size() && tok[i] != "value"; i++) name += (name.empty() ? "" : " ") + tok[i];
      for (i++; i < tok.size(); i++) value += (value.empty() ? "" : " ") + tok[i];
      if (eng.ready && (name == "Weights" || name == "Particles" || name == "MaxNodes" || name == "NNCache" ||
                        name == "Cohorts" || name == "EvalBatch" || name == "EvalStreams")) {
        std::cout << "info string option " << name << " must be set before the first search" << std::endl;
      } else if (name == "Weights") eng.weights = value;
      else if (name == "Particles") eng.particles = std::stoi(value);
      else if (name == "Cohorts") eng.cohorts = std::stoi(value);
      else if (name == "EvalBatch") eng.eval_batch = std::stoi(value);
      else if (name == "EvalStreams") eng.eval_streams = std::stoi(value);
      else if (name == "MaxNodes") eng.max_nodes = std::stol(value);
      else if (name == "MoveOverhead") eng.overhead_ms = std::stoi(value);
      else if (name == "NNCache") eng.nncache = std::stoi(value);
    } else if (c == "isready") {
      join();
      eng.setup();
      std::cout << "readyok" << std::endl;
    } else if (c == "ucinewgame") {
      join();
      eng.have_tree = false;
    } else if (c == "position") {
      join();
      eng.set_position(tok);
    } else if (c == "go") {
      join();
      worker = std::thread([&eng, tok]() { eng.go(tok); });
    } else if (c == "stop") {
      eng.stop = true;
      join();
    } else if (c == "quit") {
      eng.stop = true;
      join();
      break;
    } else if (c == "d") {
      std::cout << "fen-ish: step " << eng.game.cur.step << " color " << (int)eng.game.cur.color << std::endl;
    }
  }
  join();
  return 0;
}
