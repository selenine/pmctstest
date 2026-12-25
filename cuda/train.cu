// Self-play reinforcement learning, entirely on the GPU: PMCTS self-play (pmcts.cuh) with the
// CUDA transformer (model.cuh), a GPU-resident replay buffer and AdamW training.
//
// Loop: every segment, the asynchronous search (pmcts::Search::step, with tree reuse) runs until
// about `seg_len` moves per game have been played; finished games are labelled (W/D/L from the
// mover's side) and copied into the replay ring; then replay_ratio * new_samples / train_batch
// optimizer steps run. Policy target = pi_search (top 64). Budget per move: N*M particles through
// the root, counting those inherited from the previous move's tree.
// Playout-cap randomization (KataGo): a move is a full search with probability full_prob and only
// those moves become samples; the others get N*cheap_iters particles and are played unrecorded.
#include <sys/stat.h>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>
#include "pmcts.cuh"

using namespace chess;
using Clock = std::chrono::steady_clock;

struct Args {
  int games = 4096;          // concurrent self-play games
  int particles = 4;         // PMCTS N
  int iters = 150;           // PMCTS M (N * M = 600 playouts per full search, KataGo-like)
  float eta = 1.5f;
  int random_plies = 8;      // sample from pi_search for the first plies
  int seg_len = 32;
  long buffer_capacity = 3000000;
  long min_buffer = 200000;
  int train_batch = 2048;
  float replay_ratio = 4.f;
  float lr = 5e-4f;
  int warmup_steps = 2000;
  float weight_decay = 0.01f;
  float grad_clip = 1.f;
  long total_samples = 40000000;  // ~12.5 h at the default search budget on the 5090
  int ckpt_every_s = 1800;
  std::string out_dir = "runs/main";
  uint64_t seed = 0;
  std::string resume, init;
  int max_segments = 0;
  int nncache = 20;          // log2 NN-cache entries (~0.9 KB each); 0 = off
  float full_prob = 0.25f;   // playout-cap randomization; 1 = every move a full, recorded search
  int cheap_iters = 25;      // cheap search: N * cheap_iters = 100 playouts (KataGo 600 / 100)
};

static void usage() {
  fprintf(stderr,
          "pmcts_train [--games N] [--particles N] [--iters M] [--eta X] [--random_plies N] [--seg_len N]\n"
          "  [--buffer_capacity N] [--min_buffer N] [--train_batch N] [--replay_ratio X] [--lr X]\n"
          "  [--warmup_steps N] [--weight_decay X] [--grad_clip X] [--total_samples N] [--ckpt_every_s N]\n"
          "  [--out_dir DIR] [--seed N] [--resume CKPT] [--init WEIGHTS] [--max_segments N] [--nncache LOG2]\n"
          "  [--full_prob X] [--cheap_iters N]\n");
  exit(1);
}

static Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0 || i + 1 >= argc) usage();
    std::string v = argv[++i];
    k = k.substr(2);
    if (k == "games" || k == "selfplay_batch") a.games = std::stoi(v);
    else if (k == "particles") a.particles = std::stoi(v);
    else if (k == "iters" || k == "num_simulations") a.iters = std::stoi(v);
    else if (k == "eta") a.eta = std::stof(v);
    else if (k == "random_plies") a.random_plies = std::stoi(v);
    else if (k == "seg_len") a.seg_len = std::stoi(v);
    else if (k == "buffer_capacity") a.buffer_capacity = std::stol(v);
    else if (k == "min_buffer") a.min_buffer = std::stol(v);
    else if (k == "train_batch") a.train_batch = std::stoi(v);
    else if (k == "replay_ratio") a.replay_ratio = std::stof(v);
    else if (k == "lr") a.lr = std::stof(v);
    else if (k == "warmup_steps") a.warmup_steps = std::stoi(v);
    else if (k == "weight_decay") a.weight_decay = std::stof(v);
    else if (k == "grad_clip") a.grad_clip = std::stof(v);
    else if (k == "total_samples") a.total_samples = std::stol(v);
    else if (k == "full_prob") a.full_prob = std::stof(v);
    else if (k == "cheap_iters") a.cheap_iters = std::stoi(v);
    else if (k == "ckpt_every_s") a.ckpt_every_s = std::stoi(v);
    else if (k == "out_dir") a.out_dir = v;
    else if (k == "seed") a.seed = std::stoull(v);
    else if (k == "resume") a.resume = v;
    else if (k == "init") a.init = v;
    else if (k == "max_segments") a.max_segments = std::stoi(v);
    else if (k == "nncache") a.nncache = std::stoi(v);
    else { fprintf(stderr, "unknown flag --%s\n", k.c_str()); usage(); }
  }
  return a;
}

// ------------------------------------------------------------------ kernels

__global__ void games_init_k(GameHist* games, int G) {
  const int g = cuda::gpu_thread.rank_as<int>(cuda::grid);
  if (g < G) game_init(games[g]);
}

struct Stats {  // device-side counters
  unsigned long long replay_total;
  int nfin;
  int pad;
  unsigned long long games, plies_in_games, decisive;
};

// copy finished games from staging into the replay ring with W/D/L labels
__global__ void flush_k(const pmcts::Sample* staging, pmcts::Sample* replay, long cap, Stats* st,
                        const int* fin_game, const int* fin_len, const int* fin_plies, const float* fin_res) {
  const int i = cuda::block.rank_as<int>(cuda::grid);
  if (i >= st->nfin) return;
  const int g = fin_game[i], n = fin_len[i], plies = fin_plies[i];
  const float r = fin_res[i];
  __shared__ unsigned long long base;
  if (block_thread() == 0) {
    base = fetch_add(st->replay_total, n);
    fetch_add(st->games, 1);
    fetch_add(st->plies_in_games, plies);
    if (r != 0.f) fetch_add(st->decisive, 1);
  }
  __syncthreads();
  constexpr int W = sizeof(pmcts::Sample) / 4;
  const uint32_t* src = (const uint32_t*)(staging + (long)g * (MAX_STEPS + 1));
  for (long w = block_thread(); w < (long)n * W; w += cuda::gpu_thread.count_as<int>(cuda::block)) {
    const long j = w / W;
    uint32_t* dst = (uint32_t*)(replay + (long)((base + j) % cap));
    dst[w % W] = src[w];
  }
  __syncthreads();
  for (int j = block_thread(); j < n; j += cuda::gpu_thread.count_as<int>(cuda::block)) {
    pmcts::Sample& smp = replay[(long)((base + j) % cap)];
    // the sample's side to move made the last move iff (plies - 1 - ply) is even
    const float z = ((plies - 1 - smp.obs.step) % 2 == 0) ? r : -r;
    smp.wdl = (int8_t)(z > 0.f ? 0 : z < 0.f ? 2 : 1);
  }
}

// training batch: random replay samples -> compact obs, legal masks, targets
__global__ void gather_k(const pmcts::Sample* replay, long size, uint64_t seed, ObsC* obs, uint32_t* legal,
                         int16_t* pidx, __half* pval, int8_t* z) {
  const int b = cuda::block.rank_as<int>(cuda::grid);
  __shared__ long idx;
  if (block_thread() == 0) idx = (long)(pmcts::mix64(seed ^ ((uint64_t)b * 0x9e3779b97f4a7c15ull)) % (unsigned long long)size);
  __syncthreads();
  const pmcts::Sample& s = replay[idx];
  for (int i = block_thread(); i < (int)sizeof(ObsC) / 4; i += cuda::gpu_thread.count_as<int>(cuda::block))
    ((uint32_t*)(obs + b))[i] = ((const uint32_t*)&s.obs)[i];
  for (int i = block_thread(); i < pmcts::POL_K; i += cuda::gpu_thread.count_as<int>(cuda::block)) {
    pidx[(long)b * pmcts::POL_K + i] = s.pidx[i];
    pval[(long)b * pmcts::POL_K + i] = s.pval[i];
  }
  constexpr int LW = model::NA / 32 + 1;
  for (int i = block_thread(); i < LW; i += cuda::gpu_thread.count_as<int>(cuda::block)) legal[(long)b * LW + i] = 0u;
  __syncthreads();
  if (block_thread() == 0) {
    z[b] = s.wdl;
    Pos p;
    obs_to_pos(s.obs, p);
    int16_t mv[MAX_MOVES];
    const int n = legal_moves(p, mv);
    for (int i = 0; i < n; i++)
      device_atomic(legal[(long)b * LW + (mv[i] >> 5)]).fetch_or(1u << (mv[i] & 31), cuda::memory_order_relaxed);
  }
}

// ------------------------------------------------------------------ main

int main(int argc, char** argv) {
  Args a = parse(argc, argv);
  mkdir(a.out_dir.c_str(), 0755);
  FILE* logf = fopen((a.out_dir + "/log.jsonl").c_str(), "a");
  const cuda::stream st{DEVICE};  // everything is ordered on this stream
  DeviceMemory mem(st);
  set_stack_limit(8192);

  model::Model net;
  net.init(st, true);
  model::infer_init(net);
  long samples_offset = 0;
  if (!a.resume.empty()) {
    if (!net.load(a.resume.c_str(), true)) { fprintf(stderr, "cannot resume from %s\n", a.resume.c_str()); return 1; }
    printf("resumed %s at step %ld\n", a.resume.c_str(), net.step);
    samples_offset = net.loaded_samples;
  } else if (!a.init.empty()) {
    if (!net.load(a.init.c_str(), false)) { fprintf(stderr, "cannot load %s\n", a.init.c_str()); return 1; }
    printf("initialised weights from %s\n", a.init.c_str());
  } else {
    net.init_params(a.seed + 1);
  }

  pmcts::Config cfg;
  cfg.N = a.particles;
  cfg.M = a.iters;
  cfg.eta = a.eta;
  const int G = a.games;
  const int NC = 1 + cfg.N * (cfg.M + 1), EC = NC * 218;  // a tree never holds more than N*(M+1) nodes
  pmcts::Search search;
  search.init(st, &net, G, cfg, NC, EC, a.seed * 7919 + 13, 512);
  if (a.full_prob <= 0.f || a.full_prob > 1.f || a.cheap_iters < 1 || a.cheap_iters > cfg.M) usage();
  search.set_budget(cfg.N * cfg.M, cfg.N * a.cheap_iters, a.full_prob);
  search.enable_cache(a.nncache);

  // one arena shared by the inference (self-play) and training workspaces: they never overlap in time
  const size_t inf_bytes = search.work_bytes(), tr_bytes = model::Work::bytes(a.train_batch, true);
  char* arena = mem.alloc<char>(std::max(inf_bytes, tr_bytes));
  search.set_arena(arena);
  model::Work tw;
  tw.carve(arena, a.train_batch, true);

  pmcts::Sample* replay = mem.alloc<pmcts::Sample>(a.buffer_capacity);
  pmcts::Sample* staging = mem.alloc<pmcts::Sample>((size_t)G * (MAX_STEPS + 1));
  ObsC* tobs = mem.alloc<ObsC>(a.train_batch);
  int* fin_game = mem.alloc<int>(G);
  int* fin_len = mem.alloc<int>(G);
  int* fin_plies = mem.alloc<int>(G);
  float* fin_res = mem.alloc<float>(G);
  Stats* dst = mem.alloc<Stats>(1, 0);
  const pmcts::FinishedGames fin{&dst->nfin, fin_game, fin_len, fin_plies, fin_res};
  float* loss_stats = mem.alloc<float>(4);
  cuda::launch(st, cuda::distribute<64>(G), games_init_k, search.T.games, G);
  st.sync();
  const MemInfo vram = mem_info();
  printf("model %.2fM params | games %d, PMCTS N=%d M=%d eta=%.2f, full-search prob %.2f (cheap M=%d) | train batch %d, replay %ld | "
         "workspace %.1f GB, replay %.1f GB, staging %.1f GB, free %.1f / %.1f GB\n",
         net.lay.count() / 1e6, G, cfg.N, cfg.M, cfg.eta, a.full_prob, a.cheap_iters, a.train_batch, a.buffer_capacity,
         std::max(inf_bytes, tr_bytes) / 1e9, a.buffer_capacity * 800.0 / 1e9, G * 513.0 * 800 / 1e9, vram.free / 1e9,
         vram.total / 1e9);
  fflush(stdout);

  const auto t_start = Clock::now();
  auto t_ckpt = Clock::now();
  const std::string ckpt = a.out_dir + "/ckpt.bin";
  Stats hs{}, prev{};
  unsigned long long prev_rs[4] = {0, 0, 0, 0};
  long seg = 0, samples_trained = 0;
  uint64_t rng = a.seed * 1000003 + 17;
  double train_carry = 0.0;

  while (true) {
    const auto t0 = Clock::now();
    const long evals0 = search.evals, moves0 = search.moves;
    const unsigned long long hits0 = search.cache_hits();
    while (search.moves - moves0 < (long)a.seg_len * G) {
      fill(st, &dst->nfin, 1, 0);
      search.step(a.random_plies, pmcts::Search::mix64_host(rng++), staging, fin);
      cuda::launch(st, blocks<256>(G), flush_k, staging, replay, a.buffer_capacity, dst, fin_game, fin_len, fin_plies,
                   fin_res);
    }
    unsigned long long rs[4];
    copy(st, search.stats, 4, rs);
    copy(st, dst, 1, &hs);
    st.sync();
    const double t_sp = std::chrono::duration<double>(Clock::now() - t0).count();
    const long total = (long)hs.replay_total, size = std::min(total, a.buffer_capacity);
    const long fresh = total - (long)prev.replay_total;

    // training
    const auto t1 = Clock::now();
    int n_steps = 0;
    bool trained = false;
    if (size >= a.min_buffer && fresh > 0) {
      train_carry += a.replay_ratio * fresh / a.train_batch;
      n_steps = (int)train_carry;
      train_carry -= n_steps;
      fill(st, loss_stats, 4, 0);
      for (int s = 0; s < n_steps; s++) {
        cuda::launch(st, blocks<128>(a.train_batch), gather_k, replay, size, pmcts::Search::mix64_host(rng++), tobs,
                     tw.legal, tw.pidx, tw.pval, tw.z);
        cuda::launch(st, blocks<256>(a.train_batch), model::encode_obs_k, tobs, a.train_batch, tw.obs);
        model::forward(net, tw, a.train_batch);
        cuda::launch(st, blocks<256>(a.train_batch), model::loss_k, tw.pol, tw.wdl, tw.legal, tw.pidx, tw.pval, tw.z,
                     a.train_batch, tw.dpol, tw.dwdl, loss_stats);
        model::backward(net, tw, a.train_batch);
        model::adamw_step(net, a.lr, a.warmup_steps, a.weight_decay, a.grad_clip);
        samples_trained += a.train_batch;
      }
      trained = n_steps > 0;
      if (trained) search.invalidate_cache();  // new weights: cached evaluations are stale
    }
    float ls[4] = {0, 0, 0, 0}, gn2 = 0.f;
    if (trained) {
      copy(st, loss_stats, 4, ls);
      copy(st, net.scratch, 1, &gn2);
    }
    st.sync();
    const double t_tr = std::chrono::duration<double>(Clock::now() - t1).count();
    seg++;

    const long dgames = (long)(hs.games - prev.games);
    const long dmoves = search.moves - moves0;
    const double dhits = (double)(search.cache_hits() - hits0);
    const double hit_rate = dhits / std::max(1.0, dhits + (double)(search.evals - evals0));
    const double inherited = (double)(rs[0] - prev_rs[0]) / std::max(1.0, (double)(rs[2] - prev_rs[2]));
    const double full_frac = (double)(rs[3] - prev_rs[3]) / std::max(1.0, (double)(rs[1] - prev_rs[1]));
    for (int i = 0; i < 4; i++) prev_rs[i] = rs[i];
    char line[1024];
    int len = snprintf(line, sizeof(line),
                       "{\"t\": %.1f, \"seg\": %ld, \"step\": %ld, \"buffer\": %ld, \"samples\": %ld, \"new\": %ld, "
                       "\"sp_s\": %.2f, \"tr_s\": %.2f, \"plies_per_s\": %.0f, \"evals_per_s\": %.0f, "
                       "\"evals_per_ply\": %.1f, \"full\": %.3f, \"reused\": %.3f, \"cache_hit\": %.3f, \"games\": %llu, \"avg_len\": %.1f, \"decisive\": %.3f",
                       std::chrono::duration<double>(Clock::now() - t_start).count(), seg, net.step, size,
                       total + samples_offset, fresh, t_sp, t_tr, dmoves / t_sp, (search.evals - evals0) / t_sp,
                       (search.evals - evals0) / (double)std::max(1L, dmoves), full_frac, inherited, hit_rate, hs.games,
                       dgames ? (double)(hs.plies_in_games - prev.plies_in_games) / dgames : 0.0,
                       dgames ? (double)(hs.decisive - prev.decisive) / dgames : 0.0);
    if (trained)
      len += snprintf(line + len, sizeof(line) - len,
                      ", \"pol_loss\": %.4f, \"pol_kl\": %.4f, \"val_loss\": %.4f, \"grad_norm\": %.4f",
                      ls[0] / n_steps, (ls[0] - ls[1]) / n_steps, ls[2] / n_steps, sqrtf(gn2));
    snprintf(line + len, sizeof(line) - len, "}");
    printf("%s\n", line);
    fflush(stdout);
    fprintf(logf, "%s\n", line);
    fflush(logf);
    prev = hs;

    const bool done = total + samples_offset >= a.total_samples || (a.max_segments && seg >= a.max_segments);
    if (done || std::chrono::duration<double>(Clock::now() - t_ckpt).count() > a.ckpt_every_s) {
      net.save(ckpt.c_str(), total + samples_offset);
      t_ckpt = Clock::now();
    }
    if (done) break;
  }
  printf("done; checkpoint %s\n", ckpt.c_str());
  return 0;
}
