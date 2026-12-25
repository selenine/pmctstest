#include <algorithm>
// Replays PGX reference games (tools/pgx_parity.py gen) on the GPU and on the CPU and writes
// masks / observations / hashes / terminal flags / rewards for tools/pgx_parity.py cmp.
// Also runs perft on a few standard positions (host) as an independent move-generator check.
#include <cstdio>
#include <cstdlib>
#include <future>
#include <string>
#include <vector>
#include "chess.cuh"
#include "common.cuh"

using namespace chess;

constexpr int MASK_B = 584, OBSB_B = 936;

struct Out {
  uint8_t* mask; uint8_t* obsb; float* obss; uint32_t* hash; uint8_t* term; float* rew;
};

HD void write_state(const GameHist& g, bool term, float rew, Out o, size_t idx) {
  int16_t mv[MAX_MOVES];
  const int n = legal_moves(g.cur, mv);
  uint8_t* m = o.mask + idx * MASK_B;
  for (int i = 0; i < MASK_B; i++) m[i] = 0;
  for (int i = 0; i < n; i++) m[mv[i] >> 3] |= (uint8_t)(0x80 >> (mv[i] & 7));
  ObsC ob;
  game_obs(g, ob);
  uint8_t* ob8 = o.obsb + idx * OBSB_B;
  for (int i = 0; i < OBSB_B; i++) ob8[i] = 0;
  int bit = 0;
  for (int row = 0; row < 8; row++)
    for (int col = 0; col < 8; col++)
      for (int f = 0; f < N_FEAT; f++) {
        if (f == 113 || f == 118) continue;
        if (obs_value(ob, row, col, f) != 0.f) ob8[bit >> 3] |= (uint8_t)(0x80 >> (bit & 7));
        bit++;
      }
  o.obss[idx * 2] = obs_value(ob, 0, 0, 113);
  o.obss[idx * 2 + 1] = obs_value(ob, 0, 0, 118);
  o.hash[idx * 2] = (uint32_t)g.cur.hash;
  o.hash[idx * 2 + 1] = (uint32_t)(g.cur.hash >> 32);
  o.term[idx] = term;
  o.rew[idx] = rew;
}

HD void replay(int b, int T, int B, const int16_t* acts, GameHist& g, Out o) {
  game_init(g);
  write_state(g, false, 0.f, o, (size_t)b);
  for (int t = 0; t < T; t++) {
    const int a = acts[(size_t)t * B + b];
    if (a < 0) break;
    float rew;
    const bool term = game_play(g, a, &rew);
    write_state(g, term, rew, o, (size_t)(t + 1) * B + b);
  }
}

__global__ void replay_kernel(int T, int B, const int16_t* acts, GameHist* games, Out o) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < B) replay(b, T, B, acts, games[b], o);
}

// warp-parallel rules: play lab[i] from in[i] (one warp each), then the new position's legal moves
__global__ void warp_rules_kernel(int N, const Pos* in, const int16_t* lab, Pos* out, int16_t* moves, int* cnt, uint8_t* flags) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (i >= N) return;
  WarpPos q;
  warp_play(in[i], lab[i], lane, q);
  warp_store(q, lane, out[i]);
  const Boards b = warp_boards(q.c0, q.c1);
  int16_t mv[58];
  bool check;
  const int m = warp_moves(b, q.castling, q.ep, lane, mv, &check);
  int incl = m;
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  for (int k = 0; k < m; k++)
    if (incl - m + k < MAX_MOVES) moves[(size_t)i * MAX_MOVES + incl - m + k] = mv[k];
  if (lane == 31) {
    cnt[i] = incl;
    flags[i] = (uint8_t)(check | insufficient_bb(b) << 1);
  }
}

// compare them with the serial rules on random games and on random piece placements
static bool check_warp_rules() {
  std::vector<Pos> in;
  std::vector<int16_t> lab;
  uint64_t rng = 12345;
  auto rnd = [&](int n) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return (int)((rng >> 33) % n);
  };
  int16_t mv[MAX_MOVES];
  for (int game = 0; game < 1500; game++) {
    Pos p;
    init_pos(p);
    for (int ply = 0; ply < 250; ply++) {
      const int n = legal_moves(p, mv);
      if (n == 0) break;
      in.push_back(p);
      lab.push_back(mv[rnd(n)]);
      play(p, lab.back());
    }
  }
  const size_t ngame = in.size();
  while (in.size() < ngame + 300000) {
    Pos p;
    init_pos(p);
    for (int s = 0; s < 64; s++) p.board[s] = 0;
    const bool home = rnd(3) == 0;  // kings and rooks at home: castling
    if (home) {
      p.board[32] = KING; p.board[39] = -KING;
      p.board[0] = p.board[56] = ROOK; p.board[7] = p.board[63] = -ROOK;
    } else {
      p.board[rnd(64)] = KING;
      int k;
      do k = rnd(64); while (p.board[k]);
      p.board[k] = -KING;
    }
    for (int k = rnd(24); k > 0; k--) {
      const int sq = rnd(64), t = 1 + rnd(5), r = sq & 7;
      if (p.board[sq] || (t == PAWN && (r == 0 || r == 7))) continue;
      p.board[sq] = (int8_t)(rnd(2) ? t : -t);
    }
    p.castling = home ? (uint8_t)rnd(16) : 0;
    p.color = (uint8_t)rnd(2);
    p.halfmove = (int16_t)rnd(100);
    p.step = (int16_t)rnd(500);
    for (int f = 0; f < 8; f++)  // en passant wherever the pawns allow it
      if (p.board[f * 8 + 4] == -PAWN && !p.board[f * 8 + 5] && !p.board[f * 8 + 6]) p.ep = (int8_t)(f * 8 + 5);
    p.hash = zobrist(p);
    Pos o = p;  // unreachable if the side that just moved is in check (its king could be captured)
    flip_board(p.board, o.board);
    if (in_check(o)) continue;
    const int n = legal_moves(p, mv);
    if (n == 0) continue;
    // prefer double pushes now and then: the reply may capture en passant
    int pick = mv[rnd(n)];
    if (rnd(2))
      for (int i = 0; i < n; i++) {
        const Move m = decode(mv[i]);
        if (p.board[m.from] == PAWN && m.to - m.from == 2) pick = mv[i];
      }
    in.push_back(p);
    lab.push_back((int16_t)pick);
  }
  const int N = (int)in.size();
  Pos *din, *dout;
  int16_t *dlab, *dmv;
  int* dn;
  uint8_t* dfl;
  CK(cudaMalloc(&din, N * sizeof(Pos)));
  CK(cudaMalloc(&dout, N * sizeof(Pos)));
  CK(cudaMalloc(&dlab, N * 2l));
  CK(cudaMalloc(&dmv, (size_t)N * MAX_MOVES * 2));
  CK(cudaMalloc(&dn, N * 4l));
  CK(cudaMalloc(&dfl, N));
  CK(cudaMemcpy(din, in.data(), N * sizeof(Pos), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dlab, lab.data(), N * 2l, cudaMemcpyHostToDevice));
  warp_rules_kernel<<<(N + 7) / 8, 256>>>(N, din, dlab, dout, dmv, dn, dfl);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<Pos> out(N);
  std::vector<int16_t> gmv((size_t)N * MAX_MOVES);
  std::vector<int> gn(N);
  std::vector<uint8_t> fl(N);
  CK(cudaMemcpy(out.data(), dout, N * sizeof(Pos), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(gmv.data(), dmv, gmv.size() * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(gn.data(), dn, N * 4l, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(fl.data(), dfl, N, cudaMemcpyDeviceToHost));
  for (void* q : {(void*)din, (void*)dout, (void*)dlab, (void*)dmv, (void*)dn, (void*)dfl}) CK(cudaFree(q));
  long bad_pos = 0, bad_mv = 0, bad_fl = 0, checks = 0, eps = 0, castles = 0, promos = 0, mates = 0, insuf = 0;
  for (int i = 0; i < N; i++) {
    Pos p = in[i];
    play(p, lab[i]);
    const Pos& g = out[i];
    bad_pos += memcmp(p.board, g.board, 64) != 0 || p.castling != g.castling || p.ep != g.ep || p.color != g.color ||
               p.halfmove != g.halfmove || p.step != g.step || p.hash != g.hash;
    const int n = legal_moves(p, mv);
    const bool bm = n != gn[i] || memcmp(mv, &gmv[(size_t)i * MAX_MOVES], n * 2) != 0;
    if (bm && bad_mv < 3) {
      printf("  mismatch at %d: serial %d moves, warp %d, ep %d castling %d, board", i, n, gn[i], p.ep, p.castling);
      for (int s = 0; s < 64; s++) printf(" %d", p.board[s]);
      printf("\n");
    }
    bad_mv += bm;
    const bool c = in_check(p), im = insufficient_material(p);
    bad_fl += (c | im << 1) != fl[i];
    checks += c; mates += c && n == 0; insuf += im;
    for (int k = 0; k < n; k++) {
      const Move m = decode(mv[k]);
      eps += p.board[m.from] == PAWN && m.to == p.ep;
      castles += p.board[m.from] == KING && (m.to - m.from == 16 || m.from - m.to == 16);
      promos += m.under >= 0;
    }
  }
  const bool ok = !bad_pos && !bad_mv && !bad_fl && eps > 100 && castles > 100 && mates > 100;
  printf("warp rules: %zu game + %zu random positions (%ld in check, %ld mates, %ld insufficient, %ld ep, %ld castling, "
         "%ld underpromotion moves): bad positions %ld, move lists %ld, flags %ld %s\n",
         ngame, N - ngame, checks, mates, insuf, eps, castles, promos, bad_pos, bad_mv, bad_fl, ok ? "ok" : "MISMATCH");
  return ok;
}

static uint64_t perft(const Pos& p, int depth) {
  int16_t mv[MAX_MOVES];
  const int n = legal_moves(p, mv);
  if (depth == 1) return n;
  uint64_t s = 0;
  for (int i = 0; i < n; i++) {
    Pos q = p;
    play(q, mv[i]);
    s += perft(q, depth - 1);
  }
  return s;
}

int main(int argc, char** argv) {
  std::future<bool> warp_ok;  // runs beside the host checks
  if (argc < 2) warp_ok = std::async(std::launch::async, check_warp_rules);
  // perft from the start position (PGX semantics are standard chess legality)
  {
    Pos p;
    init_pos(p);
    const uint64_t want[5] = {20, 400, 8902, 197281, 4865609};
    bool ok = true;
    for (int d = 1; d <= 5; d++) {
      const uint64_t got = perft(p, d);
      printf("perft(%d) = %llu %s\n", d, (unsigned long long)got, got == want[d - 1] ? "ok" : "MISMATCH");
      ok &= got == want[d - 1];
    }
    if (zobrist(p) != 0x0ae2e2f86fc29f68ull) { printf("start-position hash mismatch\n"); ok = false; }
    if (!ok) return 1;
  }
  // UCI <-> label round trip and FEN parsing
  {
    Pos a, b;
    init_pos(a);
    parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", b);
    bool ok = memcmp(a.board, b.board, 64) == 0 && a.castling == b.castling && a.ep == b.ep && a.step == b.step;
    uint64_t rng = 1;
    long checked = 0;
    for (int game = 0; game < 300 && ok; game++) {
      Pos p;
      init_pos(p);
      for (int ply = 0; ply < 200; ply++) {
        int16_t mv[MAX_MOVES];
        const int n = legal_moves(p, mv);
        if (n == 0) break;
        for (int i = 0; i < n; i++, checked++)
          if (from_uci(p, to_uci(p, mv[i])) != mv[i]) {
            printf("UCI round trip failed: label %d -> %s\n", mv[i], to_uci(p, mv[i]).c_str());
            ok = false;
          }
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        play(p, mv[(rng >> 33) % n]);
      }
    }
    printf("UCI round trip: %ld moves %s\n", checked, ok ? "ok" : "MISMATCH");
    if (!ok) return 1;
  }
  if (argc < 2) return warp_ok.get() ? 0 : 1;
  const std::string dir = argv[1];
  if (dir == "--uci-dump") {  // random games: "<moves>|<legal moves>" per position, for tools/uci_check.py
    uint64_t rng = 99;
    for (int game = 0; game < 40; game++) {
      Pos p;
      init_pos(p);
      std::string hist;
      for (int ply = 0; ply < 160; ply++) {
        int16_t mv[MAX_MOVES];
        const int n = legal_moves(p, mv);
        if (n == 0) break;
        std::vector<std::string> u;
        for (int i = 0; i < n; i++) u.push_back(to_uci(p, mv[i]));
        std::sort(u.begin(), u.end());
        printf("%s|", hist.c_str());
        for (auto& x : u) printf("%s ", x.c_str());
        printf("\n");
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const int k = (int)((rng >> 33) % n);
        hist += (hist.empty() ? "" : " ") + to_uci(p, mv[k]);
        play(p, mv[k]);
      }
    }
    return 0;
  }
  int T, B;
  FILE* f = fopen((dir + "/dims.txt").c_str(), "r");
  if (!f || fscanf(f, "%d %d", &T, &B) != 2) { fprintf(stderr, "bad dims\n"); return 1; }
  fclose(f);
  std::vector<int16_t> acts((size_t)T * B);
  f = fopen((dir + "/actions.bin").c_str(), "rb");
  if (fread(acts.data(), 2, acts.size(), f) != acts.size()) { fprintf(stderr, "bad actions\n"); return 1; }
  fclose(f);
  const size_t S = (size_t)(T + 1) * B;
  auto save = [&](const std::string& name, const void* p, size_t bytes) {
    FILE* g = fopen((dir + "/" + name).c_str(), "wb");
    fwrite(p, 1, bytes, g);
    fclose(g);
  };
  const size_t sizes[6] = {MASK_B, OBSB_B, 8, 8, 1, 4};
  const char* names[6] = {"mask", "obsb", "obss", "hash", "term", "rew"};
  // GPU
  {
    void* d[6];
    for (int i = 0; i < 6; i++) { CK(cudaMalloc(&d[i], S * sizes[i])); CK(cudaMemset(d[i], 0, S * sizes[i])); }
    Out o{(uint8_t*)d[0], (uint8_t*)d[1], (float*)d[2], (uint32_t*)d[3], (uint8_t*)d[4], (float*)d[5]};
    int16_t* dacts;
    GameHist* games;
    CK(cudaMalloc(&dacts, acts.size() * 2));
    CK(cudaMemcpy(dacts, acts.data(), acts.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&games, sizeof(GameHist) * B));
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 16384));
    replay_kernel<<<(B + 63) / 64, 64>>>(T, B, dacts, games, o);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> h;
    for (int i = 0; i < 6; i++) {
      h.resize(S * sizes[i]);
      CK(cudaMemcpy(h.data(), d[i], h.size(), cudaMemcpyDeviceToHost));
      save(std::string("gpu_") + names[i] + ".bin", h.data(), h.size());
    }
  }
  // CPU
  {
    std::vector<std::vector<uint8_t>> h(6);
    for (int i = 0; i < 6; i++) h[i].assign(S * sizes[i], 0);
    Out o{h[0].data(), h[1].data(), (float*)h[2].data(), (uint32_t*)h[3].data(), h[4].data(), (float*)h[5].data()};
    GameHist* g = new GameHist;
    for (int b = 0; b < B; b++) replay(b, T, B, acts.data(), *g, o);
    delete g;
    for (int i = 0; i < 6; i++) save(std::string("cpu_") + names[i] + ".bin", h[i].data(), h[i].size());
  }
  printf("wrote gpu_*.bin and cpu_*.bin to %s\n", dir.c_str());
  return 0;
}
