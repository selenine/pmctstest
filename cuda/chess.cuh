// PGX-exact chess (pgx/_src/games/chess.py, env v2), usable on host and device.
//
// Conventions (all copied from PGX):
//   square = file * 8 + rank (a1 = 0, a2 = 1, ..., h8 = 63)
//   the board is always seen from the side to move: own pieces > 0, opponent < 0, and it is
//   mirrored (rank r <-> 7 - r) every ply, so "my" pawns always move towards rank 7
//   action label = from * 73 + plane (AlphaZero planes; e2e4 = 2426, O-O-O 2364, O-O 2367)
//   en passant square is set after every double push (even if no capture is possible); it is
//   part of the Zobrist hash, as are castling rights and the side to move
//   terminal: no legal move, halfmove >= 100, insufficient material (OpenSpiel rule), current
//   position seen 3 times, or ply 512. Only checkmate is decisive.
#pragma once
#include <cstdint>
#include <string>
#include "zobrist.h"

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

namespace chess {

enum { EMPTY = 0, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
constexpr int N_ACTIONS = 4672;
constexpr int MAX_STEPS = 512;
constexpr int MAX_MOVES = 256;   // legal moves never exceed 218
constexpr int N_FEAT = 119;      // PGX observation planes

#ifdef __CUDACC__
__device__ const uint64_t D_ZB[64 * 13] = ZOBRIST_BOARD_INIT;
__device__ const uint64_t D_ZC[4] = ZOBRIST_CASTLE_INIT;
__device__ const uint64_t D_ZEP[65] = ZOBRIST_EP_INIT;
#endif
static const uint64_t H_ZB[64 * 13] = ZOBRIST_BOARD_INIT;
static const uint64_t H_ZC[4] = ZOBRIST_CASTLE_INIT;
static const uint64_t H_ZEP[65] = ZOBRIST_EP_INIT;

#if defined(__CUDA_ARCH__)
#define ZB D_ZB
#define ZC D_ZC
#define ZEP D_ZEP
#else
#define ZB H_ZB
#define ZC H_ZC
#define ZEP H_ZEP
#endif

struct Pos {
  int8_t board[64];
  uint8_t castling;  // bit0 my O-O-O, bit1 my O-O, bit2 opp O-O-O, bit3 opp O-O
  int8_t ep;         // en-passant target square (side-to-move view) or -1
  uint8_t color;     // 0: white to move
  uint8_t pad;
  int16_t halfmove;
  int16_t step;
  uint64_t hash;     // PGX (2,) uint32 hash as lo | hi << 32
};

HD int8_t init_piece(int sq) {
  const int f = sq >> 3, r = sq & 7;
  const int8_t back[8] = {ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK};
  if (r == 0) return back[f];
  if (r == 1) return PAWN;
  if (r == 6) return -PAWN;
  if (r == 7) return (int8_t)-back[f];
  return 0;
}

HD uint64_t zobrist(const Pos& p) {
  uint64_t h = p.color == 0 ? ZOBRIST_SIDE : 0ull;
  for (int s = 0; s < 64; s++) h ^= ZB[s * 13 + p.board[s] + 6];
  for (int k = 0; k < 4; k++)
    if (p.castling >> k & 1) h ^= ZC[k];
  h ^= ZEP[p.ep < 0 ? 64 : p.ep];
  return h;
}

HD void init_pos(Pos& p) {
  for (int s = 0; s < 64; s++) p.board[s] = init_piece(s);
  p.castling = 15;
  p.ep = -1;
  p.color = 0;
  p.pad = 0;
  p.halfmove = 0;
  p.step = 0;
  // PGX quirk: the initial state carries the constant INIT_ZOBRIST_HASH, which is NOT the
  // computed hash of the start position (so a return to it never matches ply 0).
  p.hash = ZOBRIST_INIT;
}

// ------------------------------------------------------------------ action labels

// plane for a non-underpromotion move with rank delta dr and file delta dc (-1 if impossible)
HD int move_plane(int dr, int dc) {
  int p = -1;
  if (dc == 0 && dr != 0) p = dr < 0 ? dr + 7 : 6 + dr;
  else if (dr == 0 && dc != 0) p = dc < 0 ? 21 + dc : 20 + dc;
  else if (dr == dc) p = dr < 0 ? 35 + dr : 34 + dr;
  else if (dr == -dc) p = dr > 0 ? 49 - dr : 48 - dr;
  else {
    const int kdr[8] = {-1, 1, -2, 2, -1, 1, -2, 2}, kdc[8] = {-2, -2, -1, -1, 2, 2, 1, 1};
    for (int k = 0; k < 8; k++)
      if (kdr[k] == dr && kdc[k] == dc) p = 56 + k;
  }
  return p < 0 ? -1 : 9 + p;
}

HD int encode(int from, int to, int under) {  // under: -1, 0 rook, 1 bishop, 2 knight
  const int dr = (to & 7) - (from & 7), dc = (to >> 3) - (from >> 3);
  if (under >= 0) return from * 73 + under * 3 + (dc == 0 ? 0 : dc == 1 ? 1 : 2);
  return from * 73 + move_plane(dr, dc);
}

struct Move { int from, to, under; };

HD Move decode(int label) {
  Move m;
  m.from = label / 73;
  const int plane = label % 73;
  if (plane < 9) {
    const int off[3] = {1, 9, -7};
    m.to = m.from + off[plane % 3];
    m.under = plane / 3;
    return m;
  }
  const int p = plane - 9;
  int dr, dc;
  if (p < 7) { dr = p - 7; dc = 0; }
  else if (p < 14) { dr = p - 6; dc = 0; }
  else if (p < 21) { dr = 0; dc = p - 21; }
  else if (p < 28) { dr = 0; dc = p - 20; }
  else if (p < 35) { dr = p - 35; dc = dr; }
  else if (p < 42) { dr = p - 34; dc = dr; }
  else if (p < 49) { dr = 49 - p; dc = -dr; }
  else if (p < 56) { dr = 48 - p; dc = -dr; }
  else {
    const int kdr[8] = {-1, 1, -2, 2, -1, 1, -2, 2}, kdc[8] = {-2, -2, -1, -1, 2, 2, 1, 1};
    dr = kdr[p - 56]; dc = kdc[p - 56];
  }
  m.to = ((m.from >> 3) + dc) * 8 + (m.from & 7) + dr;
  m.under = -1;
  return m;
}

// ------------------------------------------------------------------ attacks and move generation

HD bool on_board(int f, int r) { return (unsigned)f < 8u && (unsigned)r < 8u; }

// is square `pos` attacked by the opponent (negative pieces)?
HD bool attacked(const int8_t* b, int pos) {
  const int f0 = pos >> 3, r0 = pos & 7;
  if (r0 < 7) {
    if (f0 > 0 && b[pos - 7] == -PAWN) return true;
    if (f0 < 7 && b[pos + 9] == -PAWN) return true;
  }
  const int ndf[8] = {1, 2, 2, 1, -1, -2, -2, -1}, ndr[8] = {2, 1, -1, -2, -2, -1, 1, 2};
  for (int k = 0; k < 8; k++) {
    const int f = f0 + ndf[k], r = r0 + ndr[k];
    if (on_board(f, r) && b[f * 8 + r] == -KNIGHT) return true;
  }
  const int ddf[8] = {0, 0, 1, -1, 1, 1, -1, -1}, ddr[8] = {1, -1, 0, 0, 1, -1, 1, -1};
  for (int k = 0; k < 8; k++) {
    int f = f0 + ddf[k], r = r0 + ddr[k];
    if (!on_board(f, r)) continue;
    int8_t q = b[f * 8 + r];
    if (q == -KING) return true;
    const int8_t slider = k < 4 ? -ROOK : -BISHOP;
    while (true) {
      if (q != 0) {
        if (q == slider || q == -QUEEN) return true;
        break;
      }
      f += ddf[k]; r += ddr[k];
      if (!on_board(f, r)) break;
      q = b[f * 8 + r];
    }
  }
  return false;
}

HD int king_square(const int8_t* b) {
  for (int s = 0; s < 64; s++)
    if (b[s] == KING) return s;
  return 0;
}

HD bool in_check(const Pos& p) { return attacked(p.board, king_square(p.board)); }

// Legal action labels of p; returns the count. `out` may be null (count / existence only).
// stop_at_first: return as soon as one legal move is found (terminal tests).
// Legal moves of the piece on `from` (own piece or nothing), in PGX order; out may be null.
// b is a scratch copy of the board (restored on return), ksq the own king's square.
HD int gen_square(const Pos& p, int8_t* b, int ksq, int from, int16_t* out, bool stop_at_first) {
  const int8_t pc = b[from];
  if (pc <= 0) return 0;
  int n = 0;
  // try (from, to) as a plain move; legal iff own king is not attacked afterwards
  auto try_move = [&](int fr, int to, bool ep_capture) -> bool {
    const int8_t pcc = b[fr], cap = b[to];
    int8_t epc = 0;
    b[to] = pcc; b[fr] = 0;
    if (ep_capture) { epc = b[to - 1]; b[to - 1] = 0; }
    const bool ok = !attacked(b, pcc == KING ? to : ksq);
    b[fr] = pcc; b[to] = cap;
    if (ep_capture) b[to - 1] = epc;
    return ok;
  };
  auto emit = [&](int label) {
    if (out) out[n] = (int16_t)label;
    n++;
  };
  const int f0 = from >> 3, r0 = from & 7;
  if (pc == PAWN) {
    // pushes
    if (r0 < 7 && b[from + 1] == 0) {
      if (try_move(from, from + 1, false)) {
        emit(encode(from, from + 1, -1));
        if (r0 == 6) for (int u = 0; u < 3; u++) emit(encode(from, from + 1, u));
        if (stop_at_first) return n;
      }
      if (r0 == 1 && b[from + 2] == 0 && try_move(from, from + 2, false)) {
        emit(encode(from, from + 2, -1));
        if (stop_at_first) return n;
      }
    }
    // captures (including en passant)
    for (int df = -1; df <= 1; df += 2) {
      const int f = f0 + df, r = r0 + 1;
      if (!on_board(f, r)) continue;
      const int to = f * 8 + r;
      const bool is_ep = p.ep >= 0 && to == p.ep && b[to - 1] == -PAWN && b[to] == 0;
      if (b[to] < 0 || is_ep) {
        if (try_move(from, to, is_ep)) {
          emit(encode(from, to, -1));
          if (r0 == 6) for (int u = 0; u < 3; u++) emit(encode(from, to, u));
          if (stop_at_first) return n;
        }
      }
    }
  } else if (pc == KNIGHT || pc == KING) {
    const int ndf[8] = {1, 2, 2, 1, -1, -2, -2, -1}, ndr[8] = {2, 1, -1, -2, -2, -1, 1, 2};
    const int kdf[8] = {0, 0, 1, -1, 1, 1, -1, -1}, kdr[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    for (int k = 0; k < 8; k++) {
      const int f = f0 + (pc == KNIGHT ? ndf[k] : kdf[k]), r = r0 + (pc == KNIGHT ? ndr[k] : kdr[k]);
      if (!on_board(f, r)) continue;
      const int to = f * 8 + r;
      if (b[to] <= 0 && try_move(from, to, false)) {
        emit(encode(from, to, -1));
        if (stop_at_first) return n;
      }
    }
  } else {
    const int ddf[8] = {0, 0, 1, -1, 1, 1, -1, -1}, ddr[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    const int k0 = pc == BISHOP ? 4 : 0, k1 = pc == ROOK ? 4 : 8;
    for (int k = k0; k < k1; k++) {
      int f = f0 + ddf[k], r = r0 + ddr[k];
      while (on_board(f, r)) {
        const int to = f * 8 + r;
        if (b[to] > 0) break;
        if (try_move(from, to, false)) {
          emit(encode(from, to, -1));
          if (stop_at_first) return n;
        }
        if (b[to] < 0) break;
        f += ddf[k]; r += ddr[k];
      }
    }
  }
  return n;
}

// castling moves (PGX: rights, empty squares, rook/king in place, king path not attacked); they
// come after all piece moves
HD int gen_castling(const Pos& p, const int8_t* b, int16_t* out) {
  int n = 0;
  if ((p.castling & 1) && b[0] == ROOK && b[8] == 0 && b[16] == 0 && b[24] == 0 && b[32] == KING &&
      !attacked(b, 16) && !attacked(b, 24) && !attacked(b, 32)) {
    if (out) out[n] = 2364;
    n++;
  }
  if ((p.castling & 2) && b[32] == KING && b[40] == 0 && b[48] == 0 && b[56] == ROOK &&
      !attacked(b, 32) && !attacked(b, 40) && !attacked(b, 48)) {
    if (out) out[n] = 2367;
    n++;
  }
  return n;
}

HD int legal_moves(const Pos& p, int16_t* out, bool stop_at_first = false) {
  int8_t b[64];
  for (int s = 0; s < 64; s++) b[s] = p.board[s];
  const int ksq = king_square(b);
  int n = 0;
  for (int from = 0; from < 64; from++) {
    n += gen_square(p, b, ksq, from, out ? out + n : nullptr, stop_at_first);
    if (stop_at_first && n) return n;
  }
  return n + gen_castling(p, b, out ? out + n : nullptr);
}

HD bool insufficient_material(const Pos& p) {
  int n = 0, npr = 0, nb = 0, nb_dark = 0;
  for (int s = 0; s < 64; s++) {
    const int a = p.board[s] < 0 ? -p.board[s] : p.board[s];
    if (a == 0) continue;
    n++;
    if (a >= ROOK || a == PAWN) npr++;
    if (a == BISHOP) {
      nb++;
      if ((((s >> 3) + (s & 7)) & 1) == 0) nb_dark++;
    }
  }
  npr -= 2;  // the two kings
  return n <= 2 || (n == 3 && npr == 0) || (n == nb + 2 && (nb_dark == nb || nb_dark == 0));
}

HD int8_t flip_sq(int8_t x) { return x < 0 ? x : (int8_t)((x >> 3) * 8 + 7 - (x & 7)); }

// mirror a board to the other side's view (PGX _flip on one board)
HD void flip_board(const int8_t* src, int8_t* dst) {
  for (int s = 0; s < 64; s++) dst[s] = (int8_t)-src[(s & ~7) | (7 - (s & 7))];
}

// Play `label` (assumed legal): PGX _apply_move + _flip + hash + step. Returns the reward for the
// side that moved only via the caller (needs the terminal test); this only updates the position.
HD void play(Pos& p, int label) {
  const Move m = decode(label);
  int8_t* b = p.board;
  int8_t piece = b[m.from];
  if (p.ep >= 0 && piece == PAWN && p.ep == m.to) b[m.to - 1] = 0;
  const bool dbl = piece == PAWN && (m.to - m.from == 2 || m.from - m.to == 2);
  const int8_t new_ep = dbl ? (int8_t)((m.to + m.from) / 2) : (int8_t)-1;
  const bool captured = b[m.to] < 0 || dbl;
  p.halfmove = (captured || piece == PAWN) ? 0 : p.halfmove + 1;
  if (piece == KING && m.from == 32 && m.to == 16) { b[0] = 0; b[24] = ROOK; }
  if (piece == KING && m.from == 32 && m.to == 48) { b[56] = 0; b[40] = ROOK; }
  uint8_t c = p.castling;
  if (m.from == 32 || m.from == 0) c &= ~1;
  if (m.from == 32 || m.from == 56) c &= ~2;
  if (m.to == 7) c &= ~4;
  if (m.to == 63) c &= ~8;
  if (piece == PAWN && (m.from & 7) == 6 && m.under < 0) piece = QUEEN;
  if (m.under >= 0) piece = m.under == 0 ? ROOK : m.under == 1 ? BISHOP : KNIGHT;
  b[m.from] = 0;
  b[m.to] = piece;
  // flip to the opponent's view
  int8_t nb[64];
  flip_board(b, nb);
  for (int s = 0; s < 64; s++) b[s] = nb[s];
  p.color ^= 1;
  p.ep = flip_sq(new_ep);
  p.castling = (uint8_t)(((c >> 2) & 3) | ((c & 3) << 2));
  p.step++;
  p.hash = zobrist(p);
}

// Terminal test given the number of earlier occurrences of p.hash in the game (PGX rep >= 2
// means the position has occurred twice before). Sets *mate if the side to move is checkmated.
// is_terminal with the number of legal moves already known
HD bool is_terminal_n(const Pos& p, int prior_repeats, int nlegal, bool* mate) {
  *mate = nlegal == 0 && in_check(p);
  return nlegal == 0 || p.halfmove >= 100 || insufficient_material(p) || prior_repeats >= 2 || p.step >= MAX_STEPS;
}

HD bool is_terminal(const Pos& p, int prior_repeats, bool* mate) {
  *mate = false;
  const bool no_moves = legal_moves(p, nullptr, true) == 0;
  if (no_moves && in_check(p)) *mate = true;
  return no_moves || p.halfmove >= 100 || insufficient_material(p) || prior_repeats >= 2 ||
         p.step >= MAX_STEPS;
}

// ------------------------------------------------------------------ observation

// Compact form of the PGX observation (what the network needs), 528 bytes.
struct ObsC {
  int8_t boards[8][64];  // PGX board_history: slot i = i plies ago, side-to-move view, zeros if empty
  uint8_t rep1;          // bit i: slot i position occurs more than once in the game history
  uint8_t castling;
  uint8_t color;
  int8_t ep;             // needed to regenerate legal moves
  int16_t halfmove;
  int16_t step;
  uint8_t pad[8];
};

// value of PGX observation plane `f` at observation cell (row, col); obs = rot90(board)
// so cell (row, col) is square col * 8 + (7 - row).
HD float obs_value(const ObsC& o, int row, int col, int f) {
  const int sq = col * 8 + 7 - row;
  if (f < 112) {
    const int slot = f / 14, k = f % 14;
    if (k < 12) {
      const int pc = o.boards[slot][sq];
      return (k < 6 ? pc == k + 1 : pc == -(k - 5)) ? 1.f : 0.f;
    }
    const int r1 = o.rep1 >> slot & 1;
    return (k == 12 ? r1 == 0 : r1 == 1) ? 1.f : 0.f;
  }
  if (f == 112) return (float)o.color;
  if (f == 113) return (float)o.step / (float)MAX_STEPS;
  if (f < 118) return (float)(o.castling >> (f - 114) & 1);
  return (float)o.halfmove / 100.f;
}

// Position (for legal moves) of slot 0 of a compact observation.
HD void obs_to_pos(const ObsC& o, Pos& p) {
  for (int s = 0; s < 64; s++) p.board[s] = o.boards[0][s];
  p.castling = o.castling;
  p.ep = o.ep;
  p.color = o.color;
  p.pad = 0;
  p.halfmove = o.halfmove;
  p.step = o.step;
  p.hash = zobrist(p);
}

// ------------------------------------------------------------------ game with history

struct GameHist {
  Pos cur;
  int8_t ring[8][64];               // ring[ply & 7]: board at that ply, in that ply's side-to-move view
  uint64_t hashes[MAX_STEPS + 1];   // hashes[ply]
  int16_t hist_start;               // first ply whose board/hash is known (0, or the FEN's ply)
  int16_t pad[3];
};

HD void game_reset(GameHist& g, const Pos& p) {
  g.cur = p;
  g.hist_start = p.step;
  for (int s = 0; s < 64; s++) g.ring[p.step & 7][s] = p.board[s];
  g.hashes[p.step] = p.hash;
}

HD void game_init(GameHist& g) {
  Pos p;
  init_pos(p);
  game_reset(g, p);
}

// occurrences of hash h among plies [hist_start, upto]
HD int count_hash(const GameHist& g, uint64_t h, int upto) {
  int c = 0;
  for (int t = g.hist_start; t <= upto; t++) c += g.hashes[t] == h;
  return c;
}

// Play a legal move. Returns true if the game is over; *reward is the mover's reward (+1 mate, else 0).
HD bool game_play(GameHist& g, int label, float* reward) {
  play(g.cur, label);
  const int t = g.cur.step;
  for (int s = 0; s < 64; s++) g.ring[t & 7][s] = g.cur.board[s];
  g.hashes[t] = g.cur.hash;
  bool mate;
  const bool term = is_terminal(g.cur, count_hash(g, g.cur.hash, t) - 1, &mate);
  *reward = mate ? 1.f : 0.f;
  return term;
}

HD void game_obs(const GameHist& g, ObsC& o) {
  const int t = g.cur.step;
  o.rep1 = 0;
  for (int i = 0; i < 8; i++) {
    const int ply = t - i;
    if (ply < g.hist_start) {
      for (int s = 0; s < 64; s++) o.boards[i][s] = 0;
      continue;
    }
    if (i & 1) flip_board(g.ring[ply & 7], o.boards[i]);
    else for (int s = 0; s < 64; s++) o.boards[i][s] = g.ring[ply & 7][s];
    if (count_hash(g, g.hashes[ply], t) > 1) o.rep1 |= (uint8_t)(1 << i);
  }
  o.castling = g.cur.castling;
  o.color = g.cur.color;
  o.ep = g.cur.ep;
  o.halfmove = g.cur.halfmove;
  o.step = g.cur.step;
  for (int k = 0; k < 8; k++) o.pad[k] = 0;
}

// ------------------------------------------------------------------ UCI / FEN (host)

// absolute square (white's view) of a side-to-move square
inline int abs_sq(const Pos& p, int sq) { return p.color == 0 ? sq : (sq & ~7) | (7 - (sq & 7)); }

inline std::string sq_name(int sq) { return std::string(1, (char)('a' + (sq >> 3))) + (char)('1' + (sq & 7)); }

inline std::string to_uci(const Pos& p, int label) {
  const Move m = decode(label);
  std::string s = sq_name(abs_sq(p, m.from)) + sq_name(abs_sq(p, m.to));
  if (m.under >= 0) s += "rbn"[m.under];
  else if (p.board[m.from] == PAWN && (m.from & 7) == 6) s += 'q';
  return s;
}

// label of a UCI move in p, or -1 if it is not legal
inline int from_uci(const Pos& p, const std::string& u) {
  if (u.size() < 4) return -1;
  auto sq = [](char f, char r) { return (f - 'a') * 8 + (r - '1'); };
  int from = sq(u[0], u[1]), to = sq(u[2], u[3]);
  if (from < 0 || from > 63 || to < 0 || to > 63) return -1;
  from = abs_sq(p, from);  // abs_sq is its own inverse
  to = abs_sq(p, to);
  int under = -1;
  if (u.size() > 4) under = u[4] == 'r' ? 0 : u[4] == 'b' ? 1 : u[4] == 'n' ? 2 : -1;
  if (move_plane((to & 7) - (from & 7), (to >> 3) - (from >> 3)) < 0 && under < 0) return -1;
  const int label = encode(from, to, under);
  int16_t mv[MAX_MOVES];
  const int n = legal_moves(p, mv);
  for (int i = 0; i < n; i++)
    if (mv[i] == label) return label;
  return -1;
}

// FEN -> Pos following pgx.experimental.chess.from_fen, except that the ply counter is taken
// from the fullmove number (PGX leaves it at 0) so the ply/512 input and the 512-ply rule match
// what the network saw in self-play.
inline bool parse_fen(const std::string& fen, Pos& p) {
  char board[96], side[4], cast[8], ep[4];
  int half = 0, full = 1;
  const int got = sscanf(fen.c_str(), "%95s %3s %7s %3s %d %d", board, side, cast, ep, &half, &full);
  if (got < 4) return false;
  int8_t absb[64] = {0};
  int rank = 7, file = 0;
  for (const char* c = board; *c; c++) {
    if (*c == '/') { rank--; file = 0; continue; }
    if (*c >= '1' && *c <= '8') { file += *c - '0'; continue; }
    const char* pcs = "pnbrqk";
    const char lc = (char)(*c | 0x20);
    int ix = 0;
    for (int i = 0; i < 6; i++)
      if (pcs[i] == lc) ix = i + 1;
    if (!ix || file > 7 || rank < 0) return false;
    absb[file * 8 + rank] = (int8_t)((*c >= 'a') ? -ix : ix);
    file++;
  }
  const bool black = side[0] == 'b';
  p.color = black;
  for (int s = 0; s < 64; s++) p.board[s] = black ? (int8_t)-absb[(s & ~7) | (7 - (s & 7))] : absb[s];
  const std::string cs = cast;
  const int wq = cs.find('Q') != std::string::npos, wk = cs.find('K') != std::string::npos;
  const int bq = cs.find('q') != std::string::npos, bk = cs.find('k') != std::string::npos;
  p.castling = black ? (uint8_t)(bq | bk << 1 | wq << 2 | wk << 3) : (uint8_t)(wq | wk << 1 | bq << 2 | bk << 3);
  p.ep = -1;
  if (ep[0] != '-') {
    const int e = (ep[0] - 'a') * 8 + (ep[1] - '1');
    p.ep = (int8_t)(black ? flip_sq((int8_t)e) : e);
  }
  p.pad = 0;
  p.halfmove = (int16_t)half;
  int step = 2 * (full - 1) + (black ? 1 : 0);
  p.step = (int16_t)(step < 0 ? 0 : step > MAX_STEPS - 1 ? MAX_STEPS - 1 : step);
  p.hash = zobrist(p);
  return true;
}

}  // namespace chess
