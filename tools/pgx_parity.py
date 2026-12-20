"""PGX parity check for the CUDA chess core.

  python tools/pgx_parity.py gen  --games 512 --out /tmp/parity   # random PGX games -> reference files
  cuda/build/test_chess /tmp/parity                              # replays the actions on the GPU (and CPU)
  python tools/pgx_parity.py cmp  --out /tmp/parity               # compares masks, observations, hashes, terminal, rewards

Random games are uniform over legal moves: that already reaches 512 plies, the 50-move rule,
repetitions, underpromotions, en passant and checkmates often enough over a few hundred games.
"""
import argparse
import os

import numpy as np

SCALAR = (113, 118)
BIN = [i for i in range(119) if i not in SCALAR]


def gen(a):
    import jax
    import jax.numpy as jnp
    import pgx

    env = pgx.make("chess")
    B, T = a.games, 512
    key = jax.random.PRNGKey(a.seed)
    k0, key = jax.random.split(key)
    state = jax.vmap(env.init)(jax.random.split(k0, B))

    def rec(s):
        obs = s.observation
        return dict(
            mask=jnp.packbits(s.legal_action_mask, axis=-1),
            obsb=jnp.packbits(obs[..., jnp.array(BIN)].astype(jnp.uint8).reshape(B, -1), axis=-1),
            obss=obs[:, 0, 0, jnp.array(SCALAR)],
            hash=s._x.hash_history[:, 0],
            term=s.terminated,
            rew=s.rewards[jnp.arange(B), 1 - s.current_player],  # reward of the side that just moved
        )

    def body(s, k):
        r = rec(s)
        logits = jnp.where(s.legal_action_mask, 0.0, -jnp.inf)
        act = jax.random.categorical(k, logits).astype(jnp.int32)
        act = jnp.where(s.terminated, -1, act)
        ns = jax.vmap(env.step)(s, jnp.maximum(act, 0))
        ns = jax.tree.map(lambda x, y: jnp.where(s.terminated.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), s, ns)
        r["act"] = act
        return ns, r

    state, recs = jax.jit(lambda s, k: jax.lax.scan(body, s, jax.random.split(k, T)))(state, key)
    last = jax.jit(rec)(state)
    recs = jax.device_get(recs)
    last = jax.device_get(last)
    os.makedirs(a.out, exist_ok=True)
    for k in ("mask", "obsb", "obss", "hash", "term", "rew"):
        full = np.concatenate([recs[k], last[k][None]], 0)  # (T+1, B, ...)
        np.save(os.path.join(a.out, f"ref_{k}.npy"), full)
    acts = recs["act"].astype(np.int16)  # (T, B)
    acts.tofile(os.path.join(a.out, "actions.bin"))
    with open(os.path.join(a.out, "dims.txt"), "w") as f:
        f.write(f"{T} {B}\n")
    lens = (acts >= 0).sum(0)
    term = full = np.load(os.path.join(a.out, "ref_term.npy"))
    rew = np.load(os.path.join(a.out, "ref_rew.npy"))
    print(f"games {B}, mean length {lens.mean():.1f}, max {lens.max()}, decisive {(np.abs(rew).sum(0) > 0).mean():.3f}")


def cmp(a):
    T, B = map(int, open(os.path.join(a.out, "dims.txt")).read().split())
    acts = np.fromfile(os.path.join(a.out, "actions.bin"), np.int16).reshape(T, B)
    alive = np.concatenate([np.ones((1, B), bool), acts >= 0], 0)  # state t exists iff t == 0 or act[t-1] >= 0
    ok = True
    for dev in ("gpu", "cpu"):
        mine = {}
        for k, dt, shape in (("mask", np.uint8, (584,)), ("obsb", np.uint8, (64 * 117 // 8,)),
                             ("obss", np.float32, (2,)), ("hash", np.uint32, (2,)),
                             ("term", np.uint8, ()), ("rew", np.float32, ())):
            path = os.path.join(a.out, f"{dev}_{k}.bin")
            if not os.path.exists(path):
                continue
            mine[k] = np.fromfile(path, dt).reshape((T + 1, B) + shape)
        if not mine:
            continue
        for k, v in mine.items():
            ref = np.load(os.path.join(a.out, f"ref_{k}.npy"))
            if k == "term":
                ref = ref.astype(np.uint8)
            if k == "obss":
                bad = ~np.isclose(v, ref, atol=1e-6).all(-1)
            else:
                bad = (v != ref).reshape(T + 1, B, -1).any(-1)
            bad &= alive
            if k == "mask":  # PGX sets the mask to all-ones at terminal states (env convention)
                bad &= ~np.load(os.path.join(a.out, "ref_term.npy"))
            n = int(bad.sum())
            print(f"[{dev}] {k:5s}: {n} mismatching states of {int(alive.sum())}")
            if n:
                ok = False
                t, b = np.argwhere(bad)[0]
                print(f"   first at ply {t}, game {b}; actions so far: {acts[:t, b].tolist()}")
    print("PARITY OK" if ok else "PARITY FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "cmp"])
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/tmp/parity")
    cmp(ap.parse_args()) if ap.parse_args().cmd == "cmp" else gen(ap.parse_args())
