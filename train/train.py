"""Self-play RL for the chess transformer: PGX chess + mctx Gumbel MuZero search + replay buffer.

Self-play runs continuously (games are never cut at iteration boundaries): each segment advances
all envs `seg_len` plies, finished games are turned into training samples (policy target =
Gumbel improved policy, value target = final W/D/L from the mover's perspective) and pushed into
a host-RAM replay buffer, then `replay_ratio * new_samples / batch` training steps are taken.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from dataclasses import asdict, dataclass

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.92")

import jax
import jax.numpy as jnp
import mctx
import numpy as np
import optax
import pgx

from model import N_ACTIONS, ChessTransformer, ModelConfig, count_params, wdl_to_value

SCALAR_PLANES = (113, 118)   # step_count/512 and halfmove/100: the only non-binary observation planes
POL_K = 64                   # sparse top-k storage of the policy target
MASK_BYTES = (N_ACTIONS + 7) // 8


@dataclass
class TrainConfig:
    selfplay_batch: int = 1024
    num_simulations: int = 24
    considered_actions: int = 8
    random_plies: int = 8          # sample from the improved policy for the first plies
    seg_len: int = 32              # plies per self-play segment
    buffer_capacity: int = 1_500_000
    min_buffer: int = 100_000
    train_batch: int = 1024
    replay_ratio: float = 4.0      # each sample is trained on ~this many times
    lr: float = 5e-4
    warmup_steps: int = 2000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    total_samples: int = 80_000_000
    ckpt_every_s: int = 1800
    out_dir: str = "runs/main"
    seed: int = 0


# ----------------------------------------------------------------------------- replay buffer

class ReplayBuffer:
    def __init__(self, cap: int):
        self.cap, self.size, self.ptr, self.total = cap, 0, 0, 0
        self.obs = np.zeros((cap, 8, 8, 119), np.uint8)
        self.scal = np.zeros((cap, 2), np.float32)
        self.pidx = np.zeros((cap, POL_K), np.int16)
        self.pval = np.zeros((cap, POL_K), np.float16)
        self.mask = np.zeros((cap, MASK_BYTES), np.uint8)
        self.wdl = np.zeros((cap,), np.int8)

    def add(self, d: dict):
        n = len(d["wdl"])
        idx = (self.ptr + np.arange(n)) % self.cap
        for k in ("obs", "scal", "pidx", "pval", "mask", "wdl"):
            getattr(self, k)[idx] = d[k]
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)
        self.total += n

    def sample(self, rng: np.random.Generator, n: int) -> dict:
        i = np.sort(rng.integers(0, self.size, n))
        return {k: getattr(self, k)[i] for k in ("obs", "scal", "pidx", "pval", "mask", "wdl")}


class GameAssembler:
    """Collects per-env plies until each game ends, then emits samples with W/D/L targets."""

    def __init__(self, n_envs: int):
        self.pending = [[] for _ in range(n_envs)]
        self.lengths, self.results = [], []   # stats for finished games

    def push(self, seg: dict, sid: int) -> list:
        """Register segment `sid`; return finished games as (chunks, wdl). A chunk is (sid, env, t0, t1)."""
        T, B = seg["done"].shape
        out = []
        for b in range(B):
            start = 0
            for t in np.nonzero(seg["done"][:, b])[0]:
                self.pending[b].append((sid, b, start, t + 1))
                chunks, self.pending[b] = self.pending[b], []
                n = sum(c[3] - c[2] for c in chunks)
                # game ended at ply t; the reward is to the player who made the final move.
                # sample k (0..n-1) was played by the final mover iff (n-1-k) is even.
                r = float(seg["reward"][t, b])
                z = np.where((n - 1 - np.arange(n)) % 2 == 0, r, -r)
                wdl = np.where(z > 0, 0, np.where(z < 0, 2, 1)).astype(np.int8)
                out.append((chunks, wdl))
                self.lengths.append(n)
                self.results.append(r != 0)
                start = t + 1
            if start < T:
                self.pending[b].append((sid, b, start, T))
        return out

    def materialize(self, finished, seg_store: dict) -> dict:
        """finished: list of (chunks, wdl); chunks refer to segments held in seg_store[id]."""
        parts = {k: [] for k in ("obs", "scal", "pidx", "pval", "mask")}
        wdls = []
        for chunks, wdl in finished:
            for (sid, b, s0, s1) in chunks:
                seg = seg_store[sid]
                for k in parts:
                    parts[k].append(seg[k][s0:s1, b])
            wdls.append(wdl)
        d = {k: np.concatenate(v, 0) for k, v in parts.items()}
        d["wdl"] = np.concatenate(wdls, 0)
        return d


# ----------------------------------------------------------------------------- self-play

def make_fns(model: ChessTransformer, tc: TrainConfig, env):
    B = tc.selfplay_batch

    def forward(params, obs):
        return model.apply({"params": params}, obs)

    def recurrent_fn(params, rng_key, action, state):
        del rng_key
        player = state.current_player
        state = jax.vmap(env.step)(state, action)
        pol, wdl = forward(params, state.observation)
        pol = jnp.where(state.legal_action_mask, pol - pol.max(-1, keepdims=True), jnp.finfo(pol.dtype).min)
        value = jnp.where(state.terminated, 0.0, wdl_to_value(wdl))
        reward = state.rewards[jnp.arange(B), player]
        discount = jnp.where(state.terminated, 0.0, -1.0)
        return mctx.RecurrentFnOutput(reward=reward, discount=discount, prior_logits=pol, value=value), state

    def compact(state, weights):
        obs = state.observation
        scal = obs[:, 0, 0, list(SCALAR_PLANES)]
        obs_u8 = obs.at[..., list(SCALAR_PLANES)].set(0.0).astype(jnp.uint8)
        pval, pidx = jax.lax.top_k(weights, POL_K)
        mask = jnp.packbits(state.legal_action_mask, axis=-1)
        return obs_u8, scal, pidx.astype(jnp.int16), pval.astype(jnp.float16), mask

    def step_fn(carry, key):
        params, state = carry
        k1, k2, k3 = jax.random.split(key, 3)
        pol, wdl = forward(params, state.observation)
        root = mctx.RootFnOutput(prior_logits=pol, value=wdl_to_value(wdl), embedding=state)
        out = mctx.gumbel_muzero_policy(
            params=params, rng_key=k1, root=root, recurrent_fn=recurrent_fn,
            num_simulations=tc.num_simulations, invalid_actions=~state.legal_action_mask,
            max_num_considered_actions=tc.considered_actions, gumbel_scale=1.0,
            qtransform=mctx.qtransform_completed_by_mix_value,
        )
        sampled = jax.random.categorical(k2, jnp.log(out.action_weights + 1e-12))
        action = jnp.where(state._step_count < tc.random_plies, sampled, out.action)
        obs_u8, scal, pidx, pval, mask = compact(state, out.action_weights)
        actor = state.current_player
        nxt = jax.vmap(env.step)(state, action)
        reward = nxt.rewards[jnp.arange(B), actor]
        done = nxt.terminated | nxt.truncated
        fresh = jax.vmap(env.init)(jax.random.split(k3, B))
        nxt = jax.tree.map(lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), fresh, nxt)
        rec = dict(obs=obs_u8, scal=scal, pidx=pidx, pval=pval, mask=mask, reward=reward, done=done)
        return (params, nxt), rec

    @jax.jit
    def selfplay_segment(params, state, key):
        (_, state), recs = jax.lax.scan(step_fn, (params, state), jax.random.split(key, tc.seg_len))
        return state, recs

    return forward, selfplay_segment


def make_train_step(model: ChessTransformer, opt):
    def loss_fn(params, batch):
        obs = batch["obs"].astype(jnp.float32)
        for j, p in enumerate(SCALAR_PLANES):
            obs = obs.at[..., p].set(batch["scal"][:, j, None, None])
        pol, wdl = model.apply({"params": params}, obs)
        legal = jnp.unpackbits(batch["mask"], axis=-1, count=N_ACTIONS).astype(bool)
        logp = jax.nn.log_softmax(jnp.where(legal, pol, -1e9), axis=-1)
        tgt = jnp.zeros_like(pol).at[jnp.arange(pol.shape[0])[:, None], batch["pidx"].astype(jnp.int32)].add(
            batch["pval"].astype(jnp.float32))
        tgt = tgt / jnp.maximum(tgt.sum(-1, keepdims=True), 1e-9)
        pol_loss = -(tgt * logp).sum(-1).mean()
        ent = -(tgt * jnp.log(jnp.maximum(tgt, 1e-12))).sum(-1).mean()
        val_loss = optax.softmax_cross_entropy_with_integer_labels(wdl, batch["wdl"].astype(jnp.int32)).mean()
        return pol_loss + val_loss, dict(pol_loss=pol_loss, pol_kl=pol_loss - ent, val_loss=val_loss)

    @jax.jit
    def train_step(params, opt_state, batch):
        (_, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params, batch)
        upd, opt_state = opt.update(g, opt_state, params)
        params = optax.apply_updates(params, upd)
        aux["grad_norm"] = optax.global_norm(g)
        return params, opt_state, aux

    return train_step


def make_optimizer(tc: TrainConfig):
    sched = optax.join_schedules(
        [optax.linear_schedule(0.0, tc.lr, tc.warmup_steps), optax.constant_schedule(tc.lr)], [tc.warmup_steps])
    decay_mask = lambda p: jax.tree_util.tree_map_with_path(
        lambda path, x: x.ndim >= 2 and "special" not in jax.tree_util.keystr(path), p)
    return optax.chain(optax.clip_by_global_norm(tc.grad_clip),
                       optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=tc.weight_decay, mask=decay_mask))


# ----------------------------------------------------------------------------- main loop

def save_ckpt(path, params, opt_state, step, samples, mcfg, tc):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(dict(params=jax.device_get(params), opt_state=jax.device_get(opt_state), step=step,
                         samples=samples, model_cfg=asdict(mcfg), train_cfg=asdict(tc)), f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    for k, v in asdict(TrainConfig()).items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--max_segments", type=int, default=0, help="stop after N segments (smoke tests)")
    args = ap.parse_args()
    tc = TrainConfig(**{k: getattr(args, k) for k in asdict(TrainConfig())})
    os.makedirs(tc.out_dir, exist_ok=True)
    log = open(os.path.join(tc.out_dir, "log.jsonl"), "a")

    mcfg = ModelConfig()
    model = ChessTransformer(mcfg)
    env = pgx.make("chess")
    key = jax.random.PRNGKey(tc.seed)
    key, k0, k1 = jax.random.split(key, 3)
    state = jax.vmap(env.init)(jax.random.split(k0, tc.selfplay_batch))
    params = model.init(k1, state.observation[:2])["params"]
    opt = make_optimizer(tc)
    opt_state = opt.init(params)
    step, samples_trained = 0, 0
    if args.resume:
        with open(args.resume, "rb") as f:
            ck = pickle.load(f)
        params, opt_state, step = ck["params"], ck["opt_state"], ck["step"]
    print(f"model params {count_params(params)/1e6:.2f}M; config {json.dumps(asdict(tc))}", flush=True)

    _, selfplay_segment = make_fns(model, tc, env)
    train_step = make_train_step(model, opt)
    buf = ReplayBuffer(tc.buffer_capacity)
    asm = GameAssembler(tc.selfplay_batch)
    seg_store = {}
    rng = np.random.default_rng(tc.seed)
    t_start, t_ckpt, seg_id = time.time(), time.time(), 0
    ckpt_path = os.path.join(tc.out_dir, "ckpt.pkl")

    while buf.total < tc.total_samples:
        t0 = time.time()
        key, sk = jax.random.split(key)
        state, recs = selfplay_segment(params, state, sk)
        recs = jax.device_get(recs)
        t_sp = time.time() - t0

        # game assembly: segments stay in host RAM until every game touching them has finished
        seg_store[seg_id] = recs
        finished = asm.push(recs, seg_id)
        new = 0
        if finished:
            d = asm.materialize(finished, seg_store)
            buf.add(d)
            new = len(d["wdl"])
        live = {c[0] for p in asm.pending for c in p}
        for sid in list(seg_store):
            if sid not in live:
                del seg_store[sid]
        seg_id += 1

        # training
        t1 = time.time()
        aux = None
        if buf.size >= tc.min_buffer and new > 0:
            n_steps = max(1, int(round(tc.replay_ratio * new / tc.train_batch)))
            for _ in range(n_steps):
                batch = buf.sample(rng, tc.train_batch)
                params, opt_state, aux = train_step(params, opt_state, batch)
                step += 1
                samples_trained += tc.train_batch
            aux = {k: float(v) for k, v in jax.device_get(aux).items()}
        t_tr = time.time() - t1

        lens = asm.lengths[-500:]
        rec = dict(t=round(time.time() - t_start, 1), seg=seg_id, step=step, buffer=buf.size, samples=buf.total,
                   new=new, sp_s=round(t_sp, 2), tr_s=round(t_tr, 2),
                   plies_per_s=round(tc.seg_len * tc.selfplay_batch / max(t_sp, 1e-6)),
                   games=len(asm.lengths), avg_len=round(float(np.mean(lens)), 1) if lens else None,
                   decisive=round(float(np.mean(asm.results[-500:])), 3) if lens else None)
        if aux:
            rec.update({k: round(v, 4) for k, v in aux.items()})
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()

        if time.time() - t_ckpt > tc.ckpt_every_s:
            save_ckpt(ckpt_path, params, opt_state, step, buf.total, mcfg, tc)
            t_ckpt = time.time()
        if args.max_segments and seg_id >= args.max_segments:
            break

    save_ckpt(ckpt_path, params, opt_state, step, buf.total, mcfg, tc)


if __name__ == "__main__":
    main()
