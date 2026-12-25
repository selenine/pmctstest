"""~10M-parameter chess transformer.

Tokens: 64 square tokens (PGX 8x8x119 observation, row-major over the observation's
(row, col) grid) followed by two learnable tokens, VAL (index 64) and POL (index 65).

Block (pre-norm with LayerNorm Scaling, arXiv 2502.05795):
    h = LN(x) / sqrt(l);  x = x + Attn(h)
    h = LN(x) / sqrt(l);  x = x + MLP(h)        (MLP: d -> 2d -> d, GELU)
No final LayerNorm (the LNS authors recommend dropping it).

Positional information: Selective RoPE (arXiv 2511.17388) adapted to the 8x8 board.
  rotate: per-token angle increments omega = sigmoid(gate) * SiLU(dwconv3x3(W x_hat)),
          x_hat = l2-normalised attention input. Half of each head's rotary pairs take a
          running sum of omega along the row (file axis), half along the column (rank axis).
          The phase difference between two squares on a line is a content-weighted path sum.
  scale:  per-head, per-axis forget gates f = sigmoid(W_f x_hat + b); Lambda = running sum of
          -log f along the same axes; attention logit bias -|dLambda_x| - |dLambda_y|
          (Forgetting-Transformer-style decay, the softmax-stable form of a cumulative gate).
  VAL/POL tokens get no rotation and no decay.

Heads: POL token -> Dense(4672) policy logits; VAL token -> Dense(3) W/D/L logits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import flax.linen as nn

N_SQ = 64
VAL_IDX = 64
POL_IDX = 65
N_TOK = 66
N_ACTIONS = 4672
IN_FEATURES = 119


@dataclass(frozen=True)
class ModelConfig:
    # must match the CUDA build (cuda/model.cuh D, Makefile L; heads of 32): 128 x 4 layers = 1.17M params
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    mlp_ratio: int = 2
    omega_rank: int = 16          # low-rank omega projection (paper's stability fix)
    decay_bias_init: float = 3.0  # f = sigmoid(3) ~ 0.95 per square at init
    compute_dtype: str = "bfloat16"

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def _dtype(cfg: ModelConfig):
    return jnp.dtype(cfg.compute_dtype)


def _dw_center_init(key, shape, dtype=jnp.float32):
    # depthwise 3x3 kernel (3, 3, 1, C): identity at init, neighbours learned
    k = jnp.zeros(shape, dtype)
    return k.at[1, 1].set(1.0)


class SelectivePos2D(nn.Module):
    """Input-dependent rotation phases and decay prefix sums for the 64 square tokens."""

    cfg: ModelConfig

    @nn.compact
    def __call__(self, h):  # h: (B, 66, d), the normalised attention input
        cfg = self.cfg
        H, P = cfg.n_heads, cfg.head_dim // 2
        Pa = P // 2
        B = h.shape[0]
        hs = h[:, :N_SQ].astype(jnp.float32)
        xhat = hs * jax.lax.rsqrt(jnp.sum(hs * hs, axis=-1, keepdims=True) + 1e-6)

        # rotation angle increments
        z = nn.Dense(cfg.omega_rank, use_bias=False, name="omega_down")(xhat)
        z = nn.Dense(H * P, bias_init=nn.initializers.constant(1.0), name="omega_up")(z)
        z = z.reshape(B, 8, 8, H * P)
        z = nn.Conv(H * P, (3, 3), padding="SAME", feature_group_count=H * P,
                    use_bias=False, kernel_init=_dw_center_init, name="omega_conv")(z)
        z = nn.silu(z).reshape(B, 8, 8, H, P)
        gate = nn.sigmoid(nn.Dense(H, name="phase_gate")(xhat)).reshape(B, 8, 8, H, 1)
        omega = z * gate
        log_temp = self.param(
            "log_temp",
            lambda k, s: jnp.tile(jnp.linspace(math.log(0.25), math.log(8.0), Pa), (H, 2)),
            (H, P),
        )
        phi_x = jnp.cumsum(omega[..., :Pa], axis=2)   # along the row  (file axis)
        phi_y = jnp.cumsum(omega[..., Pa:], axis=1)   # along the column (rank axis)
        phi = jnp.concatenate([phi_x, phi_y], axis=-1) * jnp.exp(log_temp)
        phi = phi.reshape(B, N_SQ, H, P)

        # input-dependent decay
        g = nn.Dense(2 * H, kernel_init=nn.initializers.normal(0.02),
                     bias_init=nn.initializers.constant(cfg.decay_bias_init), name="decay_gate")(xhat)
        nlogf = jax.nn.softplus(-g).reshape(B, 8, 8, H, 2)   # -log sigmoid(g) >= 0
        lam_x = jnp.cumsum(nlogf[..., 0], axis=2).reshape(B, N_SQ, H)
        lam_y = jnp.cumsum(nlogf[..., 1], axis=1).reshape(B, N_SQ, H)
        return phi, lam_x, lam_y


def _rotate(x, cos, sin):
    """NeoX-style rotary on the first 64 tokens. x: (B, 66, H, Dh); cos/sin: (B, 64, H, P)."""
    P = cos.shape[-1]
    xs = x[:, :N_SQ].astype(jnp.float32)
    x1, x2 = xs[..., :P], xs[..., P:]
    r = jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1).astype(x.dtype)
    return jnp.concatenate([r, x[:, N_SQ:]], axis=1)


class Attention(nn.Module):
    cfg: ModelConfig

    @nn.compact
    def __call__(self, h, phi, lam_x, lam_y):
        cfg = self.cfg
        dt = _dtype(cfg)
        B = h.shape[0]
        H, Dh = cfg.n_heads, cfg.head_dim
        qkv = nn.Dense(3 * cfg.d_model, dtype=dt, name="qkv")(h).reshape(B, N_TOK, 3, H, Dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        cos, sin = jnp.cos(phi), jnp.sin(phi)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)

        s = jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=jnp.float32) / math.sqrt(Dh)
        # decay bias built from small (B, H, 66) vectors so XLA fuses it into the softmax;
        # pairs involving VAL/POL get zero decay.
        pad = ((0, 0), (0, 0), (0, N_TOK - N_SQ))
        lx = jnp.pad(jnp.transpose(lam_x, (0, 2, 1)), pad)
        ly = jnp.pad(jnp.transpose(lam_y, (0, 2, 1)), pad)
        sq = (jnp.arange(N_TOK) < N_SQ).astype(jnp.float32)
        dec = (jnp.abs(lx[..., :, None] - lx[..., None, :]) + jnp.abs(ly[..., :, None] - ly[..., None, :])) * (sq[:, None] * sq[None, :])
        a = jax.nn.softmax(s - dec, axis=-1)
        o = jnp.einsum("bhqk,bkhd->bqhd", a.astype(dt), v).reshape(B, N_TOK, cfg.d_model)
        return nn.Dense(cfg.d_model, dtype=dt, name="out")(o)


class MLP(nn.Module):
    cfg: ModelConfig

    @nn.compact
    def __call__(self, h):
        dt = _dtype(self.cfg)
        h = nn.Dense(self.cfg.mlp_ratio * self.cfg.d_model, dtype=dt, name="up")(h)
        h = nn.gelu(h)
        return nn.Dense(self.cfg.d_model, dtype=dt, name="down")(h)


class Block(nn.Module):
    cfg: ModelConfig
    layer: int  # 1-based, for LayerNorm Scaling

    @nn.compact
    def __call__(self, x):
        dt = _dtype(self.cfg)
        s = 1.0 / math.sqrt(self.layer)
        h = (nn.LayerNorm(name="ln1")(x) * s)
        phi, lx, ly = SelectivePos2D(self.cfg, name="pos")(h)
        x = x + Attention(self.cfg, name="attn")(h.astype(dt), phi, lx, ly).astype(jnp.float32)
        h = (nn.LayerNorm(name="ln2")(x) * s).astype(dt)
        x = x + MLP(self.cfg, name="mlp")(h).astype(jnp.float32)
        return x


class ChessTransformer(nn.Module):
    cfg: ModelConfig = ModelConfig()

    @nn.compact
    def __call__(self, obs):
        """obs: (B, 8, 8, 119) PGX observation. Returns (policy_logits (B,4672), wdl_logits (B,3)), f32."""
        cfg = self.cfg
        dt = _dtype(cfg)
        B = obs.shape[0]
        x = nn.Dense(cfg.d_model, dtype=dt, name="embed")(obs.reshape(B, N_SQ, IN_FEATURES).astype(dt))
        special = self.param("special", nn.initializers.normal(0.02), (2, cfg.d_model))
        x = jnp.concatenate([x.astype(jnp.float32), jnp.broadcast_to(special, (B, 2, cfg.d_model))], axis=1)
        for l in range(cfg.n_layers):
            x = Block(cfg, l + 1, name=f"block{l}")(x)
        wdl = nn.Dense(3, kernel_init=nn.initializers.zeros, name="val_head")(x[:, VAL_IDX])
        pol = nn.Dense(N_ACTIONS, kernel_init=nn.initializers.zeros, name="pol_head")(x[:, POL_IDX])
        return pol.astype(jnp.float32), wdl.astype(jnp.float32)


def wdl_to_value(wdl_logits):
    p = jax.nn.softmax(wdl_logits, axis=-1)
    return p[..., 0] - p[..., 2]


def count_params(params) -> int:
    return sum(x.size for x in jax.tree.leaves(params))


if __name__ == "__main__":
    import time
    import pgx

    cfg = ModelConfig()
    model = ChessTransformer(cfg)
    env = pgx.make("chess")
    s = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 8))
    params = model.init(jax.random.PRNGKey(1), s.observation)["params"]
    print(f"params: {count_params(params)/1e6:.2f}M")
    fwd = jax.jit(lambda p, o: model.apply({"params": p}, o))
    pol, wdl = fwd(params, s.observation)
    print("shapes", pol.shape, wdl.shape, "finite", bool(jnp.isfinite(pol).all() & jnp.isfinite(wdl).all()))
    for B in (256, 1024):
        o = jnp.broadcast_to(s.observation[:1], (B, 8, 8, 119))
        jax.block_until_ready(fwd(params, o))
        t = time.perf_counter()
        for _ in range(10):
            out = fwd(params, o)
        jax.block_until_ready(out)
        dt = (time.perf_counter() - t) / 10
        print(f"B={B}: {dt*1e3:.1f} ms/forward, {B/dt:,.0f} pos/s")
