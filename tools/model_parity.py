"""Check the CUDA transformer (cuda/model.cuh) against train/model.py.

  cuda/build/test_model --layout DIR
  python tools/model_parity.py gen DIR     # params (perturbed so every path has gradient), batch, JAX refs
  cuda/build/test_model DIR
  python tools/model_parity.py cmp DIR

JAX is run twice: with the model's bf16 matmuls and with float32 everywhere. The CUDA model
(bf16 tensor-core matmuls, fp32 elsewhere) should sit about as close to the fp32 reference as
JAX-bf16 does.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
POL_K = 64
NA = 4672


def read_layout(d):
    lay, total = [], 0
    for line in open(os.path.join(d, "layout.txt")):
        f = line.split()
        if f[0] == "TOTAL":
            total = int(f[1])
            continue
        lay.append((f[0], int(f[1]), tuple(int(x) for x in f[2:])))
    return lay, total


def get(tree, name):
    for k in name.split("/"):
        tree = tree[k]
    return tree


def loss_fn(model, params, obs, legal, tgt_idx, tgt_val, z):
    import jax
    import jax.numpy as jnp
    import optax
    pol, wdl = model.apply({"params": params}, obs)
    logp = jax.nn.log_softmax(jnp.where(legal, pol, -1e9), axis=-1)
    tgt = jnp.zeros_like(pol).at[jnp.arange(pol.shape[0])[:, None], tgt_idx].add(tgt_val)
    tgt = tgt / jnp.maximum(tgt.sum(-1, keepdims=True), 1e-9)
    pol_loss = -(tgt * logp).sum(-1).mean()
    val_loss = optax.softmax_cross_entropy_with_integer_labels(wdl, z).mean()
    return pol_loss + val_loss, (pol, wdl, pol_loss, val_loss)


def gen(d, B=64, seed=0):
    import jax
    import jax.numpy as jnp
    import pgx
    from model import ChessTransformer, ModelConfig

    lay, total = read_layout(d)
    env = pgx.make("chess")
    key = jax.random.PRNGKey(seed)
    k0, k1, k2, k3, k4 = jax.random.split(key, 5)
    s = jax.vmap(env.init)(jax.random.split(k0, B))
    nsteps = jax.random.randint(k1, (B,), 0, 160)

    def body(s, x):
        t, k = x
        a = jax.random.categorical(k, jnp.where(s.legal_action_mask, 0.0, -jnp.inf))
        ns = jax.vmap(env.step)(s, a)
        keep = (t >= nsteps) | ns.terminated
        return jax.tree.map(lambda o, n: jnp.where(keep.reshape((-1,) + (1,) * (o.ndim - 1)), o, n), s, ns), None

    s, _ = jax.lax.scan(body, s, (jnp.arange(160), jax.random.split(k2, 160)))
    obs = np.asarray(s.observation, np.float32)
    legal = np.asarray(s.legal_action_mask)
    # sparse targets: random weights over up to 64 legal moves
    rng = np.random.default_rng(seed)
    pidx = np.zeros((B, POL_K), np.int16)
    pval = np.zeros((B, POL_K), np.float16)
    for b in range(B):
        lm = np.nonzero(legal[b])[0]
        k = min(len(lm), POL_K)
        pidx[b, :k] = rng.choice(lm, k, replace=False)
        pval[b, :k] = rng.dirichlet(np.ones(k) * 0.3).astype(np.float16)
    z = rng.integers(0, 3, B).astype(np.int8)

    model = ChessTransformer(ModelConfig())
    params = model.init(k3, obs[:2])["params"]
    # perturb every parameter so zero-initialised heads etc. carry gradient everywhere
    leaves, tdef = jax.tree.flatten(params)
    ks = jax.random.split(k4, len(leaves))
    leaves = [l + 0.05 * jnp.std(l + 1e-3) * jax.random.normal(k, l.shape) + (0.02 * jax.random.normal(k, l.shape) if np.abs(np.asarray(l)).max() == 0 else 0)
              for l, k in zip(leaves, ks)]
    params = jax.tree.unflatten(tdef, leaves)
    flat = np.zeros(total, np.float32)
    for name, off, shape in lay:
        v = np.asarray(get(params, name), np.float32)
        assert v.shape == shape, (name, v.shape, shape)
        flat[off:off + v.size] = v.ravel()
    flat.tofile(os.path.join(d, "params.bin"))
    obs.tofile(os.path.join(d, "obs.bin"))
    bits = np.zeros((B, NA // 32 + 1), np.uint32)
    for b in range(B):
        for a in np.nonzero(legal[b])[0]:
            bits[b, a >> 5] |= np.uint32(1) << np.uint32(a & 31)
    bits.tofile(os.path.join(d, "legal.bin"))
    pidx.tofile(os.path.join(d, "pidx.bin"))
    pval.tofile(os.path.join(d, "pval.bin"))
    z.tofile(os.path.join(d, "z.bin"))
    open(os.path.join(d, "batch.txt"), "w").write(f"{B}\n")

    for tag, dt in (("bf16", "bfloat16"), ("f32", "float32")):
        # the fp32 reference must not use TF32 (JAX's default matmul precision on this GPU)
        jax.config.update("jax_default_matmul_precision", "highest" if tag == "f32" else None)
        m = ChessTransformer(ModelConfig(compute_dtype=dt))
        f = jax.jit(jax.value_and_grad(lambda p: loss_fn(m, p, obs, legal, pidx.astype(np.int32),
                                                         pval.astype(np.float32), z.astype(np.int32)), has_aux=True))
        (loss, (pol, wdl, pl, vl)), g = f(params)
        np.save(os.path.join(d, f"j{tag}_pol.npy"), np.asarray(pol))
        np.save(os.path.join(d, f"j{tag}_wdl.npy"), np.asarray(wdl))
        np.save(os.path.join(d, f"j{tag}_loss.npy"), np.array([float(pl), float(vl)]))
        gflat = np.zeros(total, np.float32)
        for name, off, shape in lay:
            v = np.asarray(get(g, name), np.float32)
            gflat[off:off + v.size] = v.ravel()
        gflat.tofile(os.path.join(d, f"j{tag}_grads.bin"))
        print(f"JAX {tag}: pol_loss {float(pl):.5f} val_loss {float(vl):.5f}")


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def cmp(d):
    lay, total = read_layout(d)
    B = int(open(os.path.join(d, "batch.txt")).read())
    c_pol = np.fromfile(os.path.join(d, "c_pol.bin"), np.float32).reshape(B, NA)
    c_wdl = np.fromfile(os.path.join(d, "c_wdl.bin"), np.float32).reshape(B, 3)
    c_st = np.fromfile(os.path.join(d, "c_stats.bin"), np.float32)
    c_g = np.fromfile(os.path.join(d, "c_grads.bin"), np.float32)
    f_pol, f_wdl = np.load(os.path.join(d, "jf32_pol.npy")), np.load(os.path.join(d, "jf32_wdl.npy"))
    b_pol, b_wdl = np.load(os.path.join(d, "jbf16_pol.npy")), np.load(os.path.join(d, "jbf16_wdl.npy"))
    f_g = np.fromfile(os.path.join(d, "jf32_grads.bin"), np.float32)
    b_g = np.fromfile(os.path.join(d, "jbf16_grads.bin"), np.float32)
    fl, bl = np.load(os.path.join(d, "jf32_loss.npy")), np.load(os.path.join(d, "jbf16_loss.npy"))
    print(f"losses  cuda pol {c_st[0]:.5f} val {c_st[2]:.5f} | jax-f32 {fl[0]:.5f} {fl[1]:.5f} | jax-bf16 {bl[0]:.5f} {bl[1]:.5f}")
    print(f"policy logits rel err vs f32: cuda {rel(c_pol, f_pol):.2e}  jax-bf16 {rel(b_pol, f_pol):.2e}")
    print(f"wdl logits    rel err vs f32: cuda {rel(c_wdl, f_wdl):.2e}  jax-bf16 {rel(b_wdl, f_wdl):.2e}")
    worst, ok = [], True
    for name, off, shape in lay:
        n = int(np.prod(shape))
        ec, eb = rel(c_g[off:off + n], f_g[off:off + n]), rel(b_g[off:off + n], f_g[off:off + n])
        worst.append((ec, eb, name))
    worst.sort(reverse=True)
    print("gradient rel err vs jax-f32 (worst 12 tensors): cuda | jax-bf16")
    for ec, eb, name in worst[:12]:
        print(f"  {name:40s} {ec:.2e} | {eb:.2e}")
    allc, allb = rel(c_g, f_g), rel(b_g, f_g)
    print(f"all grads: cuda {allc:.2e} | jax-bf16 {allb:.2e}")
    # pass if CUDA is within 3x of JAX-bf16's own deviation (or tiny) on every tensor, or within
    # 1.5x of JAX-bf16's worst deviation on the same kind of tensor in any block (small tensors such
    # as gate biases are noisy: one block's JAX-bf16 error can be lucky)
    kind = lambda n: n.split("/", 1)[1] if n.startswith("block") else n
    kind_max = {}
    for ec, eb, n in worst:
        kind_max[kind(n)] = max(kind_max.get(kind(n), 0.0), eb)
    bad = [n for ec, eb, n in worst if ec > max(3 * eb, 2e-2) and ec > 1.5 * kind_max[kind(n)]]
    ok = not bad and rel(c_pol, f_pol) < max(3 * rel(b_pol, f_pol), 1e-2)
    pi = os.path.join(d, "c_pol_inf.bin")
    if os.path.exists(pi):  # fused inference path (bf16 residual stream, cuda/fused.cuh)
        i_pol = np.fromfile(pi, np.float32).reshape(B, NA)
        i_wdl = np.fromfile(os.path.join(d, "c_wdl_inf.bin"), np.float32).reshape(B, 3)
        print(f"fused inference (bf16 residual) rel err vs f32: policy {rel(i_pol, f_pol):.2e}  wdl {rel(i_wdl, f_wdl):.2e}"
              f"  (vs the fp32-residual CUDA path: policy {rel(i_pol, c_pol):.2e})")
        ok = ok and rel(i_pol, f_pol) < max(4 * rel(b_pol, f_pol), 3e-2) and rel(i_wdl, f_wdl) < max(4 * rel(b_wdl, f_wdl), 3e-2)
    print("MODEL PARITY OK" if ok else f"MODEL PARITY FAILED {bad[:10]}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    cmd, d = sys.argv[1], sys.argv[2]
    os.makedirs(d, exist_ok=True)
    gen(d) if cmd == "gen" else cmp(d)
