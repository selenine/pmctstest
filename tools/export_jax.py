"""Convert a JAX checkpoint (train/train.py ckpt.pkl) into the CUDA format (PMCTSW1).

  python tools/export_jax.py runs/main/ckpt.pkl weights.bin            # weights only (engine / --init)
  python tools/export_jax.py runs/main/ckpt.pkl ckpt.bin --opt          # + AdamW moments and step (--resume)

The tensor layout comes from the CUDA model itself (cuda/build/test_model --layout), so the
two cannot drift apart silently: a missing or mis-shaped tensor is an error.

  python tools/export_jax.py --selftest     # synthesize a small JAX ckpt and export it
"""
import argparse
import os
import pickle
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_parity import get, read_layout  # noqa: E402

TEST_MODEL = os.path.join(HERE, "..", "cuda", "build", "test_model")


def layout():
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([TEST_MODEL, "--layout", d], check=True, stdout=subprocess.DEVNULL)
        return read_layout(d)


def flatten(tree, lay, total):
    flat = np.zeros(total, np.float32)
    for name, off, shape in lay:
        v = np.asarray(get(tree, name), np.float32)
        if v.shape != shape:
            raise ValueError(f"{name}: checkpoint shape {v.shape}, CUDA layout {shape}")
        flat[off:off + v.size] = v.ravel()
    return flat


def find_adam(state):
    """The ScaleByAdamState (count, mu, nu) inside an optax chain state."""
    if hasattr(state, "mu") and hasattr(state, "nu") and hasattr(state, "count"):
        return state
    if isinstance(state, (tuple, list)):
        for s in state:
            r = find_adam(s)
            if r is not None:
                return r
    return None


def export(src, dst, with_opt):
    with open(src, "rb") as f:
        ck = pickle.load(f)
    lay, total = layout()
    params = ck["params"]
    arrays = [flatten(params, lay, total)]
    step = int(ck.get("step", 0))
    if with_opt:
        adam = find_adam(ck["opt_state"])
        if adam is None:
            raise ValueError("no Adam state in opt_state")
        arrays += [flatten(adam.mu, lay, total), flatten(adam.nu, lay, total)]
        step = int(np.asarray(adam.count))
    hdr = b"PMCTSW1\0" + struct.pack("<Qqq4Q", total, step, int(ck.get("samples", 0)), int(with_opt), 0, 0, 0)
    tmp = dst + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        for a in arrays:
            f.write(a.tobytes())
    os.replace(tmp, dst)
    n = sum(int(np.prod(s)) for _, _, s in lay)
    print(f"wrote {dst}: {n / 1e6:.2f}M params, step {step}, samples {ck.get('samples', 0)}"
          f"{', with AdamW moments' if with_opt else ''}")


def selftest():
    sys.path.insert(0, os.path.join(HERE, "..", "train"))
    import jax
    import pgx
    from model import ChessTransformer, ModelConfig
    from train import TrainConfig, make_optimizer

    env = pgx.make("chess")
    state = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 2))
    model = ChessTransformer(ModelConfig())
    params = model.init(jax.random.PRNGKey(1), state.observation)["params"]
    opt_state = make_optimizer(TrainConfig()).init(params)
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "ckpt.pkl")
        with open(src, "wb") as f:
            pickle.dump(dict(params=jax.device_get(params), opt_state=jax.device_get(opt_state), step=0,
                             samples=0), f)
        export(src, os.path.join(d, "w.bin"), False)
        export(src, os.path.join(d, "c.bin"), True)
        lay, total = layout()
        raw = np.fromfile(os.path.join(d, "w.bin"), np.float32, offset=64)
        ref = flatten(jax.device_get(params), lay, total)
        assert raw.size == total and np.array_equal(raw, ref)
        assert os.path.getsize(os.path.join(d, "c.bin")) == 64 + 3 * 4 * total
    print("export selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--opt", action="store_true", help="also export AdamW moments and step")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.src and a.dst:
        export(a.src, a.dst, a.opt)
    else:
        ap.print_usage()
