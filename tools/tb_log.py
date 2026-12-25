"""Mirror a training run's log.jsonl into TensorBoard event files (<run>/tb), live.

  $(head -1 $(which tensorboard) | cut -c3-) tools/tb_log.py cuda/runs/<name>   # the Python that has tensorboard

x axis: training samples generated. Reads the log only, so it can be started, stopped and restarted at
any time (the whole log is converted again). Exits once the log has been silent for --idle seconds.
"""
import argparse
import glob
import json
import os
import time

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

GROUPS = {
    "loss": ("pol_loss", "pol_kl", "val_loss", "grad_norm"),
    "games": ("avg_len", "decisive", "games"),
    "search": ("evals_per_ply", "reused", "cache_hit", "full"),
    "speed": ("plies_per_s", "evals_per_s", "sp_s", "tr_s"),
    "progress": ("step", "buffer", "new"),
}

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--idle", type=float, default=1800)
a = ap.parse_args()
log, out = os.path.join(a.run, "log.jsonl"), os.path.join(a.run, "tb")
for f in glob.glob(os.path.join(out, "events.out.tfevents.*")):  # from an earlier start of this script
    os.remove(f)
writer = EventFileWriter(out, flush_secs=5)
start, last, buf = None, time.time(), ""
with open(log) as f:
    while time.time() - last < a.idle:
        chunk = f.readline()
        if not chunk:
            time.sleep(2)
            continue
        buf += chunk
        if not buf.endswith("\n"):  # line still being written
            continue
        d, buf, last = json.loads(buf), "", time.time()
        if start is None:  # d["t"]: seconds since the start of the run
            with open(log) as g:
                start = os.path.getmtime(log) - json.loads([l for l in g if l.endswith("\n")][-1])["t"]
        values = [Summary.Value(tag=f"{g}/{k}", simple_value=d[k]) for g, ks in GROUPS.items() for k in ks if k in d]
        writer.add_event(Event(wall_time=start + d["t"], step=int(d["samples"]), summary=Summary(value=values)))
writer.close()
