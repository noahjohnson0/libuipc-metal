"""Recompute the Metal-CUDA comparison in outcome.json from the committed arrays.

    python3 docs/metal/records/fold-run/compare.py

Reads matched-frames-and-forces.npz and metal-steps.jsonl.gz next to this file, prints each
recomputed number beside the recorded one and exits 1 if any differs. Cloth distances are
per-coordinate: max |x_metal - x_cuda| and the RMS over all coordinates, in metres.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
m = np.load(here / "matched-frames-and-forces.npz")
rec = json.loads((here / "outcome.json").read_text())


def dist(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.abs(d).max()), float(np.sqrt(np.mean(d * d)))


peak = int(np.argmax(m["max_abs_m"]))
last_max, last_rms = dist(m["last_cloth_metal"], m["last_cloth_cuda"])
peak_max, _ = dist(m["peak_cloth_metal"], m["peak_cloth_cuda"])
got = {
    "cloth.matched_frames": len(m["t"]),
    "cloth.peak_time_s": float(m["t"][peak]),
    "cloth.max_abs_m": peak_max,
    "cloth.final_common_time_s": float(m["t"][-1]),
    "cloth.last_common_max_abs_m": last_max,
    "cloth.last_common_rms_m": last_rms,
    "sensor_samples.matched": len(m["s_t"]),
}
for key in ("pad_N", "pad_Ft", "pad_Ft_sum", "pad_muN"):
    a, b = m[f"{key}_metal"], m[f"{key}_cuda"]
    got[f"pad_forces.{key}.max_abs_N"] = float(np.abs(a - b).max())
    got[f"pad_forces.{key}.rms_N"] = float(np.sqrt(np.mean((a - b) ** 2)))

steps = [json.loads(line) for line in gzip.open(here / "metal-steps.jsonl.gz", "rt")]
newton = np.array([s["stats"]["newton_iterations"] for s in steps])
got["metal.steps"] = len(steps)
got["metal.nonconverged_steps"] = sum(not s["stats"]["converged"] for s in steps)
got["metal.newton_mean"] = float(newton.mean())
got["metal.newton_max"] = int(newton.max())


def recorded(path):
    node = rec
    for part in path.split("."):
        node = node[part]
    return node


bad = 0
for key, value in got.items():
    want = recorded(key)
    ok = np.isclose(value, want, rtol=1e-12, atol=0)
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {key}: recomputed {value:.9g}, recorded {want:.9g}")
print(f"compare: {len(got) - bad}/{len(got)} match")
sys.exit(1 if bad else 0)
