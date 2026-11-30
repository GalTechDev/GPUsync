"""Runs every case for ONE library (in its own process) and prints the results as JSON.

    python bench/worker.py BACKEND [--quick] [--suites a,b] [--only NAME]

BACKEND: numpy, pandas, torch:cpu, torch:mps, torch:cuda, or gpusync:<device> (gpusync:metal:0, gpusync:opencl:0,
gpusync:cuda:0, gpusync:cpu:0…).
"""

import argparse
import json
import os
import statistics
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cases import CASES  # noqa: E402


def timed(fn, sync, min_time=0.4):
    """Median time of one iteration: warm-up (compilation), then batches of k calls closed by a sync, k chosen
    so that a batch lasts ≥ ~20 ms (asynchronous GPUs: the queue is measured, not the call)."""
    for _ in range(2):
        fn()
        sync()
    t = time.perf_counter()
    fn()
    sync()
    one = max(time.perf_counter() - t, 1e-7)
    k = max(1, min(1000, int(0.02 / one)))
    samples, end = [], time.perf_counter() + min_time
    while len(samples) < 5 or (time.perf_counter() < end and len(samples) < 40):
        t = time.perf_counter()
        for _ in range(k):
            fn()
        sync()
        samples.append((time.perf_counter() - t) / k)
    return statistics.median(samples)


class Backend:
    def __init__(self, name):
        self.name = name
        self.kind = name.split(":")[0]

    # ── placement ──
    def setup(self):
        if self.kind.startswith("torch"):
            import torch

            self.torch = torch
            self.dev = torch.device(self.name.split(":", 1)[1])
        elif self.kind == "gpusync":
            import gpusync as gs

            self.gs = gs
            self.dev = self.name.split(":", 1)[1]
            gs.set_default_device(self.dev)

    def place(self, d, case):
        out = {}
        for k, v in d.items():
            out[k] = [self._one(x, case, k) for x in v] if isinstance(v, list) else self._one(v, case, k)
        if self.kind == "pandas" and case.suite == "dataframe":
            import pandas as pd

            out["df"] = pd.DataFrame({k: v for k, v in d.items() if isinstance(v, np.ndarray)})
        return out

    def _one(self, x, case, key):
        if not isinstance(x, np.ndarray):
            return x
        half = case.dtype == "bf16" and x.dtype == np.float32
        if self.kind.startswith("torch"):
            t = self.torch.from_numpy(x).to(self.dev)
            return t.to(self.torch.bfloat16) if half else t
        if self.kind == "gpusync":
            if half:
                return self.gs.nn.to_device(self.gs.bf16.encode(x), self.dev)
            return self.gs.nn.to_device(x, self.dev)
        return x

    def sync(self):
        if self.kind.startswith("torch"):
            if self.dev.type == "mps":
                self.torch.mps.synchronize()
            elif self.dev.type == "cuda":
                self.torch.cuda.synchronize()
        elif self.kind == "gpusync":
            self.gs.sync(self.dev)

    def impls(self, case):
        """(label, method) of this library for a case."""
        if self.kind == "gpusync":
            return [(lbl, getattr(case, m)) for lbl, m in (("", "gpusync"), (" (kernel)", "gpusync_kernel"))
                    if hasattr(case, m)]
        m = {"numpy": "numpy", "pandas": "pandas"}.get(self.kind, "torch")
        return [("", getattr(case, m))] if hasattr(case, m) else []

    def to_numpy(self, r):
        if r is None:
            return None
        if self.kind.startswith("torch"):
            return r.detach().float().cpu().numpy()
        if self.kind == "gpusync":
            a = np.asarray(r)
            return self.gs.bf16.decode(a) if a.dtype == self.gs.bf16.np else a
        return np.asarray(r, dtype=np.float64) if not isinstance(r, np.ndarray) else r


def check(case, got, ref):
    if ref is None or getattr(case, "tol", None) is None:
        return "unchecked"
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if got.shape != ref.shape:
        return f"wrong shape {got.shape} vs {ref.shape}"
    if getattr(case, "exact", False):
        return "ok" if np.array_equal(got, ref) else "wrong"
    scale = max(float(np.abs(ref).max()), 1e-30)
    err = float(np.abs(got - ref).max()) / scale
    return "ok" if err <= case.tol * 10 else f"wrong (relative error {err:.1e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("backend")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--suites", default="")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    be = Backend(args.backend)
    be.setup()
    suites = set(filter(None, args.suites.split(",")))
    rows = []
    for case in CASES:
        if (suites and case.suite not in suites) or (args.only and args.only not in case.name):
            continue
        impls = be.impls(case)
        if not impls:
            continue
        for size in (case.quick if args.quick else case.sizes):
            rng = np.random.default_rng(0)
            data = case.data(size, rng)
            ref = None
            try:
                ref = case.ref(data)
            except Exception:  # noqa: BLE001  (a reference that needs a missing library)
                pass
            placed = be.place(data, case)
            amount, unit = case.work(size)
            for label, make in impls:
                row = {"suite": case.suite, "case": case.name, "size": case.label(size), "backend": be.name,
                       "impl": label.strip(" ()") or "default", "work": amount, "unit": unit}
                try:
                    fn = make(placed)
                    if fn is None:
                        continue
                    out = fn()
                    be.sync()
                    row["check"] = check(case, be.to_numpy(out), ref)
                    row["seconds"] = timed(fn, be.sync)
                except Exception as e:  # noqa: BLE001
                    row["error"] = f"{type(e).__name__}: {e}"[:300]
                    if os.environ.get("BENCH_DEBUG"):
                        traceback.print_exc()
                rows.append(row)
                print(json.dumps(row), file=sys.stderr, flush=True)
    print("RESULTS " + json.dumps(rows))


if __name__ == "__main__":
    main()
