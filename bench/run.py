"""Runs the benchmark for every library available here, each in its own process, then writes the report.

    .venv/bin/python bench/run.py                 # everything (a few minutes)
    .venv/bin/python bench/run.py --quick         # small sizes (smoke test)
    .venv/bin/python bench/run.py --suites matmul,training --backends torch:mps,gpusync:metal:0
    .venv/bin/python bench/run.py --interpreter   # also gpusync's CPU interpreter (cpu:0: very slow)

Results: bench/results/<machine>/results.json, REPORT.md and one chart per suite.
"""

import argparse
import datetime
import json
import os
import platform
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def machine():
    """Hardware description (no user or host name)."""
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                 text=True).stdout.strip() or cpu
        except OSError:
            pass
    return cpu


def available_backends(interpreter):
    out = ["numpy"]
    for mod, name in (("pandas", "pandas"),):
        try:
            __import__(mod)
            out.append(name)
        except ImportError:
            pass
    try:
        import torch

        out.append("torch:cpu")
        if torch.backends.mps.is_available():
            out.append("torch:mps")
        if torch.cuda.is_available():
            out.append("torch:cuda")
    except ImportError:
        pass
    import gpusync as gs

    for d in gs.devices():
        if d.backend != "cpu" or interpreter:
            out.append(f"gpusync:{d.id}")
    return out


def versions():
    v = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "torch", "gpusync"):
        try:
            v[mod] = __import__(mod).__version__
        except ImportError:
            pass
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--suites", default="")
    ap.add_argument("--backends", default="")
    ap.add_argument("--interpreter", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    backends = args.backends.split(",") if args.backends else available_backends(args.interpreter)
    cpu = machine()
    import gpusync as gs

    gpus = sorted({d.name for d in gs.devices() if d.backend != "cpu"})
    slug = re.sub(r"[^a-z0-9]+", "-", cpu.lower()).strip("-") + ("-quick" if args.quick else "")
    out_dir = args.out or os.path.join(HERE, "results", slug)
    os.makedirs(out_dir, exist_ok=True)
    rows, failures = [], {}
    for be in backends:
        cmd = [sys.executable, os.path.join(HERE, "worker.py"), be]
        if args.quick:
            cmd.append("--quick")
        if args.suites:
            cmd += ["--suites", args.suites]
        print(f"── {be}", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        line = next((l for l in r.stdout.splitlines() if l.startswith("RESULTS ")), None)
        if line is None:
            failures[be] = (r.stderr or r.stdout).strip()[-800:]
            print(f"   failed: {failures[be][-300:]}")
            continue
        got = json.loads(line[8:])
        rows += got
        for row in got:
            t = f"{row['seconds'] * 1e3:9.3f} ms" if "seconds" in row else f"ERROR {row.get('error', '')[:60]}"
            print(f"   {row['case'][:44]:44} {row['size']:>26} {row['impl']:>8}  {t}  {row.get('check', '')}")
    meta = {"cpu": cpu, "gpus": gpus, "date": datetime.date.today().isoformat(), "quick": args.quick,
            "versions": versions(), "backends": backends, "failures": failures}
    path = os.path.join(out_dir, "results.json")
    with open(path, "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1)
    from report import write_report

    write_report(path)
    print(f"→ {os.path.relpath(out_dir)}/REPORT.md")


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
