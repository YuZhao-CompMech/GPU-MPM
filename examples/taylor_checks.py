"""How much the Taylor result depends on numerical choices, at one grid size.

    python examples/taylor_checks.py --cells 24 --out results/taylor/checks.json

Each line changes one thing: half the time step, a rebound check every 0.1 instead of 1 microsecond,
or a wall that is taken away at the rebound so that the bar flies free until 80 microseconds.
"""
import argparse
import json
from pathlib import Path

from taylor import CASES, run, wp

CHANGES = {"reference": {}, "half time step": dict(courant=0.15), "finer rebound check": dict(check=1e-7),
           "free flight to 80 us": dict(release=80e-6)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", type=int, default=24)
    p.add_argument("--precision", default="fp32")
    p.add_argument("--device")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    rows = []
    for case in ("linear", "jc"):
        for name, options in CHANGES.items():
            r = run(CASES[case], a.cells, a.device, a.precision, **options)[0]
            rows.append(dict(case=case, change=name, cells=a.cells, steps=r["steps"], end_time=r["end_time"],
                             **{k: r[k] for k in "LDW"}, error=float(r["error"])))
            print(*rows[-1].values(), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
