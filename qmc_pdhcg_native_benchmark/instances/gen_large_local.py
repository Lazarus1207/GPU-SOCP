#!/usr/bin/env python3
"""Generate large QMC pure-SOC CBF locally from the author-lattice translation.

Reuses the verified write_cbf() from scripts/gen_qmc_cbf.py (no duplicate model code)
and the exact Lattice.jl translation in scripts/lattice_edges.py.

Usage (from `Quantum Max-Cut SOCP`):
  python scripts/gen_large_local.py kagome 8 8
  python scripts/gen_large_local.py shuriken 4 4
  python scripts/gen_large_local.py pyrochlore 4
  python scripts/gen_large_local.py square 14 14 --out instances/large/qmc_square196.cbf
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_qmc_cbf as G  # noqa: E402
import lattice_edges as LE  # noqa: E402

DEFAULT_OUT = {
    ("kagome", 8, 8): "qmc_kagome192.cbf",
    ("shuriken", 4, 4): "qmc_shuriken96.cbf",
    ("pyrochlore", 4, None): "qmc_pyrochlore256.cbf",
    ("square", 14, 14): "qmc_square196.cbf",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["kagome", "shuriken", "pyrochlore", "square"])
    ap.add_argument("l", type=int)
    ap.add_argument("h", type=int, nargs="?", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    n, edges = LE.build(a.kind, a.l, a.h)
    tag = f"{a.kind}{n}"
    out = a.out or os.path.join("instances", "large", DEFAULT_OUT[(a.kind, a.l, a.h if a.kind in ("kagome", "shuriken", "square") else None)])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"lattice {tag}: n={n} |E|={len(edges)} deg_check sum={sum(1 for _ in edges) * 2}", flush=True)
    t0 = time.perf_counter()
    G.write_cbf(out, n, edges)
    print(f"generation wall {time.perf_counter() - t0:.1f}s size={os.path.getsize(out)} bytes -> {out}", flush=True)


if __name__ == "__main__":
    main()
