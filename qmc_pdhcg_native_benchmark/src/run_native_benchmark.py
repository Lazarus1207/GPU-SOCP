#!/usr/bin/env python3
"""Native PDHCG benchmark for QMC pure-SOC, Pauli level-1 and Level-1 SWAP.

Timing fields in every JSON row
--------------------------------
instance_s   : lattice / edge-list generation only (not solver)
build_s      : sparse matrix, objective and cone-spec construction (not solver)
solve_s      : PDHCG C/CUDA core RuntimeSec (pure computation time)
solve_wall_s : Python wall time around Model.optimize()
wall_s       : total wall time for this instance

Models are passed directly to pdhcg.Model as scalar sparse constraints plus
variable cone blocks. No CVXPY canonicalization is performed.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BUNDLE / "instances"))

import numpy as np
from scipy import sparse

try:
    from pdhcg import ConeSpec, ConeType, Model
except Exception as exc:
    raise SystemExit(
        "Cannot import native pdhcg.Model. Run server_setup.sh and use .venv/bin/python."
    ) from exc

from lattice_edges import build as build_lattice
from qmc_model import QMCProblem, er_edges

MODEL_NAMES = ("pure_soc", "pauli_p1", "l1swap")
ALL_INSTANCES = (
    "square16", "square36", "square64", "square100", "square196",
    "kagome192", "shuriken96", "pyrochlore256", "er20",
)
SQUARE_L = {16: 4, 36: 6, 64: 8, 100: 10, 196: 14}
VARBENCH_ANCHORS = {
    "pauli_p1": {16: -53.3333333, 36: -123.4306, 64: -220.1495, 100: -344.950, 196: -676.932},
    "l1swap": {16: -45.574147, 36: -99.76},
}
SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)


def instance_specs(inst: str):
    """Return (n, edges, kind, l, h). All instances are generated procedurally."""
    s = inst.strip()
    m = re.search(r"(\d+)$", s)
    if m is None:
        raise ValueError(f"cannot parse size from instance {inst}")
    n = int(m.group(1))
    low = s.lower()

    if low.startswith("square"):
        L = SQUARE_L.get(n)
        if L is None:
            raise ValueError(f"unsupported square instance {inst}")
        nn, edges = build_lattice("square", L, L)
        return nn, edges, "square", L, L
    if low.startswith("kagome"):
        L = int(round(math.sqrt(n / 3.0)))
        if 3 * L * L != n:
            raise ValueError(f"unsupported kagome instance {inst}")
        nn, edges = build_lattice("kagome", L, L)
        return nn, edges, "kagome", L, L
    if low.startswith("shuriken"):
        L = int(round(math.sqrt(n / 6.0)))
        if 6 * L * L != n:
            raise ValueError(f"unsupported shuriken instance {inst}")
        nn, edges = build_lattice("shuriken", L, L)
        return nn, edges, "shuriken", L, L
    if low.startswith("pyro"):
        L = int(round((n / 4.0) ** (1.0 / 3.0)))
        if 4 * L ** 3 != n:
            raise ValueError(f"unsupported pyrochlore instance {inst}")
        nn, edges = build_lattice("pyrochlore", L, None)
        return nn, edges, "pyrochlore", L, None
    if low.startswith("er"):
        parts = s[2:].split("_")
        en = int(re.match(r"\d+", parts[0]).group(0))
        p = 0.5
        seed = 0
        for part in parts[1:]:
            if part.startswith("p"):
                p = float(part[1:])
            elif part.startswith("seed"):
                seed = int(part[4:])
            elif part.startswith("s"):
                seed = int(part[1:])
        return en, er_edges(en, p, seed), "er", en, None
    raise ValueError(f"unknown instance {inst}")


def make_problem(inst: str):
    n, edges, kind, l, h = instance_specs(inst)
    return QMCProblem(n, edges, name=inst), kind, l, h


class COORows:
    """Fixed-size COO accumulator for scalar linear constraints."""

    def __init__(self, nrows: int, ncols: int, nnz: int):
        self.nrows = int(nrows)
        self.ncols = int(ncols)
        self.rows = np.empty(int(nnz), dtype=np.int32)
        self.cols = np.empty(int(nnz), dtype=np.int32)
        self.vals = np.empty(int(nnz), dtype=np.float64)
        self.lb = np.full(int(nrows), -np.inf, dtype=np.float64)
        self.ub = np.full(int(nrows), np.inf, dtype=np.float64)
        self.k = 0

    def put(self, row: int, terms, rhs: float, equality: bool):
        for col, val in terms:
            if self.k >= self.rows.size:
                raise RuntimeError(f"COO overflow at row {row}: expected {self.rows.size} nnz")
            self.rows[self.k] = row
            self.cols[self.k] = col
            self.vals[self.k] = val
            self.k += 1
        self.lb[row] = rhs
        if equality:
            self.ub[row] = rhs

    def eq(self, row: int, terms, rhs: float):
        self.put(row, terms, rhs, True)

    def le(self, row: int, terms, rhs: float):
        self.put(row, terms, rhs, False)

    def matrix(self):
        A = sparse.coo_matrix(
            (self.vals[:self.k], (self.rows[:self.k], self.cols[:self.k])),
            shape=(self.nrows, self.ncols),
        ).tocsr()
        A.indptr = A.indptr.astype(np.int32, copy=False)
        A.indices = A.indices.astype(np.int32, copy=False)
        A.sort_indices()
        return A


def svec_index(n: int):
    """Lower-triangular column-major svec index."""
    idx = np.zeros((n, n), dtype=np.int64)
    t = 0
    for j in range(n):
        for i in range(j + 1):
            idx[i, j] = t
            idx[j, i] = t
            t += 1
    return idx


def mcoef(i: int, j: int) -> float:
    return 1.0 if i == j else 1.0 / SQRT2


def build_soc_model(prob: QMCProblem, with_psd: bool):
    """Build pure SOC or Pauli level-1 as scalar rows plus native cones."""
    n, m, T = prob.n, prob.m, prob.ntrip
    s = n * (n + 1) // 2
    psd_off = m + 3 * T
    nvars = m + 3 * T + (s if with_psd else 0)
    nrows = 4 * T + 2 * m + ((n + m) if with_psd else 0)
    nnz = 14 * T + 2 * m + ((n + 2 * m) if with_psd else 0)
    B = COORows(nrows, nvars, nnz)
    tri = prob.tri
    one3 = 1.0 / 3.0
    two3 = 2.0 / 3.0
    inv_s3 = 1.0 / SQRT3

    row = 0
    for t in range(T):
        a, b, c = int(tri[t, 0]), int(tri[t, 1]), int(tri[t, 2])
        r = m + 3 * t  # native SOC order [r1, r2, r0]
        B.eq(row, [(r, 1.0), (a, one3), (b, one3), (c, -two3)], 0.0); row += 1
        B.eq(row, [(r + 1, 1.0), (a, -inv_s3), (b, inv_s3)], 0.0); row += 1
        B.eq(row, [(r + 2, 1.0), (a, one3), (b, one3), (c, one3)], 1.0); row += 1
        B.le(row, [(a, -1.0), (b, -1.0), (c, -1.0)], 0.0); row += 1

    for k in range(m):
        B.le(row, [(k, -1.0)], 1.0); row += 1
        B.le(row, [(k, 1.0)], 1.0); row += 1

    if with_psd:
        idx = svec_index(n)
        for i in range(n):
            B.eq(row, [(psd_off + int(idx[i, i]), 1.0)], 3.0); row += 1
        for (i, j), k in prob.pairs.items():
            # svec offdiag s_ij = sqrt(2) * M_ij, and M_ij = 2 X_ij - 1.
            B.eq(row, [(psd_off + int(idx[i, j]), 1.0), (k, -2.0 * SQRT2)], -SQRT2)
            row += 1

    if row != nrows or B.k != nnz:
        raise RuntimeError(f"soc builder row/nnz mismatch: {row}/{nrows}, {B.k}/{nnz}")

    c = np.zeros(nvars, dtype=np.float64)
    for k, w in enumerate(prob.w):
        if w:
            c[k] += 0.5 * w
    const = -0.5 * prob.nE

    types = [int(ConeType.SOC)] * T
    starts = [m + 3 * t for t in range(T)]
    dims = [1] * T
    if with_psd:
        types.append(int(ConeType.PSD))
        starts.append(psd_off)
        dims.append(n)
    cones = ConeSpec(np.asarray(types, np.int32), np.asarray(starts, np.int32),
                     np.asarray(dims, np.int32))
    return B.matrix(), c, B.lb, B.ub, cones, const, psd_off


def build_l1swap_model(prob: QMCProblem):
    """Build Level-1 SWAP with one PSD variable-cone block."""
    m, T = prob.m, prob.ntrip
    d = m + 1
    s = d * (d + 1) // 2
    nrows = d + 3 * T
    nnz = d + 12 * T
    B = COORows(nrows, s, nnz)
    idx = svec_index(d)

    row = 0
    for i in range(d):
        B.eq(row, [(int(idx[i, i]), 1.0)], 1.0)
        row += 1
    for ri, rj, i1, i2, i3 in prob.l1_triangle_rows():
        terms = [(int(idx[ri, rj]), mcoef(ri, rj))]
        for k in (i1, i2, i3):
            terms.append((int(idx[0, k]), -0.5 * mcoef(0, k)))
        B.eq(row, terms, -0.5)
        row += 1

    if row != nrows or B.k != nnz:
        raise RuntimeError(f"swap builder row/nnz mismatch: {row}/{nrows}, {B.k}/{nnz}")

    c = np.zeros(s, dtype=np.float64)
    pairs = prob.pairs
    for (i, j), k in pairs.items():
        w = prob.w[k]
        if w:
            c[int(idx[0, k + 1])] += 2.0 * w * mcoef(0, k + 1)
    const = -prob.nE
    cones = ConeSpec(np.asarray([int(ConeType.PSD)], np.int32),
                     np.asarray([0], np.int32), np.asarray([d], np.int32))
    return B.matrix(), c, B.lb, B.ub, cones, const, idx


def make_native_model(model_type: str, prob: QMCProblem, eps: float,
                      time_limit: float, iteration_limit: int, verbose: bool):
    if model_type == "pure_soc":
        A, c, lb, ub, cones, const, extra = build_soc_model(prob, False)
    elif model_type == "pauli_p1":
        A, c, lb, ub, cones, const, extra = build_soc_model(prob, True)
    elif model_type == "l1swap":
        A, c, lb, ub, cones, const, extra = build_l1swap_model(prob)
    else:
        raise ValueError(f"unknown model {model_type}")

    model = Model(
        objective_vector=c,
        constraint_matrix=A,
        constraint_lower_bound=lb,
        constraint_upper_bound=ub,
        variable_cones=cones,
        objective_constant=float(const),
    )
    model.setParams(
        TimeLimit=float(time_limit),
        IterationLimit=int(iteration_limit if iteration_limit > 0 else 2**31 - 1),
        OptimalityTol=float(eps),
        FeasibilityTol=float(eps),
        LogLevel=int(verbose),
    )
    return model, extra


def solution_summary(model, model_type: str, prob: QMCProblem, extra):
    x = np.asarray(model.X) if model.X is not None else None
    out = {}
    if x is None:
        return out

    if model_type == "l1swap":
        idx = extra
        X = np.array([x[int(idx[0, k + 1])] / SQRT2 for k in range(prob.m)])
    else:
        X = x[:prob.m]

    huber = -0.5 * prob.nE + 0.5 * float(np.dot(prob.w, X))
    varbench = -prob.nE + 2.0 * float(np.dot(prob.w, X))
    out["objective_huber"] = huber
    out["objective_varbench"] = varbench
    out["objective_native"] = float(model.ObjVal) if model.ObjVal is not None else None
    anchor = VARBENCH_ANCHORS.get(model_type, {}).get(prob.n)
    if anchor is not None:
        out["anchor_varbench"] = anchor
        out["objective_error"] = varbench - anchor

    out["box_min"] = float(X.min()) if X.size else None
    out["box_max"] = float(X.max()) if X.size else None
    out["box_violation"] = float(max(0.0, -X.min() - 1.0, X.max() - 1.0)) if X.size else None
    if prob.ntrip:
        out["soc_violation_max"] = float(np.max(prob.triple_soc_violation(X)))
    return out


def solve_one(model_type: str, inst: str, eps: float, device: str, time_limit: float,
              iteration_limit: int, verbose: bool = False) -> dict:
    t0 = time.perf_counter()
    prob, kind, l, h = make_problem(inst)
    instance_s = time.perf_counter() - t0

    model = None
    error = None
    solve_s = 0.0
    solve_wall_s = 0.0
    build_s = 0.0
    extra = None
    t_build = time.perf_counter()
    try:
        model, extra = make_native_model(model_type, prob, eps, time_limit,
                                         iteration_limit, verbose)
        build_s = time.perf_counter() - t_build
        t_solve = time.perf_counter()
        model.optimize(device=device)
        solve_wall_s = time.perf_counter() - t_solve
        solve_s = float(model.Runtime or 0.0)
    except Exception as exc:
        build_s = time.perf_counter() - t_build
        error = f"{type(exc).__name__}: {exc}"

    wall_s = time.perf_counter() - t0
    row = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "model": model_type,
        "instance": inst,
        "lattice": kind,
        "lattice_param": [l, h],
        "n": prob.n,
        "m": prob.m,
        "ntrip": prob.ntrip,
        "nE": prob.nE,
        "instance_s": instance_s,
        "build_s": build_s,
        "solve_s": solve_s,
        "solve_wall_s": solve_wall_s,
        "wall_s": wall_s,
        "status": model.Status if model is not None else None,
        "status_code": int(model.StatusCode) if model is not None and model.StatusCode is not None else None,
        "iterations": int(model.IterCount or 0) if model is not None else 0,
        "rel_gap": float(model.RelGap) if model is not None and model.RelGap is not None else None,
        "rel_primal_res": float(model.RelPrimalResidual) if model is not None and model.RelPrimalResidual is not None else None,
        "rel_dual_res": float(model.RelDualResidual) if model is not None and model.RelDualResidual is not None else None,
        "eps": eps,
        "time_limit": time_limit,
        "device": device,
        "python": platform.python_version(),
        "error": error,
    }
    if model is not None:
        row.update(solution_summary(model, model_type, prob, extra))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODEL_NAMES))
    ap.add_argument("--instances", default=",".join(ALL_INSTANCES))
    ap.add_argument("--eps", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--iteration-limit", type=int, default=0)
    ap.add_argument("--outdir", default=str(BUNDLE / "results"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    models = [s.strip() for s in args.models.split(",") if s.strip()]
    instances = [s.strip() for s in args.instances.split(",") if s.strip()]
    bad = [m for m in models if m not in MODEL_NAMES]
    if bad:
        raise SystemExit(f"unknown model(s): {bad}; choose from {','.join(MODEL_NAMES)}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = f"_{args.tag}" if args.tag else ""
    rows = []

    for model_type in models:
        for inst in instances:
            print(f"[RUN] {model_type} {inst} eps={args.eps:g} tl={args.time_limit:g} "
                  f"device={args.device}", flush=True)
            row = solve_one(model_type, inst, args.eps, args.device, args.time_limit,
                            args.iteration_limit, args.verbose)
            rows.append(row)
            print(json.dumps({k: (round(v, 7) if isinstance(v, float) else v)
                              for k, v in row.items()}, ensure_ascii=False), flush=True)
            with open(outdir / f"native_{model_type}_{inst}_{stamp}{tag}.json", "w",
                      encoding="utf-8") as f:
                json.dump(row, f, indent=2, ensure_ascii=False)
    summary = outdir / f"native_summary_{stamp}{tag}.json"
    with open(summary, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"[DONE] {summary}", flush=True)


if __name__ == "__main__":
    main()
