#!/usr/bin/env python3
"""Reference baselines with Clarabel (PSD + SOC supported).

Clarabel conic form:  min 1/2 x'Px + q'x  s.t.  Ax + s = b,  s in K.

PSD block convention (verified numerically, see probe_psd_scaling):
  For s in PSDTriangleConeT(n), the represented matrix is
      S_ii = s[idx(i,i)],   S_ij = s[idx(i,j)] / sqrt(2)   (i != j)
  so a matrix entry M_ij corresponds to svec coefficient
      mcoef(i,j) = 1 if i == j else 1/sqrt(2).

All SDP models below use A_PSD = -I on the PSD block, i.e. the slack s IS the
svec variable, so M_ij = x_ij * mcoef(i,j) exactly, and constraints are written
directly in terms of M entries.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from scipy import sparse

from qmc_model import QMCProblem, square_edges, er_edges

from clarabel import (DefaultSolver, DefaultSettings, NonnegativeConeT,
                      PSDTriangleConeT, SecondOrderConeT, ZeroConeT)


def _settings(overrides=None):
    st = DefaultSettings()
    st.verbose = False
    for k, v in (overrides or {}).items():
        if hasattr(st, k):
            setattr(st, k, v)
    return st


def _svec_idx(n):
    """Upper-triangular (i<=j) index into the svec vector."""
    idx = np.zeros((n, n), dtype=np.int64)
    t = 0
    for j in range(n):
        for i in range(j + 1):
            idx[i, j] = t
            idx[j, i] = t
            t += 1
    return idx


def mcoef(i, j):
    """svec coefficient representing matrix entry M_ij when slack s = svec var.

    Clarabel's PSDTriangleConeT vectorizes the lower triangle in column-major
    order without sqrt2 scaling of off-diagonals, i.e. it interprets the slack
    vector v as the plain matrix entries. Our slack is written as
    s = sqrt2 * M_off (and s = M_diag), so a matrix entry M_ij contributes
    mcoef(i,j) * s_ij with mcoef = 1/sqrt2 off-diagonal and 1 on the diagonal.
    """
    return 1.0 if i == j else 1.0 / math.sqrt(2.0)


def _check_clarabel_psd_scaling():
    """maximize t s.t. [[1,t],[t,1]] psd, slack = svec variable -> t_obs and obj."""
    n = 2
    idx = _svec_idx(n)
    nt = 3
    q = np.zeros(nt)
    q[idx[0, 1]] = -1.0
    A = sparse.csc_matrix(([1.0, 1.0], ([0, 1], [idx[0, 0], idx[1, 1]])), shape=(2, nt))
    b = np.ones(2)
    A2 = sparse.vstack([A, -sparse.eye(nt)]).tocsc()
    b2 = np.concatenate([b, np.zeros(nt)])
    cones = [ZeroConeT(2), PSDTriangleConeT(n)]
    sol = DefaultSolver(sparse.csc_matrix((nt, nt)), q, A2, b2, cones,
                        _settings()).solve()
    return sol.x[idx[0, 1]], sol.obj_val


def solve_clarabel(P, q, A, b, cones, settings=None):
    t0 = time.perf_counter()
    sol = DefaultSolver(P, q, A, b, cones, _settings(settings)).solve()
    return sol, time.perf_counter() - t0


# --------------------------------------------------------------------------
# builder helper
# --------------------------------------------------------------------------
class _Builder:
    def __init__(self, nv):
        self.nv = nv
        self.rows, self.cols, self.vals, self.b = [], [], [], []
        self.cones = []
        self.r = 0

    def add_row(self, terms, rhs):
        """terms: list of (col, val)."""
        for c, v in terms:
            self.rows.append(self.r)
            self.cols.append(c)
            self.vals.append(v)
        self.b.append(rhs)
        self.r += 1

    def add_rows_same(self, row_terms, rhs_list):
        for terms, rhs in zip(row_terms, rhs_list):
            self.add_row(terms, rhs)

    def new_cone(self, cone):
        self.cones.append(cone)

    def finalize(self, q):
        A = sparse.csc_matrix((self.vals, (self.rows, self.cols)),
                              shape=(self.r, self.nv))
        return sparse.csc_matrix((self.nv, self.nv)), q, A, np.array(self.b), self.cones


def _add_triple_soc_rows(B: _Builder, prob: QMCProblem, xcol, scale=1.0):
    """xcol(k) -> (col, coef) giving X_k = coef * x_col. Append SOC + s>=0 rows."""
    tri = prob.tri
    s3 = 1.0 / math.sqrt(3.0)
    for t in range(prob.ntrip):
        a, bb, cc = tri[t]
        ca, va = xcol(a); cb, vb = xcol(bb); cc_, vc = xcol(cc)
        # s = r0 = 1 - (Xa + Xb + Xc)/3 in Q3  (author QMC.jl:92)
        B.add_row([(ca, va / 3), (cb, vb / 3), (cc_, vc / 3)], 1.0)
        # s = r1 = (-Xa - Xb + 2 Xc)/3
        B.add_row([(ca, -va / 3), (cb, -vb / 3), (cc_, 2 * vc / 3)], 0.0)
        # s = r2 = (Xa - Xb)/sqrt3
        B.add_row([(ca, va * s3), (cb, -vb * s3)], 0.0)
        B.new_cone(SecondOrderConeT(3))
    for t in range(prob.ntrip):
        a, bb, cc = tri[t]
        ca, va = xcol(a); cb, vb = xcol(bb); cc_, vc = xcol(cc)
        B.add_row([(ca, -va), (cb, -vb), (cc_, -vc)], 0.0)
    B.new_cone(NonnegativeConeT(prob.ntrip))


def _add_box_rows(B: _Builder, prob: QMCProblem, xcol):
    for k in range(prob.m):
        c, v = xcol(k)
        B.add_row([(c, -v)], 1.0)
        B.add_row([(c, v)], 1.0)
    B.new_cone(NonnegativeConeT(2 * prob.m))


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
def build_pure_soc(prob: QMCProblem, norm="huber"):
    c, const = prob.obj(norm)
    B = _Builder(prob.m)
    xcol = lambda k: (k, 1.0)
    _add_triple_soc_rows(B, prob, xcol)
    _add_box_rows(B, prob, xcol)
    P, q, A, b, cones = B.finalize(c.copy())
    return P, q, A, b, cones, const


def _psd_block(B: _Builder, n, offset, idx):
    """Add the PSD cone rows for a block of svec variables at [offset, offset+nt)."""
    for j in range(n):
        for i in range(j + 1):
            B.rows.append(B.r + idx[i, j])
            B.cols.append(offset + idx[i, j])
            B.vals.append(-1.0)
    B.b.extend([0.0] * (n * (n + 1) // 2))
    B.r += n * (n + 1) // 2
    B.new_cone(PSDTriangleConeT(n))


def build_pauli_p1(prob: QMCProblem, norm="huber", with_soc=True):
    """SOC + compressed Pauli level-1: M = 4I - J + 2W >= 0, M_ii = 3, M_ij = 2X_ij-1."""
    c, const = prob.obj(norm)
    n = prob.n
    m = prob.m
    idx = _svec_idx(n)
    nt = n * (n + 1) // 2
    B = _Builder(m + nt)
    if with_soc:
        xcol = lambda k: (k, 1.0)
        _add_triple_soc_rows(B, prob, xcol)
        _add_box_rows(B, prob, xcol)
    # M_ii = 3
    for i in range(n):
        B.add_row([(m + idx[i, i], 1.0)], 3.0)
    # M_ij - 2 X_ij = -1  ,  M_ij = x * mcoef
    for (i, j), k in prob.pairs.items():
        B.add_row([(m + idx[i, j], mcoef(i, j)), (k, -2.0)], -1.0)
    B.new_cone(ZeroConeT(n + m))
    _psd_block(B, n, m, idx)
    q = np.zeros(m + nt)
    q[:m] = c
    P, q, A, b, cones = B.finalize(q)
    return P, q, A, b, cones, const


def build_l1_swap(prob: QMCProblem, norm="huber", with_soc=False):
    """Author l1_perm_program: P in S^{m+1}_+, P_00=1, P_ii=1, triangle rows.

    P_ij = svec * mcoef(i,j); X_k = P_0,k+1.
    Huber objective: - sum_E w (1 - X)/2  ->  q on P_0k = w/2, const -nE/2
    VarBench:         sum_E w (2X - 1)    ->  q = 2w,           const -nE
    """
    m = prob.m
    d = m + 1
    idx = _svec_idx(d)
    nt = d * (d + 1) // 2
    B = _Builder(nt)
    if with_soc:
        _add_triple_soc_rows(B, prob, lambda k: (idx[0, k + 1], mcoef(0, k + 1)))
        _add_box_rows(B, prob, lambda k: (idx[0, k + 1], mcoef(0, k + 1)))
    B.add_row([(idx[0, 0], 1.0)], 1.0)
    for i in range(1, d):
        B.add_row([(idx[i, i], 1.0)], 1.0)
    B.new_cone(ZeroConeT(d))
    tri_rows = prob.l1_triangle_rows()
    for (ri, rj, i1, i2, i3) in tri_rows:
        terms = [(idx[ri, rj], mcoef(ri, rj))]
        for k in (i1, i2, i3):
            terms.append((idx[0, k], -0.5 * mcoef(0, k)))
        B.add_row(terms, -0.5)
    B.new_cone(ZeroConeT(len(tri_rows)))
    _psd_block(B, d, 0, idx)
    q = np.zeros(nt)
    pairs = prob.pairs
    const = 0.0
    for (i, j), k in pairs.items():
        w = prob.w[k]
        if w == 0:
            continue
        if norm == "huber":
            q[idx[0, k + 1]] += w / 2.0 * mcoef(0, k + 1)
            const -= w / 2.0
        else:
            q[idx[0, k + 1]] += 2.0 * w * mcoef(0, k + 1)
            const -= w
    P, q, A, b, cones = B.finalize(q)
    return P, q, A, b, cones, const


def build_full_npa1(prob: QMCProblem, norm="huber", with_soc=False):
    """Full Pauli NPA-1 moment matrix over {1} U {(i,a)}, size N=3n+1.

    Objective (VarBench): sum_E w sum_a m_{ia,ja},  m_{ia,ja} = <v_i^a v_j^a>.
    Huber is 1/4 of that (with constants), handled by caller using huber_to_vb.
    """
    n = prob.n
    N = 3 * n + 1
    idx = _svec_idx(N)
    nt = N * (N + 1) // 2
    B = _Builder(nt)
    for i in range(N):
        B.add_row([(idx[i, i], 1.0)], 1.0)
    B.new_cone(ZeroConeT(N))
    _psd_block(B, N, 0, idx)

    def vid(i, a):
        return 1 + 3 * i + a

    # single-qubit Pauli squares: <X_i^2 + Y_i^2 + Z_i^2> = 3 for every qubit i
    for i in range(n):
        B.add_row([(idx[vid(i, a), vid(i, a)], 1.0) for a in range(3)], 3.0)
    B.new_cone(ZeroConeT(n))
    q = np.zeros(nt)

    for (i, j), k in prob.pairs.items():
        w = prob.w[k]
        if w == 0:
            continue
        for a in range(3):
            q[idx[vid(i, a), vid(j, a)]] += w * mcoef(vid(i, a), vid(j, a))
    P, q, A, b, cones = B.finalize(q)
    return P, q, A, b, cones, 0.0


# --------------------------------------------------------------------------
def build_pauli_p1_qp(prob: QMCProblem, c: np.ndarray, rho: float, Y: np.ndarray,
                      Lambda: np.ndarray | None = None, M0=None):
    """Inner ALM subproblem as a conic QP for Clarabel:

        min  q'X + rho/2 ||M0 + 2W(X) - Y||_F^2   s.t. box, triple SOC

    Hessian w.r.t. X is 8 rho I (since sum_{i!=j} M_ij^2 = 2 sum_{i<j} M_ij^2),
    q = c + 4 off(Lambda) + 4 rho off(M0 - Y).
    """
    n, m = prob.n, prob.m
    if M0 is None:
        M0 = 4.0 * np.eye(n) - np.ones((n, n))
    B = _Builder(m)
    xcol = lambda k: (k, 1.0)
    _add_triple_soc_rows(B, prob, xcol)
    _add_box_rows(B, prob, xcol)
    q = c.copy()
    if Lambda is not None:
        q = q + 4.0 * off_upper(prob, Lambda)
    q = q + 4.0 * rho * off_upper(prob, M0 - Y)
    P, q, A, b, cones = B.finalize(q)
    P = sparse.diags(np.full(m, 8.0 * rho)).tocsc()
    return P, q, A, b, cones


def off_upper(prob: QMCProblem, A: np.ndarray) -> np.ndarray:
    return A[prob.I_idx, prob.J_idx]


def solve_inner_qp(prob, c, rho, Y, Lambda=None, settings=None):
    P, q, A, b, cones = build_pauli_p1_qp(prob, c, rho, Y, Lambda)
    sol, t = solve_clarabel(P, q, A, b, cones, settings)
    return np.asarray(sol.x), float(sol.obj_val), t, str(sol.status)


def solve_soc_q(prob, q, settings=None):
    """Exact optimum of  min q'X  s.t. box & triple SOC  (base SOCP), Clarabel."""
    B = _Builder(prob.m)
    xcol = lambda k: (k, 1.0)
    _add_triple_soc_rows(B, prob, xcol)
    _add_box_rows(B, prob, xcol)
    P, qq, A, b, cones = B.finalize(np.asarray(q, dtype=float))
    sol, _ = solve_clarabel(P, qq, A, b, cones, settings)
    return float(sol.obj_val)


def run_case(prob, model, norm="huber", settings=None, save=None):
    t0 = time.perf_counter()
    if model == "soc":
        P, q, A, b, cones, const = build_pure_soc(prob, norm)
        nv = prob.m
    elif model == "p1":
        P, q, A, b, cones, const = build_pauli_p1(prob, norm)
        nv = prob.m + prob.n * (prob.n + 1) // 2
    elif model == "l1swap":
        P, q, A, b, cones, const = build_l1_swap(prob, norm)
        nv = (prob.m + 1) * (prob.m + 2) // 2
    elif model == "l1swap_soc":
        P, q, A, b, cones, const = build_l1_swap(prob, norm, with_soc=True)
        nv = (prob.m + 1) * (prob.m + 2) // 2
    elif model == "npa1":
        P, q, A, b, cones, const = build_full_npa1(prob, norm)
        nv = (3 * prob.n + 1) * (3 * prob.n + 2) // 2
    else:
        raise ValueError(model)
    build_t = time.perf_counter() - t0
    sol, solve_t = solve_clarabel(P, q, A, b, cones, settings)
    val = float(sol.obj_val) + const
    if norm == "huber":
        vb = prob.huber_to_vb(val)
    else:
        vb = val
    out = dict(instance=prob.name, n=prob.n, model=model, norm=norm,
               nvar=nv, nrows=int(A.shape[0]),
               status=str(sol.status), obj=val, obj_vb=vb,
               build_s=build_t, solve_s=solve_t,
               x=None)
    if nv <= 3000:
        out["x"] = np.asarray(sol.x).tolist()
    if save:
        os.makedirs(os.path.dirname(save), exist_ok=True)
        with open(save, "w") as f:
            json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    print("clarabel PSD scaling probe (offdiag, obj):", _check_clarabel_psd_scaling())
    n, edges = square_edges(4)
    prob = QMCProblem(n, edges, "square16")
    for model in ("soc", "p1", "l1swap", "l1swap_soc", "npa1"):
        out = run_case(prob, model)
        print("%-10s %-14s huber=%10.6f vb=%10.6f  t=%.2fs" %
              (model, out["status"], out["obj"], out["obj_vb"], out["solve_s"]))
    print("anchors VB: SOC -64, P1 -53.3333, L1SWAP -45.57")
