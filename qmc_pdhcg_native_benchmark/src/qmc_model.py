#!/usr/bin/env python3
"""QMC model layer: lattices, normalizations, SOC triples, Pauli level-1 M(X),
Level-1 SWAP-SDP index maps, 3x3 determinant cuts.

Normalizations (author QMC.jl:244-247, QMC_to_varbench:298-302)
----------------------------------------------------------------
Huber (VarBench_norm=false):  H_h = -(nE - sum_E w X)/2 = (sum_E w X - nE)/2
VarBench (VarBench_norm=true): H_vb = 2*sum_E w X - nE
Relation: H_vb = 4*(H_h + nE/4)          (QMC_to_varbench)

Objective linear forms we minimize:
  Huber:   c_ij = w_ij/2   (+ constant -nE/2)
  VarBench: c_ij = 2*w_ij  (+ constant -nE)

Anchors from paper Table 1 (VarBench normalization, square torus LxL):
  n=16 : SOC -64     P1 -53.3333   L1SWAP -45.57
  n=36 : SOC -144    P1 -123.4306  L1SWAP -99.76
  n=64 : SOC -256    P1 -220.1495
  n=100: SOC -400    P1 -344.950
  n=196: SOC -784    P1 -676.932
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------
# Lattices (translated from author Lattice.jl)
# --------------------------------------------------------------------------
def square_edges(L: int, H: int | None = None, J: float = 1.0) -> tuple[int, list]:
    """Periodic square torus L x H, 0-based vertices. Mirrors Lattice.jl square()."""
    H = L if H is None else H
    n = L * H
    seen: dict[tuple[int, int], float] = {}

    def cc(i, j):
        return (j % H) * L + (i % L)

    for i in range(L):
        for j in range(H):
            c = cc(i, j)
            for a, b in ((c, cc(i + 1, j)), (c, cc(i, j + 1))):
                k = (min(a, b), max(a, b))
                seen[k] = seen.get(k, 0.0) + J
    edges = [(i, j, w) for (i, j), w in sorted(seen.items())]
    return n, edges


def er_edges(n: int, p: float, seed: int = 0) -> list:
    """Erdos-Renyi G(n,p), mirrors Lattice.jl erdos_renyi."""
    rng = np.random.default_rng(seed)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() <= p:
                edges.append((i, j, 1.0))
    return edges


# --------------------------------------------------------------------------
# Problem container
# --------------------------------------------------------------------------
def pair_index(n: int):
    """Return dict (i,j) i<j -> 0-based index in row-major upper triangle."""
    idx = {}
    t = 0
    for i in range(n):
        for j in range(i + 1, n):
            idx[(i, j)] = t
            t += 1
    return idx


@dataclass
class QMCProblem:
    n: int
    edges: list                       # [(i,j,w)] 0-based i<j
    name: str = "qmc"

    def __post_init__(self):
        self.pairs = pair_index(self.n)
        self.m = self.n * (self.n - 1) // 2
        self.nE = float(sum(w for _, _, w in self.edges))
        self.w = np.zeros(self.m)
        for i, j, w in self.edges:
            self.w[self.pairs[(min(i, j), max(i, j))]] += w
        ordered = sorted(self.pairs, key=self.pairs.get)
        self.I_idx = np.array([p[0] for p in ordered], dtype=np.int64)
        self.J_idx = np.array([p[1] for p in ordered], dtype=np.int64)
        tri = []
        for i in range(self.n):
            for j in range(i + 1, self.n):
                for k in range(j + 1, self.n):
                    tri.append((self.pairs[(i, j)], self.pairs[(i, k)], self.pairs[(j, k)]))
        self.tri = np.array(tri, dtype=np.int64) if tri else np.zeros((0, 3), dtype=np.int64)
        self.ntrip = len(tri)

    # ---------------- objectives ----------------
    def obj_huber(self):
        return self.w / 2.0, -self.nE / 2.0

    def obj_varbench(self):
        return 2.0 * self.w, -self.nE

    def obj(self, norm: str = "huber"):
        return self.obj_huber() if norm == "huber" else self.obj_varbench()

    def huber_to_vb(self, val: float) -> float:
        return 4.0 * (val + self.nE / 4.0)

    def vb_to_huber(self, val: float) -> float:
        return val / 4.0 - self.nE / 4.0

    # ---------------- Pauli level-1 ----------------
    def W_of_X(self, X: np.ndarray) -> np.ndarray:
        W = np.zeros((self.n, self.n))
        W[self.I_idx, self.J_idx] = X
        return W + W.T

    def M_of_X(self, X: np.ndarray) -> np.ndarray:
        """M = 4I - J + 2W  (M_ii = 3, M_ij = 2X_ij - 1)."""
        return 4.0 * np.eye(self.n) - np.ones((self.n, self.n)) + 2.0 * self.W_of_X(X)

    def M0(self) -> np.ndarray:
        return 4.0 * np.eye(self.n) - np.ones((self.n, self.n))

    # ---------------- Level-1 SWAP-SDP (author l1_perm_program) ----------------
    def l1_edges(self):
        return [(i, j) for i in range(self.n) for j in range(i + 1, self.n)]

    def l1_triangle_rows(self):
        """Rows P[i,j] = (P[0,ind1]+P[0,ind2]+P[0,ind3]-1)/2 for edge pairs sharing one vertex.

        0-based indices into the (m+1)x(m+1) matrix P; index 0 is identity.
        Returns list of (row_i, row_j, i1, i2, i3).
        """
        el = self.l1_edges()
        pos = {e: k + 1 for k, e in enumerate(el)}
        rows = []
        for a in range(len(el)):
            e1 = el[a]
            for b in range(a + 1, len(el)):
                e2 = el[b]
                if (e1[0] in e2) ^ (e1[1] in e2):
                    inds = sorted(set(e1) | set(e2))
                    rows.append((a + 1, b + 1, pos[(inds[0], inds[1])],
                                 pos[(inds[1], inds[2])], pos[(inds[0], inds[2])]))
        return rows

    # ---------------- 3x3 determinant cuts ----------------
    def det3_values(self, X: np.ndarray) -> np.ndarray:
        """det of 3x3 principal minors M[{i,j,k}]: 1 + 2uvw/27 - (u^2+v^2+w^2)/9."""
        a = X[self.tri[:, 0]]
        b = X[self.tri[:, 1]]
        c = X[self.tri[:, 2]]
        u, v, w = 2 * a - 1, 2 * b - 1, 2 * c - 1
        return 1.0 + 2.0 * u * v * w / 27.0 - (u * u + v * v + w * w) / 9.0

    def triple_soc_violation(self, X: np.ndarray) -> np.ndarray:
        a = X[self.tri[:, 0]]
        b = X[self.tri[:, 1]]
        c = X[self.tri[:, 2]]
        r0 = (3 - a - b - c) / 3.0
        r1 = (-a - b + 2 * c) / 3.0
        r2 = (a - b) / math.sqrt(3.0)
        return np.sqrt(r1 * r1 + r2 * r2) - r0


ANCHORS_VB = {
    16: (-64.0, -53.3333, -45.57),
    36: (-144.0, -123.4306, -99.76),
    64: (-256.0, -220.1495, None),
    100: (-400.0, -344.950, None),
    196: (-784.0, -676.932, None),
}


if __name__ == "__main__":
    for n in (16, 36, 64, 100, 196):
        L = int(round(math.sqrt(n)))
        nn, edges = square_edges(L)
        P = QMCProblem(nn, edges, name=f"square{n}")
        print(P.name, "n=", P.n, "edges=", len(edges), "nE=", P.nE,
              "triples=", P.ntrip, "m=", P.m)
