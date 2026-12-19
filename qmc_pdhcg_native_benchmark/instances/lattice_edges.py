#!/usr/bin/env python3
"""Exact Python translation of author Lattice.jl edge generators (no Julia needed).

Mirrors, line for line:
  kagome(l,h)      -> Lattice.jl kagome
  shuriken(l,h)    -> Lattice.jl shuriken
  pyro_unit_4(lx)  -> Lattice.jl pyro_unit_4

Author code builds a dense 0/1 matrix A with 1-based indices and finally returns
A + A', so each undirected edge appears once after symmetrization.  Since Julia
uses assignment (A[i,j] = J), duplicate writes overwrite instead of summing; we
mirror that with a dict keyed by the unordered pair.

All returned vertex ids are 0-based, ready for gen_qmc_cbf.write_cbf().
"""
import argparse
import math
import os
import sys


def _add(store, a, b, w=1.0):
    if a == b:
        return
    key = (a, b) if a < b else (b, a)
    store[key] = w  # assignment semantics of Julia A[i,j] = J


def kagome(l, h, periodic=True):
    """Lattice.jl kagome(l,h): n=3*l*h.  Layout per cell: 0-1-2 triangle."""
    L, H, U = l, h, 3
    n = U * L * H
    store = {}

    def cc(i, j, k=0):
        return (U * (((j + H) % H) * L + ((i + L) % L)) + k) % n

    for i in range(L):
        for j in range(H):
            c = cc(i, j)
            _add(store, c, c + 1)
            _add(store, c + 1, c + 2)
            _add(store, c, c + 2)
            if i < L - 1 or periodic:
                _add(store, c + 1, cc(i + 1, j, 0))
            if j < H - 1 or periodic:
                _add(store, c + 2, cc(i, j + 1, 0))
            if (0 < i or periodic) and (j < H - 1 or periodic):
                _add(store, c + 2, cc(i - 1, j + 1, 1))
    edges = [(i, j, w) for (i, j), w in sorted(store.items())]
    return n, edges


def shuriken(l, h, periodic=True):
    """Lattice.jl shuriken(l,h): n=6*l*h.  6-site unit cell."""
    L, H, U = l, h, 6
    n = U * L * H
    store = {}

    def cc(i, j, k=0):
        return (U * (((j + H) % H) * L + ((i + L) % L)) + k) % n

    for i in range(L):
        for j in range(H):
            c = cc(i, j)
            _add(store, c, c + 1)
            _add(store, c + 1, c + 3)
            _add(store, c + 3, c + 5)
            _add(store, c + 5, c)
            _add(store, c + 1, c + 2)
            _add(store, c + 2, c + 3)
            _add(store, c + 3, c + 4)
            _add(store, c + 4, c + 5)
            if i < L - 1 or periodic:
                _add(store, c + 2, cc(i + 1, j))
                _add(store, c + 2, cc(i + 1, j, 5))
            if j < H - 1 or periodic:
                _add(store, c + 4, cc(i, j + 1))
                _add(store, c + 4, cc(i, j + 1, 1))
    edges = [(i, j, w) for (i, j), w in sorted(store.items())]
    return n, edges


def _ad_l(a, b, m):
    if m == 0:
        return tuple(a)
    return tuple((x + y) % m for x, y in zip(a, b))


def _get_ind(i, j, k, l, lx):
    """1-based index exactly as Lattice.jl get_ind."""
    return i * 4 * lx * lx + 4 * lx * j + 4 * k + l + 1


def pyro_unit_4(lx):
    """Lattice.jl pyro_unit_4(lx): n=4*lx^3, 12 edges per unit cell."""
    n = 4 * lx ** 3
    store = {}

    def add1(a, b):
        # Julia add_edge! is a set union -> dedup, no weight sum
        _add(store, a - 1, b - 1)

    for i in range(lx):
        for j in range(lx):
            for k in range(lx):
                cur0 = _get_ind(i, j, k, 0, lx)
                cur1 = _get_ind(i, j, k, 1, lx)
                cur2 = _get_ind(i, j, k, 2, lx)
                cur3 = _get_ind(i, j, k, 3, lx)

                v = _ad_l((i, j, k), (1, 0, 0), lx)
                add1(cur1, _get_ind(v[0], v[1], v[2], 0, lx))

                v = _ad_l((i, j, k), (0, 1, 0), lx)
                add1(cur2, _get_ind(v[0], v[1], v[2], 0, lx))

                v = _ad_l((i, j, k), (0, 0, 1), lx)
                add1(cur3, _get_ind(v[0], v[1], v[2], 0, lx))

                internal = [cur0, cur1, cur2, cur3]
                for q1 in internal:
                    for q2 in internal:
                        if q1 != q2:
                            add1(q1, q2)

                v = _ad_l((i, j, k), (0, -1, 1), lx)
                add1(cur2, _get_ind(v[0], v[1], v[2], 3, lx))

                v = _ad_l((i, j, k), (1, -1, 0), lx)
                add1(cur1, _get_ind(v[0], v[1], v[2], 3, lx))

                v = _ad_l((i, j, k), (1, 0, -1), lx)
                add1(_get_ind(v[0], v[1], v[2], 2, lx), cur1)

    edges = [(i, j, w) for (i, j), w in sorted(store.items())]
    return n, edges


def square(l, h):
    """Lattice.jl square(l,h) (kept for cross-checking against existing CBFs)."""
    L, H = l, h
    n = L * H
    store = {}

    def cc(i, j):
        return (((j + H) % H) * L + ((i + L) % L)) % n

    for i in range(L):
        for j in range(H):
            c = cc(i, j)
            _add(store, c, cc(i + 1, j))
            _add(store, c, cc(i, j + 1))
    edges = [(i, j, w) for (i, j), w in sorted(store.items())]
    return n, edges


def build(kind, l, h=None):
    if kind == "kagome":
        return kagome(l, h if h is not None else l)
    if kind == "shuriken":
        return shuriken(l, h if h is not None else l)
    if kind == "pyrochlore":
        return pyro_unit_4(l)
    if kind == "square":
        return square(l, h if h is not None else l)
    raise SystemExit(f"unknown lattice {kind}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["kagome", "shuriken", "pyrochlore", "square"])
    ap.add_argument("l", type=int)
    ap.add_argument("h", type=int, nargs="?", default=None)
    ap.add_argument("--out", default=None, help="optional edge CSV i,j,w")
    a = ap.parse_args()
    n, edges = build(a.kind, a.l, a.h)
    deg = [0] * n
    for i, j, _ in edges:
        deg[i] += 1
        deg[j] += 1
    print(f"{a.kind}({a.l}{',' + str(a.h) if a.h is not None else ''}): n={n} |E|={len(edges)} "
          f"nE={sum(w for _, _, w in edges):g} deg_min={min(deg)} deg_max={max(deg)} "
          f"sum_deg={sum(deg)} connected_vertices={sum(1 for d in deg if d)}")
    assert sum(deg) == 2 * len(edges)
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="") as f:
            f.write("i,j,w\n")
            for i, j, w in edges:
                f.write(f"{i},{j},{w:g}\n")
        print(f"wrote {a.out} ({os.path.getsize(a.out)} bytes)")


if __name__ == "__main__":
    main()
