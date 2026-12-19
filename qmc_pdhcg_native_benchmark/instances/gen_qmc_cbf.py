#!/usr/bin/env python3
"""Generate QMC pure-SOC relaxation instances in CBF (v1) for PDHCG.

Model (Huber et al. arXiv:2411.04120, base SOCP; author QMC.jl lines 77-98):
  Variables: X_ij for unordered pairs i<j, bounded in [-1,1].
  For each triple (i,j,k), i<j<k:
    rp = (Xij+Xjk+Xik)/3 ; r0 = (3-Xij-Xjk-Xik)/3
    r1 = (2*Xjk - Xik - Xij)/3 ; r2 = (Xij-Xik)/sqrt(3)
    0<=rp<=1, 0<=r0<=1, rp+r0==1   (rp+r0==1 & bounds are equivalent to 0<=sum<=3)
    (r0,r1,r2) in SecondOrderCone  i.e. ||(r1,r2)||_2 <= r0
  Objective (Huber normalization): min -(nE - sum_E w_ij X_ij)/2
    i.e. c_ij = +w_ij/2 for edges, 0 else; constant -nE/2 dropped by CBF OBJ sense
    (recover E0 = obj - nE/2). VarBench norm: E_vb = 2*sum_E w X - nE.

CBF encoding used here (verified against local cbf_parser.c sections:
 VER/OBJSENSE/VAR/CON/OBJACOORD/OBJBCOORD/ACOORD/BCOORD; and a CBLIB sample):
  VAR contains only X (numvar=C(n,2)); dual slack y is implicit (parser: Ax-y=-b, y in K_con).
  CON: one block per triple: Q 3  (first component r0 must be >= norm of rest)
       plus linear equality rows for rp+r0==1 handled via extra L= rows?  -- see note below.
  IMPORTANT: rp+r0==1 is an identity in X (rp+r0 = (sum + 3-sum)/3 = 1 identically),
  so it needs NO row. Bounds 0<=rp<=1 <=> 0<=Xij+Xjk+Xik<=3 <=> 0<=r0<=1:
  r0<=1 is implied by SOC (r0>=||.||>=0 gives r0>=0; r0<=1 needs one linear row per triple):
  Xij+Xjk+Xik >= 0  (i.e. -sum <= 0). We emit these as L- rows in CON (single block F ...).
  CBF CON blocks: we use:  [L- block: C(n,3) rows] then [Q blocks: C(n,3) blocks of size 3].
  ACOORD rows 0..C(n,3)-1 : -Xij-Xjk-Xik <= 0   (value -1 each)
  ACOORD rows for SOC block t (base = C(n,3)+3t): r0 row coeffs, r1 row, r2 row; BCOORD = 0 except r0 const 1 (3/3).
    r0 = 1 - (Xij+Xjk+Xik)/3  -> const 1, coeffs -1/3
    r1 = (-Xij + 2 Xjk - Xik)/3
    r2 = ( Xij - Xik)/sqrt(3)   [author: (X[i,j]-X[i,k])/sqrt(3) with i<j<k ordering]
  OBJACOORD: c for edge vars = w_ij/2 (only edges nonzero).
Usage:
  python gen_qmc_cbf.py --lattice square --n 64 --out ../instances/small/qmc_square64.cbf
  python gen_qmc_cbf.py --lattice kagome|pyrochlore|shastry|er --n 100 --p 0.1 --seed 0 ...
Binary index of pair (i,j), i<j (0-based): idx = i*n - i*(i+1)//2 + (j-i-1)  [row-major upper triangle]
"""
import argparse, math, random, sys
from itertools import combinations

def pair_idx(i, j, n):
    if i > j: i, j = j, i
    return i*n - i*(i+1)//2 + (j - i - 1)

def lattice_edges(kind, n, p=None, seed=0):
    """Return edge list [(i,j,w)] 0-based, undirected. Mirrors author Lattice.jl where feasible."""
    E = []
    if kind == "square":
        L = int(round(math.sqrt(n)))
        assert L*L == n, "square needs n=L^2 (use --param LxH via n and shape below)"
        def cc(i, j): return (j % L)*L + (i % L)
        for i in range(L):
            for j in range(L):
                E.append((cc(i,j), cc(i+1,j), 1.0)); E.append((cc(i,j), cc(i,j+1), 1.0))
    elif kind == "square_rect":
        raise SystemExit("use --shape L H with --lattice square_rect")
    elif kind == "er":
        rng = random.Random(seed)
        for i in range(n):
            for j in range(i+1, n):
                if rng.random() <= p: E.append((i, j, 1.0))
    elif kind in ("kagome","pyrochlore","shastry"):
        raise SystemExit(f"{kind}: import adjacency from author Lattice.jl export (see README in docs/) - generator stub")
    else:
        raise SystemExit(f"unknown lattice {kind}")
    # dedup (periodic small lattices may double-add)
    seen = {}
    for i,j,w in E:
        k = (min(i,j), max(i,j)); seen[k] = seen.get(k,0)+w
    return [(i,j,w) for (i,j),w in sorted(seen.items())]

def square_rect_edges(L, H, J=1.0):
    def cc(i,j): return (j % H)*L + (i % L)
    seen={}
    for i in range(L):
        for j in range(H):
            for a,b in [(cc(i,j),cc(i+1,j)),(cc(i,j),cc(i,j+1))]:
                k=(min(a,b),max(a,b)); seen[k]=seen.get(k,0)+J
    return [(i,j,w) for (i,j),w in sorted(seen.items())], L*H

def write_cbf(path, n, edges):
    nvar = n*(n-1)//2
    triples = list(combinations(range(n),3))
    ntrip = len(triples)
    nE = sum(w for _,_,w in edges)
    # CON rows: [2*nvar bound rows + ntrip sum>=0 rows (L-)] + [3*ntrip SOC rows]
    # Local parser rejects ENDATA keyword -> omit it (EOF-terminated, as CBLIB samples).
    ncon = 2*nvar + ntrip + 3*ntrip
    acoord = []  # (row, col, val)
    bcoord = []  # (row, val)
    # CBF convention Ax+b in K (cbf_parser.c:339,1101); L- = z<=0.
    # bounds -1<=X<=1 as L- rows: X-1<=0 (b=-1), -X-1<=0 (b=-1)
    for v in range(nvar):
        acoord.append((v, v, 1.0)); bcoord.append((v, -1.0))
        acoord.append((nvar+v, v, -1.0)); bcoord.append((nvar+v, -1.0))
    off_lin = 2*nvar
    for t,(i,j,k) in enumerate(triples):
        a,b,c = pair_idx(i,j,n), pair_idx(i,k,n), pair_idx(j,k,n)  # Xij, Xik, Xjk
        for col in (a,b,c): acoord.append((off_lin+t,col,-1.0))
        base = off_lin + ntrip + 3*t
        # r0 row
        bcoord.append((base, 1.0))
        for col in (a,b,c): acoord.append((base,col,-1.0/3.0))
        # r1 = (-Xij - Xik + 2 Xjk)/3
        acoord += [(base+1,a,-1.0/3.0),(base+1,b,-1.0/3.0),(base+1,c,2.0/3.0)]
        # r2 = (Xij - Xik)/sqrt(3)
        s = 1.0/math.sqrt(3.0)
        acoord += [(base+2,a,s),(base+2,b,-s)]
    obj = {}
    for i,j,w in edges: obj[pair_idx(i,j,n)] = w/2.0
    with open(path,"w") as f:
        f.write("VER\n1\n\nOBJSENSE\nMIN\n\n")
        f.write(f"VAR\n{nvar} 1\nF {nvar}\n\n")
        f.write(f"CON\n{ncon} {1+ntrip}\n")
        f.write(f"L- {2*nvar+ntrip}\n")
        for _ in range(ntrip): f.write("Q 3\n")
        f.write("\n")
        f.write(f"OBJACOORD\n{len(obj)}\n")
        for col in sorted(obj): f.write(f"{col} {obj[col]:.17g}\n")
        f.write("\n")
        f.write(f"ACOORD\n{len(acoord)}\n")
        for r,c,v in acoord: f.write(f"{r} {c} {v:.17g}\n")
        f.write("\n")
        f.write(f"BCOORD\n{len(bcoord)}\n")
        for r,v in bcoord: f.write(f"{r} {v:.17g}\n")
        f.write("\n")
    print(f"wrote {path}: n={n} nvar={nvar} triples={ntrip} ncon={ncon} nnzA={len(acoord)} edges={len(edges)} nE={nE}  (E0 = obj - {-nE/2})")
    return nvar, ntrip, nE

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", default="square")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--shape", nargs=2, type=int, default=None, help="L H for square_rect")
    ap.add_argument("--p", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.shape:
        edges, n = square_rect_edges(a.shape[0], a.shape[1])
    else:
        n = a.n; edges = lattice_edges(a.lattice, n, a.p, a.seed)
    write_cbf(a.out, n, edges)

if __name__ == "__main__": main()
