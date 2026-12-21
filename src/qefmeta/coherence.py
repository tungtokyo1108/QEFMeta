"""The quantum representation layer.

Foundational objects (see Memo XIX Part I):

  label register  N : one basis state per FOCAL ELEMENT  (a *name*)
  frame register  W : one basis state per HYPOTHESIS     (a leaf of the tree)

  R1  |M> = sum_A sqrt(m(A)) |A>_N                        -- lives on N only
  R2  rho = sum_A m(A) |F_A><F_A|_W , |F_A> uniform on A  -- lives on W only
  cq  Xi  = sum_A m(A) |A><A|_N (x) |F_A><F_A|_W          -- the correct object
  pure|Xi>= sum_A sqrt(m(A)) |A>_N |F_A>_W                -- purification of both

Leaves are indexed by DFS (preorder) position, so every clade is a CONTIGUOUS
INTERVAL of leaf indices.  This holds for ANY rooted tree, of any arity, with
no binarisation.
"""
from __future__ import annotations
import numpy as np
from .tree import LaminarTree


# --------------------------------------------------------------- preprocessing
def collapse_unary(tree: LaminarTree, m: np.ndarray):
    """PRECONDITION for everything below.

    A focal element is a SUBSET of Omega.  A node with exactly one child names
    the same subset as its child (monotypic genera, unranked intermediate
    clades).  Such a pair is indistinguishable to Dempster-Shafer AND to rho.
    Merge them, summing the mass, before doing anything else.
    """
    keep = [v for v in range(tree.M) if len(tree.children[v]) != 1]
    if len(keep) == tree.M:
        return tree, np.asarray(m, float), {v: v for v in range(tree.M)}
    rep = {}                      # old node -> surviving representative
    for v in tree.preorder:
        p = tree.parent[v]
        rep[v] = v if (p < 0 or len(tree.children[p]) != 1) else rep[p]
    keep = sorted({rep[v] for v in range(tree.M)} | {0})
    # a kept node's kept-parent
    new_idx = {v: i for i, v in enumerate(keep)}
    parent = np.full(len(keep), -1, dtype=int)
    for v in keep[1:]:
        p = tree.parent[v]
        while p > 0 and p not in new_idx:
            p = tree.parent[p]
        parent[new_idx[v]] = new_idx[p]
    new_m = np.zeros(len(keep))
    for v in range(tree.M):
        new_m[new_idx[rep[v]]] += m[v]
    return LaminarTree(parent), new_m, {v: new_idx[rep[v]] for v in range(tree.M)}


def leaf_intervals(tree: LaminarTree):
    """[l_A, r_A) in DFS leaf order, for every node.  Clades are intervals."""
    pos = {v: i for i, v in enumerate([u for u in tree.preorder if tree.is_leaf[u]])}
    lo = np.zeros(tree.M, dtype=int); hi = np.zeros(tree.M, dtype=int)
    for v in tree.postorder:
        if tree.is_leaf[v]:
            lo[v], hi[v] = pos[v], pos[v] + 1
        else:
            lo[v] = min(lo[c] for c in tree.children[v])
            hi[v] = max(hi[c] for c in tree.children[v])
    return lo, hi


# ------------------------------------------------------------------ R2 and Xi
def rho_R2(tree, m):
    """rho = sum_A m(A) |F_A><F_A| on the n-dimensional frame register."""
    lo, hi = leaf_intervals(tree)
    n = tree.n
    rho = np.zeros((n, n))
    for A in np.flatnonzero(np.asarray(m) > 0):
        s = hi[A] - lo[A]
        v = np.zeros(n); v[lo[A]:hi[A]] = 1 / np.sqrt(s)
        rho += m[A] * np.outer(v, v)
    return rho


def purification(tree, m):
    """|Xi> = sum_A sqrt(m(A)) |A>_N |F_A>_W  as an (M, n) matrix."""
    lo, hi = leaf_intervals(tree)
    X = np.zeros((tree.M, tree.n))
    for A in range(tree.M):
        if m[A] > 0:
            s = hi[A] - lo[A]
            X[A, lo[A]:hi[A]] = np.sqrt(m[A] / s)
    return X


# ------------------------------------------------------- structure theorems
def rho_offdiag_formula(tree, m):
    """Theorem F3:  rho_{w,w'} = sum_{A superset {w,w'}} m(A)/|A| = h(LCA(w,w')).

    h(v) = weighted ancestor sum including v.  Computed in O(n).
    """
    m = np.asarray(m, float)
    h = np.zeros(tree.M)
    for v in tree.preorder:
        p = tree.parent[v]
        h[v] = (h[p] if p >= 0 else 0.0) + m[v] / tree.size[v]
    lo, hi = leaf_intervals(tree)
    n = tree.n
    R = np.zeros((n, n))
    for v in tree.preorder:                      # write each node's block
        R[lo[v]:hi[v], lo[v]:hi[v]] = h[v]
    return R, h


def mass_from_rho(tree, rho):
    """Theorem F4 (faithfulness).  Invert rho -> m in O(n).

    h(A) = rho_{w,w'} for any w,w' whose LCA is A;  m(A) = |A|(h(A)-h(parent)).
    Requires NO unary nodes (run collapse_unary first).
    """
    lo, hi = leaf_intervals(tree)
    h = np.zeros(tree.M)
    for v in range(tree.M):
        if tree.is_leaf[v]:
            h[v] = rho[lo[v], lo[v]]
        else:
            c0, c1 = tree.children[v][0], tree.children[v][-1]
            h[v] = rho[lo[c0], lo[c1]]           # LCA of these two leaves is v
    m = np.zeros(tree.M)
    for v in range(tree.M):
        p = tree.parent[v]
        m[v] = (hi[v] - lo[v]) * (h[v] - (h[p] if p >= 0 else 0.0))
    return m


def C_l1(tree, m):
    """Theorem F5:  C_l1(rho) = sum_A m(A) (|A| - 1).  O(n), closed form."""
    return float(np.sum(np.asarray(m) * (tree.size - 1)))


def entropy(x, eig=True, tol=1e-12):
    e = np.linalg.eigvalsh(x) if eig else np.asarray(x)
    e = e[e > tol]
    return float(-(e * np.log2(e)).sum())


def C_r(tree, m, rho=None):
    """Relative entropy of coherence of R2:  C_r = H(BetP) - S(rho).

    S(rho) is also the label:frame entanglement entropy of the purification.
    Classical cost O(n^3) via the spectrum -- this DEQUANTISES; say so.
    """
    if rho is None:
        rho = rho_R2(tree, m)
    return entropy(np.diag(np.diag(rho)), eig=False) - entropy(rho)
