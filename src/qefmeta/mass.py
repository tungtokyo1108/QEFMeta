"""Mass functions on laminar frames: Bel, Pl, ignorance, Dempster, pignistic.

Every function here is O(n) or O(n log n). This module is the ORACLE against
which every circuit is verified -- it must be right, and it must be tested
against a brute-force power-set implementation (see tests_suite.T1-T3).
"""
from __future__ import annotations
import numpy as np
from .tree import LaminarTree


def check_mass(tree: LaminarTree, m: np.ndarray, tol=1e-10):
    m = np.asarray(m, float)
    assert m.shape == (tree.M,), f"mass must have one entry per node ({tree.M})"
    assert (m >= -tol).all(), "negative mass"
    assert abs(m.sum() - 1) < tol, f"mass sums to {m.sum()}, not 1"
    return m


def belief(tree, m):
    """Theorem 1: Bel(A) = sum of m over subtree(A).  O(n).

    NOTE the `return` is OUTSIDE the loop.  Memo XIV E.3 had it inside.
    """
    bel = np.asarray(m, float).copy()
    for v in tree.postorder:              # children before parents
        p = tree.parent[v]
        if p >= 0:
            bel[p] += bel[v]
    return bel


def ancestor_mass(tree, m):
    """Sum of m over STRICT ancestors.  O(n)."""
    m = np.asarray(m, float)
    anc = np.zeros_like(m)
    for v in tree.preorder:               # parents before children
        p = tree.parent[v]
        if p >= 0:
            anc[v] = anc[p] + m[p]
    return anc


def plausibility(tree, m):
    """Theorem 2: Pl = Bel + ancestor mass."""
    return belief(tree, m) + ancestor_mass(tree, m)


def ignorance(tree, m):
    """Pl - Bel.  Equation 1 of the paper."""
    return ancestor_mass(tree, m)


def pignistic(tree, m):
    """BetP on leaves, returned in DFS leaf order (= frame-register order).

    Internal mass is split uniformly over the leaves below.
    This is (uniform) Bracken.  It is what we REFUSE to do, and it is the
    diagonal of the R2 density matrix -- keep the two facts side by side.
    """
    m = np.asarray(m, float)
    bet = np.zeros(tree.M)
    for v in tree.preorder:
        p = tree.parent[v]
        share = (bet[p] if p >= 0 else 0.0)
        bet[v] = share * tree.size[v] / tree.size[p] if p >= 0 else 0.0
        bet[v] += m[v]
    return bet[tree.leaves]      # DFS leaf order == frame-register order


def dempster_laminar(tree, m1, m2, rule="dempster"):
    """Theorem 3.  On a laminar frame A n B in {A, B, empty}, so only
    ancestor-descendant pairs contribute.  O(n * depth).

    rule: 'dempster' (normalise by 1-K) or 'yager' (move conflict to the root).
    Returns (m_combined, K).
    """
    m1 = np.asarray(m1, float); m2 = np.asarray(m2, float)
    out = np.zeros(tree.M)
    for a in np.flatnonzero(m1 > 0):
        for b in tree.ancestors(a, strict=False):     # A subset of B -> A n B = A
            out[a] += m1[a] * m2[b]
        for c in tree.descendants(a, strict=True):    # C subset of A -> A n C = C
            out[c] += m1[a] * m2[c]
    K = 1.0 - out.sum()
    if rule == "yager":
        out[0] += K
        return out, K
    if out.sum() < 1e-12:
        raise ZeroDivisionError(
            f"total conflict K={K:.6f} (Zadeh). Two profilers disagree completely; "
            "use rule='yager' or report the conflict instead of normalising it away.")
    return out / out.sum(), K


# ---------------------------------------------------------------- brute force
def brute_force_bel_pl(tree, m):
    """Power-set reference, for n <= 12 only. Used by tests T1-T3."""
    leaves = list(tree.leaves)
    idx = {v: i for i, v in enumerate(leaves)}
    n = len(leaves)
    assert n <= 12, "brute force is 2^n"
    focal = {}
    for v in range(tree.M):
        if m[v] > 0:
            bits = 0
            for u in tree.leaf_set(v):
                bits |= 1 << idx[u]
            focal[bits] = focal.get(bits, 0.0) + m[v]
    bel = np.zeros(tree.M); pl = np.zeros(tree.M)
    for v in range(tree.M):
        bits = 0
        for u in tree.leaf_set(v):
            bits |= 1 << idx[u]
        for fb, fm in focal.items():
            if fb & ~bits == 0:
                bel[v] += fm
            if fb & bits:
                pl[v] += fm
    return bel, pl
