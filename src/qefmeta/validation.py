"""Simulation harness: does the belief interval actually contain the truth?

The theoretical spine of the method is that an LCA taxonomic profiler IS a
Dempster multivalued mapping from reads to clades.  If so, [Bel, Pl] is a
GUARANTEED containment interval for the true composition -- not a heuristic.
This module tests that claim, and characterises exactly where it breaks.
"""
from __future__ import annotations
import numpy as np
from .tree import LaminarTree
from . import mass as ms


def simulate_community(tree, n_present, rng, skew=1.5):
    """Log-normal abundances on a random subset of leaves (DFS-leaf indexed)."""
    n = tree.n
    present = rng.choice(n, size=min(n_present, n), replace=False)
    p = np.zeros(n)
    p[present] = rng.lognormal(0, skew, size=len(present))
    return p / p.sum()


def simulate_lca_assignment(tree, p_true, n_reads, rng,
                            dropout=0.0, ambiguity=0.3, unclassified=0.05):
    """Simulate a Kraken2-like LCA profiler.

    dropout      fraction of present taxa whose genome is ABSENT from the
                 reference database (novel organisms)
    ambiguity    probability that a read from an IN-DATABASE taxon resolves
                 only to an ancestor (shared k-mers with congeners)
    unclassified fraction of reads assigned to the root

    IN-DATABASE reads always resolve to an ancestor-or-self of the truth
    (the LCA property).  DROPPED-OUT taxa violate it: their reads land on the
    nearest retained relative, which need NOT be an ancestor of the truth.
    Returns (counts per node, LCA-violating read fraction, realised composition).

    NOTE the distinction that the manuscript must make: [Bel, Pl] is a
    containment interval for the REALISED read composition, not for the
    population composition.  Finite sequencing depth is a separate error
    source and needs its own (multinomial) layer.
    """
    n_leaf = tree.n
    leaves = tree.leaves
    present = np.flatnonzero(p_true > 0)
    dropped = set(rng.choice(present, size=int(round(dropout * len(present))),
                             replace=False)) if dropout > 0 and len(present) else set()

    counts = np.zeros(tree.M)
    reads = rng.multinomial(n_reads, p_true)
    realised = reads / max(n_reads, 1)      # composition of the ACTUAL read set
    lca_violations = 0

    for li, k in enumerate(reads):
        if k == 0:
            continue
        v = int(leaves[li])
        anc = [v] + tree.ancestors(v, strict=True)          # self, parent, ..., root
        n_unc = rng.binomial(k, unclassified)
        counts[0] += n_unc                                   # root = total ignorance
        k -= n_unc
        if li in dropped:
            # genome absent: reads go to a SIBLING clade's subtree -- may break LCA
            p = tree.parent[v]
            sibs = [c for c in tree.children[p] if c != v] if p >= 0 else []
            tgt = int(rng.choice(sibs)) if sibs else int(p if p >= 0 else 0)
            counts[tgt] += k
            lca_violations += k
        else:
            # in database: resolve to self, or geometrically back up the lineage
            depth_up = np.minimum(rng.geometric(1 - ambiguity, size=k) - 1,
                                  len(anc) - 1)
            for d in depth_up:
                counts[anc[int(d)]] += 1
    return counts, lca_violations / max(n_reads, 1), realised


def mass_from_counts(tree, counts):
    tot = counts.sum()
    return counts / tot if tot > 0 else counts


def containment(tree, m, p_true, tol=1e-12):
    """Fraction of PRESENT taxa whose true abundance lies in [Bel, Pl]."""
    bel = ms.belief(tree, m)[tree.leaves]
    pl = ms.plausibility(tree, m)[tree.leaves]
    idx = np.flatnonzero(p_true > 0)
    ok = (bel[idx] <= p_true[idx] + tol) & (p_true[idx] <= pl[idx] + tol)
    return float(ok.mean()), bel, pl


def bracken_point(tree, m):
    """Uniform pignistic redistribution -- the point-estimate baseline."""
    return ms.pignistic(tree, m)


def risk_coverage(width, err, grid=None):
    """Selective prediction: abstain on the widest intervals first.
    Returns (coverage, mean error among retained)."""
    order = np.argsort(width)
    grid = grid if grid is not None else np.linspace(0.1, 1.0, 10)
    out = []
    for c in grid:
        k = max(1, int(round(c * len(order))))
        out.append((c, float(np.mean(err[order[:k]]))))
    return out
