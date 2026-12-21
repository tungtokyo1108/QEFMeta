"""Stage 2: where does noise make the coherence estimate unusable?

The coherence circuit has NO two-qubit gates, so the dominant error channels
are single-qubit depolarising and READOUT.  That is the whole reason to run
this circuit rather than the purification.
"""
from __future__ import annotations
import numpy as np, pennylane as qml
from .tree import LaminarTree
from . import coherence as co, circuits as cq


def noisy_nu(tree, m, p_depol=0.0, p_readout=0.0, seed=0):
    """Exact (density-matrix) value of the estimator under a noise model."""
    n, q = tree.n, cq.nq(tree.n)
    lo, hi = co.leaf_intervals(tree)
    dev = qml.device("default.mixed", wires=q)

    @qml.qnode(dev)
    def circ(l, h):
        cq.prepare_clade(l, h, list(range(q)))
        for w in range(q):
            qml.DepolarizingChannel(p_depol, wires=w)
        for w in range(q):
            qml.Hadamard(w)
        for w in range(q):
            qml.DepolarizingChannel(p_depol, wires=w)
            qml.BitFlip(p_readout, wires=w)
        return qml.probs(wires=range(q))

    p0 = sum(m[A] * circ(int(lo[A]), int(hi[A]))[0] for A in np.flatnonzero(m > 0))
    return ((1 << q) * p0 - 1) / (n - 1)


def sweep(tree, m, levels=(0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2), n_seeds=10, tol=0.05):
    """Returns (level, mean_nu, sd, bias) and the level at which |bias| > tol."""
    truth = co.C_l1(tree, m) / (tree.n - 1)
    rows, threshold = [], None
    for p in levels:
        vals = [noisy_nu(tree, m, p_depol=p, p_readout=p, seed=s) for s in range(n_seeds)]
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0
        rows.append((p, mu, sd, mu - truth))
        if threshold is None and abs(mu - truth) > tol:
            threshold = p
    return truth, rows, threshold
