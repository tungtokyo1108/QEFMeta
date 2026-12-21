"""Amplitude fusion of two taxonomic profiles, end to end.

Run:  python examples/fusion_demo.py

Needs:  pip install qefmeta   (numpy and scipy only; no quantum backend,
        no data download)

This is the classical core of the method. Two sources disagree about a
small taxonomy, and the script shows:

  1. What each source asserts, as a belief interval [Bel, Pl].
  2. How the phase dtheta controls interference per clade, and why the
     classical weighted average is just the dtheta = pi/2 case.
  3. That fusion never invents mass on a clade no source supported,
     which is the structural reason the containment guarantee holds.
  4. What happens when the phase leaves the containment-safe region.
"""
from __future__ import annotations

import numpy as np

from qefmeta.tree import LaminarTree
from qefmeta import mass as ms, fuse as fu


def rule(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def show_intervals(tree, m, nodes=None):
    bel, pl = ms.belief(tree, m), ms.plausibility(tree, m)
    nodes = range(tree.M) if nodes is None else nodes
    print("  %-8s %10s %10s %10s %10s" % ("node", "mass", "Bel", "Pl", "width"))
    for v in nodes:
        print("  %-8d %10.6f %10.6f %10.6f %10.6f"
              % (v, m[v], bel[v], pl[v], pl[v] - bel[v]))


def main():
    tree = LaminarTree.perfect_binary(2)      # 7 nodes, 4 leaves
    print("Frame: %d nodes, %d leaves, depth %d" % (tree.M, tree.n, tree.D))
    print("Leaves are nodes %s" % tree.leaves.tolist())

    # Two sources. Source 1 is confident about the left subtree; source 2
    # puts more of its mass on the right. Both keep some mass at internal
    # nodes, which is what "I cannot resolve below this clade" means.
    m1 = np.zeros(tree.M)
    m1[1] = 0.30          # left subtree, unresolved
    m1[3] = 0.45          # a specific leaf
    m1[4] = 0.15
    m1[0] = 0.10          # total ignorance
    m2 = np.zeros(tree.M)
    m2[2] = 0.35          # right subtree, unresolved
    m2[5] = 0.30
    m2[3] = 0.20
    m2[0] = 0.15
    ms.check_mass(tree, m1)
    ms.check_mass(tree, m2)

    rule("1. WHAT EACH SOURCE ASSERTS")
    print("Source 1:")
    show_intervals(tree, m1)
    print()
    print("Source 2:")
    show_intervals(tree, m2)

    rule("2. THE PHASE CONTROLS INTERFERENCE, ONE PARAMETER PER CLADE")
    print("m(A) = (1/S^2)|w1 sqrt(m1(A)) + w2 sqrt(m2(A)) e^{i dtheta_A}|^2")
    print()
    print("  dtheta      m(node 3)   total width   note")
    masses = np.vstack([m1, m2])
    for dtheta, note in [(0.0, "maximal reinforcement"),
                         (np.pi / 4, ""),
                         (np.pi / 2, "= classical weighted average"),
                         (3 * np.pi / 4, "destructive, UNSAFE"),
                         (np.pi, "maximal cancellation, UNSAFE")]:
        fused, _ = fu.quantum_average(tree, masses, dtheta=dtheta)
        bel, pl = ms.belief(tree, fused), ms.plausibility(tree, fused)
        width = float((pl - bel).sum())
        print("  %-10s  %9.6f   %9.6f   %s"
              % ("%.4f" % dtheta, fused[3], width, note))

    print()
    print("Check that dtheta = pi/2 really is the classical average:")
    fused_c, _ = fu.quantum_average(tree, masses, dtheta=np.pi / 2)
    classical = 0.5 * (m1 + m2)
    print("  max |fused(pi/2) - (m1+m2)/2| = %.2e"
          % np.abs(fused_c - classical).max())

    rule("3. FUSION NEVER INVENTS MASS  (Lemma A)")
    union = (m1 > 0) | (m2 > 0)
    print("Clades supported by at least one source: %s"
          % np.flatnonzero(union).tolist())
    print("Clades supported by neither            : %s"
          % np.flatnonzero(~union).tolist())
    print()
    print("  dtheta      mass landing outside the union")
    for dtheta in (0.0, np.pi / 3, np.pi / 2, np.pi):
        fused, _ = fu.quantum_average(tree, masses, dtheta=dtheta)
        leaked = float(fused[~union].sum())
        print("  %-10s  %.2e" % ("%.4f" % dtheta, leaked))
    print()
    print("Zero for every phase. This is why containment is structural:")
    print("Dempster's rule moves mass DOWN to the intersection, which can")
    print("land below the true taxon; amplitude fusion never refines a")
    print("focal element, so if every source respects the LCA property")
    print("then so does the fusion.")

    rule("4. THE SAFETY GUARD")
    print("Negative interference lets renormalisation inflate a clade above")
    print("what any source asserted, breaking Proposition 1. Callers who")
    print("need the guarantee must pass enforce_safe=True:")
    print()
    try:
        fu.quantum_average(tree, masses, dtheta=np.pi, enforce_safe=True)
        print("  no error raised -- THIS WOULD BE A BUG")
    except ValueError as e:
        print("  ValueError raised, as it should be:")
        print("  %s" % str(e).split(".")[0] + ".")
    print()
    print("The measured operator uses the safe domain by default:")
    fm, info = fu.fuse_measured(tree, m1, m2)
    ms.check_mass(tree, fm)
    print("  fuse_measured returns a valid mass function: total = %.12f"
          % fm.sum())
    show_intervals(tree, fm)


if __name__ == "__main__":
    main()
