"""The classical engine: belief, plausibility, and amplitude fusion.

These tests are the ones a sceptical reader should run first. They check
the two claims the method rests on:

  1. Bel and Pl computed on the laminar frame agree with brute-force
     Dempster-Shafer over the power set (small frames, where brute force
     is feasible).
  2. Amplitude fusion never creates mass on a clade no source supported,
     which is what makes the containment guarantee structural rather than
     parametric.

Nothing here needs a quantum backend or any downloaded data.
"""
from __future__ import annotations

import numpy as np
import pytest

from qefmeta.tree import LaminarTree
from qefmeta import mass as ms, fuse as fu, coherence as co

TOL = 1e-10


def _frames():
    return {
        "perfect D=2": LaminarTree.perfect_binary(2),
        "perfect D=3": LaminarTree.perfect_binary(3),
        "ragged multifurcating": LaminarTree(
            np.array([-1, 0, 0, 0, 1, 1, 1, 1, 1, 3, 3, 5, 5, 5])),
        "deep skew": LaminarTree(np.array([-1, 0, 0, 2, 2, 4, 4, 6, 6])),
    }


def _mass(tree, seed, internal_frac=None):
    rng = np.random.default_rng(seed)
    m = rng.random(tree.M)
    if internal_frac is not None:
        leaf = np.isin(np.arange(tree.M), tree.leaves)
        m[leaf] *= (1 - internal_frac) / m[leaf].sum()
        m[~leaf] *= internal_frac / m[~leaf].sum()
    return m / m.sum()


# ------------------------------------------------- frame sanity
@pytest.mark.parametrize("name", list(_frames()))
def test_frame_is_laminar(name):
    """Leaf intervals must nest: a child's interval inside its parent's."""
    tree = _frames()[name]
    lo, hi = co.leaf_intervals(tree)
    for v in range(tree.M):
        for c in tree.children[v]:
            assert lo[v] <= lo[c] and hi[c] <= hi[v], f"node {c} escapes {v}"


@pytest.mark.parametrize("name", list(_frames()))
def test_mass_normalisation(name):
    tree = _frames()[name]
    m = _mass(tree, 1)
    ms.check_mass(tree, m)


# ------------------------------------- Bel / Pl against brute force
@pytest.mark.parametrize("name", list(_frames()))
def test_bel_pl_match_brute_force(name):
    """The laminar shortcut must equal power-set Dempster-Shafer.

    brute_force_bel_pl enumerates subsets, so this only runs on frames
    small enough for that to be honest.
    """
    tree = _frames()[name]
    if tree.n > 12:
        pytest.skip(f"n={tree.n} too large for brute force")
    m = _mass(tree, 2, internal_frac=0.4)
    b_ref, p_ref = ms.brute_force_bel_pl(tree, m)
    assert np.abs(ms.belief(tree, m) - b_ref).max() < TOL
    assert np.abs(ms.plausibility(tree, m) - p_ref).max() < TOL


@pytest.mark.parametrize("name", list(_frames()))
def test_bel_le_pl(name):
    """Bel <= Pl everywhere: the interval must not be inverted."""
    tree = _frames()[name]
    m = _mass(tree, 3, internal_frac=0.3)
    assert (ms.belief(tree, m) <= ms.plausibility(tree, m) + TOL).all()


# --------------------------------------------- amplitude fusion
@pytest.mark.parametrize("name", list(_frames()))
def test_fusion_support_never_grows(name):
    """Lemma A: supp(m_fused) is contained in the union of the sources'.

    This is the structural reason containment survives fusion, and it
    must hold for EVERY phase, including unsafe ones. So the test sweeps
    the phase rather than using the default.
    """
    tree = _frames()[name]
    m1, m2 = _mass(tree, 11), _mass(tree, 12)
    m1[tree.M // 3:] = 0.0
    m2[: tree.M // 4] = 0.0
    if m1.sum() == 0 or m2.sum() == 0:
        pytest.skip("degenerate construction for this frame")
    m1, m2 = m1 / m1.sum(), m2 / m2.sum()
    union = (m1 > 0) | (m2 > 0)
    for dtheta in (0.0, np.pi / 6, np.pi / 2, 2 * np.pi / 3, np.pi):
        fused, _ = fu.quantum_average(tree, np.vstack([m1, m2]),
                                      dtheta=dtheta)
        assert not (fused[~union] > TOL).any(), (
            f"mass created outside the union at dtheta={dtheta}")


@pytest.mark.parametrize("name", list(_frames()))
def test_fusion_is_a_mass_function(name):
    """The fused result must still be a normalised mass function."""
    tree = _frames()[name]
    m1, m2 = _mass(tree, 21), _mass(tree, 22)
    fused, _ = fu.quantum_average(tree, np.vstack([m1, m2]))
    ms.check_mass(tree, fused)


def test_classical_average_is_the_pi_over_2_case():
    """Property C: dtheta = pi/2 reproduces the weighted classical average.

    This is what makes the phase interpretable: any departure from the
    classical operator is attributable to one parameter per clade.
    """
    tree = LaminarTree.perfect_binary(3)
    m1, m2 = _mass(tree, 31), _mass(tree, 32)
    w = np.array([0.7, 0.3])
    fused, _ = fu.quantum_average(tree, np.vstack([m1, m2]), weights=w,
                                  dtheta=np.pi / 2)
    classical = (w[0] ** 2 * m1 + w[1] ** 2 * m2) / (w ** 2).sum()
    assert np.abs(fused - classical).max() < TOL


def test_enforce_safe_rejects_negative_interference():
    """Phases with cos(dtheta) < 0 must raise when containment is claimed.

    Negative interference lets renormalisation inflate a clade above what
    any source asserted, which breaks Proposition 1. The guard must fire
    rather than return a quietly invalid answer.
    """
    tree = LaminarTree.perfect_binary(3)
    m1, m2 = _mass(tree, 41), _mass(tree, 42)
    with pytest.raises(ValueError, match="containment-safe"):
        fu.quantum_average(tree, np.vstack([m1, m2]), dtheta=np.pi,
                           enforce_safe=True)


def test_closed_form_pair_matches_operator():
    """The two-source closed form must equal the general operator."""
    tree = LaminarTree.perfect_binary(3)
    m1, m2 = _mass(tree, 51), _mass(tree, 52)
    for dtheta in (0.0, np.pi / 4, np.pi / 2):
        fused, _ = fu.quantum_average(tree, np.vstack([m1, m2]),
                                      dtheta=dtheta)
        closed = fu.closed_form_pair(m1, m2, dtheta)
        assert np.abs(fused - closed).max() < TOL


def test_fusion_weights_are_scale_free():
    """Property W: scaling all weights must not change the result."""
    tree = LaminarTree.perfect_binary(3)
    m1, m2 = _mass(tree, 61), _mass(tree, 62)
    a, _ = fu.quantum_average(tree, np.vstack([m1, m2]),
                              weights=np.array([2.0, 3.0]))
    b, _ = fu.quantum_average(tree, np.vstack([m1, m2]),
                              weights=np.array([20.0, 30.0]))
    assert np.abs(a - b).max() < TOL


# ------------------------------------------------- collapse_unary
def test_collapse_unary_preserves_total_mass():
    """Merging unary nodes must conserve mass, not redistribute it."""
    tree = LaminarTree(np.array([-1, 0, 0, 2, 2, 4, 4, 6, 6]))
    m = _mass(tree, 71)
    tc, mc, _ = co.collapse_unary(tree, m)
    assert abs(mc.sum() - m.sum()) < TOL
    assert tc.M <= tree.M
