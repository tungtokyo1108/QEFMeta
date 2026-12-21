"""The Qiskit circuits must agree with the classical reference.

This file exists because QEFMeta ships two circuit implementations
(PennyLane and Qiskit) alongside a classical routine for every quantity.
If they ever disagree, the paper's claim that the circuits "certify the
encoding" is empty. So the classical routine is the oracle and both
circuit backends are checked against it, not against each other.

The endianness tests are here for a specific reason: Qiskit's
``initialize`` assigns the LOW bit of the amplitude index to the FIRST
qubit, while the integer comparators in the plausibility circuit read
register[0] as the MSB. Getting this wrong produces plausibilities that
look plausible (in [0,1], roughly the right scale) but are wrong by up to
0.15. A test that only checked the range would have passed.
"""
from __future__ import annotations

import numpy as np
import pytest

from qefmeta.tree import LaminarTree
from qefmeta import mass as ms, coherence as co

qk = pytest.importorskip("qefmeta.qiskit_circuits",
                         reason="Qiskit not installed")

TOL = 1e-10


def _frames():
    return {
        "perfect D=3": LaminarTree.perfect_binary(3),
        "ragged multifurcating": LaminarTree(
            np.array([-1, 0, 0, 0, 1, 1, 1, 1, 1, 3, 3, 5, 5, 5])),
        "deep skew": LaminarTree(np.array([-1, 0, 0, 2, 2, 4, 4, 6, 6])),
    }


def _mass(tree, seed):
    rng = np.random.default_rng(seed)
    m = rng.random(tree.M)
    return m / m.sum()


# --------------------------------------------------------------- C_l1
@pytest.mark.parametrize("name", list(_frames()))
def test_coherence_matches_classical(name):
    """C_l1 from the Hadamard-layer circuit equals the closed form."""
    tree = _frames()[name]
    m = _mass(tree, 7)
    assert abs(co.C_l1(tree, m) - qk.estimate_C_l1(tree, m)) < TOL


def test_coherence_circuit_has_no_two_qubit_gates():
    """The paper claims the coherence measurement needs zero entangling
    gates on the dyadic path. Assert it rather than restating it."""
    tree = LaminarTree.perfect_binary(3)
    lo, hi = co.leaf_intervals(tree)
    cheap = 0
    for A in range(tree.M):
        qc = qk.coherence_circuit(tree.n, int(lo[A]), int(hi[A]))
        res = qk.circuit_resources(qc)
        if not res["uses_state_injection"]:
            cheap += 1
            assert res["two_qubit_gates"] == 0, (
                f"clade {A} took the cheap path but used entangling gates")
    assert cheap > 0, "no clade took the dyadic path: test vacuous"


@pytest.mark.parametrize("lo,hi", [(0, 4), (4, 8), (0, 8), (2, 4),
                                   (1, 4), (1, 7), (3, 6), (0, 1), (5, 6)])
def test_clade_state_support_is_exactly_the_clade(lo, hi):
    """|F_A> must put amplitude on exactly the leaves [lo, hi).

    This is the test that catches bit-order bugs, and it catches them
    where the coherence test cannot: C_l1 depends only on the MULTISET of
    amplitudes, so it is invariant under any permutation of basis states.
    A reversed register gave the correct C_l1 and the support [0,2,4,6]
    instead of [0,1,2,3]. Both the dyadic branch and the state-injection
    branch are covered by the parameters above.
    """
    p = qk.clade_probs(8, lo, hi)
    assert np.flatnonzero(p > 1e-12).tolist() == list(range(lo, hi))
    assert abs(p.sum() - 1.0) < TOL


@pytest.mark.parametrize("lo,hi", [(0, 4), (1, 7)])
def test_clade_state_is_uniform_on_its_support(lo, hi):
    """|F_A> is the UNIFORM superposition, not just supported correctly."""
    p = qk.clade_probs(8, lo, hi)
    on = p[lo:hi]
    assert np.allclose(on, 1.0 / (hi - lo), atol=TOL)


def test_coherence_sampling_converges():
    """The shot-based estimator approaches the exact value.

    Checked as a statistical statement with a generous tolerance, not as
    an exact one: this test must not flake.
    """
    tree = LaminarTree.perfect_binary(3)
    m = _mass(tree, 3)
    exact = co.C_l1(tree, m)
    approx = qk.estimate_C_l1(tree, m, shots=40000, seed=11)
    assert abs(exact - approx) < 0.15 * (abs(exact) + 1)


# ------------------------------------------------------- plausibility
@pytest.mark.parametrize("name", list(_frames()))
def test_plausibility_circuit_matches_classical(name):
    """Pl(w) read from the comparator circuit equals mass.plausibility.

    This is the test that catches qubit-ordering bugs.
    """
    tree = _frames()[name]
    m = _mass(tree, 7)
    tc, mc, _ = co.collapse_unary(tree, m)
    pl = ms.plausibility(tc, mc)
    for w in range(tc.n):
        got = qk.plausibility_from_circuit(tc, mc, w)
        assert abs(pl[tc.leaves[w]] - got) < TOL, f"leaf {w}"


def test_plausibility_rejects_uncollapsed_frame():
    """A frame with unary nodes must be refused, not silently merged."""
    tree = LaminarTree(np.array([-1, 0, 1, 1]))   # node 1 has one child? check
    m = np.array([0.0, 0.5, 0.25, 0.25])
    unary = [v for v in range(tree.M) if len(tree.children[v]) == 1]
    if not unary:
        pytest.skip("constructed frame has no unary node")
    with pytest.raises(ValueError, match="collapse_unary"):
        qk.plausibility_circuit(tree, m, 0)


# -------------------------------------------------------- purification
@pytest.mark.parametrize("name", list(_frames()))
def test_entanglement_entropy_matches_pennylane(name):
    """Both backends must report the same N:W entanglement entropy."""
    en = pytest.importorskip("qefmeta.entangle",
                             reason="PennyLane not installed")
    tree = _frames()[name]
    m = _mass(tree, 7)
    tc, mc, _ = co.collapse_unary(tree, m)
    assert abs(en.entanglement_entropy(tc, mc)
               - qk.entanglement_entropy(tc, mc)) < 1e-9


def test_reduced_density_matrix_is_a_state():
    """rho_W must be Hermitian, unit-trace and positive semidefinite."""
    tree = LaminarTree.perfect_binary(3)
    m = _mass(tree, 5)
    rho = qk.reduced_density_matrix(tree, m).data
    assert abs(np.trace(rho).real - 1.0) < TOL
    assert np.allclose(rho, rho.conj().T, atol=TOL)
    assert np.linalg.eigvalsh(rho).min() > -TOL


# ------------------------------------------------------------ dyadic
def test_dyadic_cover_tiles_the_interval():
    """Every cover must partition [lo,hi) exactly, with aligned blocks."""
    for lo in range(0, 16):
        for hi in range(lo + 1, 17):
            blocks = qk.dyadic_cover(lo, hi)
            covered = []
            for start, t in blocks:
                assert start % (1 << t) == 0, "block not aligned"
                covered.extend(range(start, start + (1 << t)))
            assert covered == list(range(lo, hi))


def test_dyadic_single_block_is_power_of_two_aligned():
    """A single-block cover is exactly the cheap, gate-free case."""
    assert len(qk.dyadic_cover(0, 8)) == 1
    assert len(qk.dyadic_cover(4, 8)) == 1
    assert len(qk.dyadic_cover(1, 8)) > 1      # misaligned: not cheap
