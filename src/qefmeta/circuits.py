"""PennyLane primitives for HQET.

THREE circuit classes, deliberately separated by what they actually require.
Do not blur them in a manuscript.

  A. PL_CIRCUIT      reversible CLASSICAL logic (comparators). No coherence
                     needed for the answer. It is a fidelity instrument.
  B. COHERENCE       one layer of single-qubit gates + one layer of Hadamards.
                     ZERO two-qubit gates. Measures an off-diagonal quantity.
  C. PURIFICATION    the only genuinely entangled state in the programme.
                     Expensive. Small frames only.
"""
from __future__ import annotations
import numpy as np
import pennylane as qml
from .tree import LaminarTree
from .coherence import leaf_intervals


def nq(n):  # frame-register width
    return max(1, int(np.ceil(np.log2(n))))


def bits(x, k):  # MSB-first
    return [(x >> (k - 1 - i)) & 1 for i in range(k)]


# ============================================================ dyadic machinery
def dyadic_cover(lo, hi):
    """Split [lo,hi) into maximal aligned dyadic blocks (start, log2 length).
    A clade whose block count is 1 prepares with ZERO two-qubit gates."""
    out, i = [], lo
    while i < hi:
        t = 0
        while (i % (1 << (t + 1)) == 0) and (i + (1 << (t + 1)) <= hi):
            t += 1
        out.append((i, t)); i += 1 << t
    return out


# =============================================== B. clade state |F_A>  (R2)
def prepare_clade(lo, hi, wires):
    """|F_A> = uniform superposition over leaf indices [lo,hi).

    Single dyadic block  -> X gates + Hadamards, depth 1, NO entangling gates.
    General interval      -> O(log n) blocks; we fall back to StatePrep, whose
    cost must be reported, not assumed.  Huffman-binarise + pad if you want
    the cheap case (see Memo XIX Part II).
    """
    q = len(wires)
    blocks = dyadic_cover(lo, hi)
    if len(blocks) == 1:
        start, t = blocks[0]
        for i, b in enumerate(bits(start, q)):
            if b:
                qml.PauliX(wires[i])
        for w in wires[q - t:]:            # the t low-order wires
            qml.Hadamard(w)
        return True                        # cheap path taken
    v = np.zeros(1 << q); v[lo:hi] = 1 / np.sqrt(hi - lo)
    qml.StatePrep(v, wires=wires)
    return False


def clade_probs_qnode(n, shots=None):
    q = nq(n)
    dev = qml.device("default.qubit", wires=q, shots=shots)

    @qml.qnode(dev)
    def circ(lo, hi):
        prepare_clade(lo, hi, list(range(q)))
        return qml.probs(wires=range(q))
    return circ


def coherence_qnode(n, shots=None):
    """C_l1(rho) = n * <u|rho|u> - 1, and |u> = H^{(x)q}|0>.

    So the ENTIRE coherence measurement is: prepare |F_A>, apply one layer of
    Hadamards, read P(00...0).  Zero two-qubit gates end to end.
    Shot cost scales as O(n / (C_l1+1) / eps^2): a small-frame experiment.
    """
    q = nq(n)
    dev = qml.device("default.qubit", wires=q, shots=shots)

    @qml.qnode(dev)
    def circ(lo, hi):
        prepare_clade(lo, hi, list(range(q)))
        for w in range(q):
            qml.Hadamard(w)
        return qml.probs(wires=range(q))
    return circ


def estimate_C_l1(tree, m, shots=None, seed=0, draws=None):
    """Sampling protocol: A ~ m classically, prepare |F_A>, Hadamard, measure.
    Averaging over shots realises rho exactly -- the classical randomisation
    does NOT spoil the estimator, because C_l1 is linear in rho.

    `shots` is the TOTAL shot budget, which is what budget.shot_cost_nu models
    and what the pre-registration fixes.  One shot is one circuit execution, so
    the budget is spent by drawing `draws` clades A ~ m and taking shots/draws
    shots on each.  `draws` defaults to the whole budget (one shot per drawn
    clade), which minimises variance: the clade-sampling and the shot noise then
    enter the SAME binomial, and the estimator's sd falls as 1/sqrt(shots).

    Do not fix `draws` to a constant.  Doing so caps the precision at the
    Monte-Carlo error of the clade sample no matter how many shots are spent,
    which silently invalidates the shot-cost model.
    """
    n, q = tree.n, nq(tree.n)
    lo, hi = leaf_intervals(tree)
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(np.asarray(m) > 0)
    if shots is None:                       # exact / analytic path
        circ = coherence_qnode(n, shots=None)
        p0 = sum(m[A] * circ(int(lo[A]), int(hi[A]))[0] for A in idx)
        return (1 << q) * p0 - 1
    shots = int(shots)
    w = np.asarray(m)[idx] / m[idx].sum()
    counts = rng.multinomial(shots, w)      # shots allocated to each clade, A ~ m
    hits = 0
    for A, k in zip(idx, counts):
        if not k:
            continue
        # k independent executions of the SAME circuit: k shots on |F_A>.
        # probs[0] is the observed frequency of 0^q, so k*freq is the count.
        circ = coherence_qnode(n, shots=int(k))
        hits += int(k) * float(circ(int(lo[A]), int(hi[A]))[0])
    p0 = hits / shots
    return (1 << q) * p0 - 1


# ================================================ A. plausibility (classical logic)
def _leq_const(reg, c, e_chain, gt, q):
    """Set gt = 1[reg > c] for classical constant c. ~2q Toffolis, MSB first.
    e_chain[i] = 'equal to c on the first i bits'."""
    cb = bits(c, q)
    qml.PauliX(e_chain[0])                        # e_0 = 1
    for i in range(q):
        if cb[i] == 0:
            qml.Toffoli(wires=[e_chain[i], reg[i], gt])          # reg>c decided here
            qml.MultiControlledX(wires=[e_chain[i], reg[i], e_chain[i + 1]],
                                 control_values=[1, 0])          # still equal iff reg_i=0
        else:
            qml.MultiControlledX(wires=[e_chain[i], reg[i], e_chain[i + 1]],
                                 control_values=[1, 1])          # still equal iff reg_i=1


def plausibility_qnode(tree, shots=None):
    """P(out=1) = Pl(w) = sum_{A ni w} m(A).

    Label register holds (l_A, r_A) with r on q+1 bits (r_root = n needs it).
    out = 1[l<=w] AND 1[r>w].

    NOTE: the answer is diagonal in the label basis, so a classical mixture of
    the same labels gives the identical number.  This circuit certifies the
    ENCODING; it does not compute anything a tree traversal cannot.  Say so.
    Requires collapse_unary() first: two nodes with the same leaf set share a
    label and the state preparation would silently merge them.
    """
    n = tree.n; q = nq(n); qr = q + 1
    L = list(range(q)); R = list(range(q, q + qr))
    base = q + qr
    eL = list(range(base, base + q + 1)); base += q + 1
    eR = list(range(base, base + qr + 1)); base += qr + 1
    gtL, gtR, out = base, base + 1, base + 2
    nwires = base + 3
    dev = qml.device("default.qubit", wires=nwires, shots=shots)
    lo, hi = leaf_intervals(tree)
    labels = [(int(lo[A]), int(hi[A])) for A in range(tree.M)]
    assert len(set(labels)) == len(labels), "duplicate leaf sets: run collapse_unary first"

    @qml.qnode(dev)
    def circ(m, w):
        amp = np.zeros(1 << (q + qr))
        for A in range(tree.M):
            amp[(int(lo[A]) << qr) | int(hi[A])] = np.sqrt(max(m[A], 0.0))
        qml.StatePrep(amp / np.linalg.norm(amp), wires=L + R)
        _leq_const(L, w, eL, gtL, q)          # gtL = 1[l > w]
        _leq_const(R, w, eR, gtR, qr)         # gtR = 1[r > w]
        qml.MultiControlledX(wires=[gtL, gtR, out], control_values=[0, 1])
        return qml.probs(wires=[out])
    return circ, nwires


# ============================================ C. purification  |Xi> (entangled)
def purification_qnode(tree, m):
    """|Xi> = sum_A sqrt(m(A)) |A>_N |F_A>_W.  The only entangled object here.
    S(rho) = the N:W entanglement entropy.  Exact prep via StatePrep: this is
    a SIMULATOR construct, not a hardware circuit."""
    n, q = tree.n, nq(tree.n)
    qN = max(1, int(np.ceil(np.log2(tree.M))))
    lo, hi = leaf_intervals(tree)
    psi = np.zeros((1 << qN, 1 << q))
    for A in range(tree.M):
        if m[A] > 0:
            psi[A, lo[A]:hi[A]] = np.sqrt(m[A] / (hi[A] - lo[A]))
    dev = qml.device("default.qubit", wires=qN + q)

    @qml.qnode(dev)
    def circ():
        qml.StatePrep(psi.ravel(), wires=range(qN + q))
        return qml.density_matrix(wires=range(qN, qN + q))
    return circ
