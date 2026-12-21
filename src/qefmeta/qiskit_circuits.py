"""Qiskit implementation of the QEFMeta circuits.

This is a second, independent implementation of the circuits in
``circuits.py`` (which uses PennyLane). Both are kept because they serve
different readers: PennyLane for the autodiff-style workflow the research
code grew up in, Qiskit because it is what most people reading a quantum
circuit expect to see. ``tests/test_qiskit_parity.py`` asserts the two
agree to 1e-10, so neither is the privileged one.

THREE CIRCUIT CLASSES, separated by what they actually require. The
distinction matters more than the gate counts, so it is stated first.

  A. PLAUSIBILITY   Reversible CLASSICAL logic (integer comparators). The
                    answer is diagonal in the label basis, so a classical
                    mixture of the same labels returns the identical
                    number. This circuit certifies that the ENCODING is
                    faithful; it computes nothing a tree traversal cannot.

  B. COHERENCE      One layer of single-qubit gates, one layer of
                    Hadamards, and ZERO two-qubit gates when the clade is
                    a single dyadic block. Measures an off-diagonal
                    quantity (the l1 coherence of rho).

  C. PURIFICATION   The only genuinely entangled state in the programme.
                    Prepared by exact state injection, so it is a
                    SIMULATOR construct and not a hardware circuit. Small
                    frames only.

WHAT IS NOT CLAIMED. No speedup, anywhere. Every quantity these circuits
return is computable classically in polynomial time, and the classical
routine is the reference implementation the tests compare against. The
circuits exist to show that the evidence representation is a legitimate
quantum state and that its coherence is measurable with a shallow
circuit, not to compute anything faster.

Written against Qiskit 2.x.
"""
from __future__ import annotations

import numpy as np

try:
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    from qiskit.quantum_info import Statevector, partial_trace, DensityMatrix
    _HAVE_QISKIT = True
except ImportError:  # pragma: no cover - exercised by the import guard test
    _HAVE_QISKIT = False

from .coherence import leaf_intervals


def _require_qiskit():
    if not _HAVE_QISKIT:
        raise ImportError(
            "Qiskit is not installed. Install the optional extra with\n"
            "    pip install 'qefmeta[quantum]'\n"
            "The classical engine (fuse, mass, tree, coherence) does not "
            "need it.")


# --------------------------------------------------------------- helpers
def nq(n):
    """Width of the frame register: ceil(log2(n)), at least 1."""
    return max(1, int(np.ceil(np.log2(n))))


def bits(x, k):
    """The k bits of x, most significant first."""
    return [(x >> (k - 1 - i)) & 1 for i in range(k)]


def dyadic_cover(lo, hi):
    """Split [lo, hi) into maximal aligned dyadic blocks.

    Returns a list of (start, t) meaning the block [start, start + 2**t).
    A clade covered by a SINGLE block prepares with no entangling gates,
    which is the whole reason this decomposition is here.
    """
    out, i = [], lo
    while i < hi:
        t = 0
        while (i % (1 << (t + 1)) == 0) and (i + (1 << (t + 1)) <= hi):
            t += 1
        out.append((i, t))
        i += 1 << t
    return out


# ----------------------------------------------- B. clade state |F_A>
def prepare_clade(qc, lo, hi, qubits):
    """Write |F_A>, the uniform superposition over leaf indices [lo, hi).

    Single dyadic block -> X gates then Hadamards: depth 2, NO two-qubit
    gates. General interval -> exact state injection, whose cost must be
    reported rather than assumed.

    Returns True when the cheap path was taken.
    """
    _require_qiskit()
    q = len(qubits)
    blocks = dyadic_cover(lo, hi)
    if len(blocks) == 1:
        start, t = blocks[0]
        for i, b in enumerate(bits(start, q)):
            if b:
                qc.x(qubits[i])
        for w in qubits[q - t:]:          # the t low-order qubits
            qc.h(w)
        return True
    v = np.zeros(1 << q)
    v[lo:hi] = 1.0 / np.sqrt(hi - lo)
    # Reversed for the same endianness reason as in plausibility_circuit:
    # leaf index w must land on the MSB-first reading of the register, which
    # is what the dyadic branch above produces with its X gates.
    qc.initialize(v, list(reversed(list(qubits))))
    return False


def clade_circuit(n, lo, hi):
    """The bare state-preparation circuit for one clade."""
    _require_qiskit()
    q = nq(n)
    qc = QuantumCircuit(q, name="F_A")
    prepare_clade(qc, lo, hi, list(range(q)))
    return qc


def coherence_circuit(n, lo, hi):
    """Prepare |F_A>, apply one Hadamard layer.

    The l1 coherence of rho satisfies C_l1(rho) = n <u|rho|u> - 1 with
    |u> = H^{(x)q}|0>, so the entire measurement is: prepare, Hadamard,
    read P(0...0). Zero two-qubit gates end to end on the dyadic path.
    """
    _require_qiskit()
    q = nq(n)
    qc = QuantumCircuit(q, name="C_l1")
    prepare_clade(qc, lo, hi, list(range(q)))
    for w in range(q):
        qc.h(w)
    return qc


def clade_probs(n, lo, hi, shots=None, seed=0):
    """Outcome distribution of the clade-preparation circuit.

    shots=None returns exact probabilities from the statevector; an
    integer samples that many shots on the Aer simulator.
    """
    _require_qiskit()
    qc = clade_circuit(n, lo, hi)
    return _probs(qc, shots=shots, seed=seed)


def _msb_first_permutation(q):
    """Index map from Qiskit's little-endian order to MSB-first order.

    Qiskit numbers qubit 0 as the LOW bit of a basis-state index. This
    module treats qubit 0 as the HIGH bit throughout, because the dyadic
    preparation, `bits()` and the integer comparators all read registers
    most-significant-first. Everything returned to the caller is converted
    once, here, so there is a single convention in the public API.
    """
    return [int(format(i, "0%db" % q)[::-1], 2) for i in range(1 << q)]


def _probs(qc, shots=None, seed=0):
    """Probability vector of a circuit, indexed MSB-first (see above).

    Exact when shots is None, sampled on Aer otherwise.
    """
    _require_qiskit()
    q = qc.num_qubits
    if shots is None:
        p = np.asarray(Statevector(qc).probabilities())
        return p[_msb_first_permutation(q)]
    from qiskit_aer import AerSimulator
    meas = qc.copy()
    meas.measure_all()
    sim = AerSimulator(seed_simulator=int(seed))
    counts = sim.run(meas, shots=int(shots)).result().get_counts()
    p = np.zeros(1 << q)
    for bitstr, c in counts.items():
        # Qiskit prints qubit 0 rightmost, so the printed string already
        # reads MSB-first for our convention: parse it as written.
        p[int(bitstr.replace(" ", ""), 2)] = c / int(shots)
    return p


def estimate_C_l1(tree, m, shots=None, seed=0):
    """Sampling protocol for C_l1: draw A ~ m, prepare |F_A>, Hadamard, measure.

    Averaging over shots realises rho exactly, because C_l1 is linear in
    rho: the classical randomisation does not spoil the estimator.

    `shots` is the TOTAL budget. It is spent by drawing clades A ~ m and
    taking the drawn number of shots on each, so clade-sampling noise and
    shot noise enter the same binomial and the estimator's sd falls as
    1/sqrt(shots). Fixing the number of draws to a constant instead would
    cap precision at the Monte-Carlo error of the clade sample however
    many shots are spent.
    """
    _require_qiskit()
    n, q = tree.n, nq(tree.n)
    lo, hi = leaf_intervals(tree)
    m = np.asarray(m, float)
    idx = np.flatnonzero(m > 0)

    if shots is None:
        p0 = sum(m[A] * _probs(coherence_circuit(n, int(lo[A]), int(hi[A])))[0]
                 for A in idx)
        return (1 << q) * p0 - 1.0

    shots = int(shots)
    rng = np.random.default_rng(seed)
    w = m[idx] / m[idx].sum()
    counts = rng.multinomial(shots, w)
    hits = 0.0
    for j, (A, k) in enumerate(zip(idx, counts)):
        if not k:
            continue
        qc = coherence_circuit(n, int(lo[A]), int(hi[A]))
        p = _probs(qc, shots=int(k), seed=int(seed) + j)
        hits += int(k) * float(p[0])
    return (1 << q) * (hits / shots) - 1.0


# ------------------------------------- A. plausibility (classical logic)
def _leq_const(qc, reg, c, e_chain, gt, q):
    """Set gt = 1[reg > c] for a classical constant c, MSB first.

    e_chain[i] holds "reg equals c on the first i bits". Costs about 2q
    Toffoli-equivalents.
    """
    cb = bits(c, q)
    qc.x(e_chain[0])                       # e_0 = 1, the empty prefix matches
    for i in range(q):
        if cb[i] == 0:
            # c_i = 0: if still equal and reg_i = 1 then reg > c, decided here
            qc.ccx(e_chain[i], reg[i], gt)
            # still equal iff reg_i = 0
            qc.x(reg[i])
            qc.ccx(e_chain[i], reg[i], e_chain[i + 1])
            qc.x(reg[i])
        else:
            # c_i = 1: still equal iff reg_i = 1; reg < c is not our business
            qc.ccx(e_chain[i], reg[i], e_chain[i + 1])


def plausibility_circuit(tree, m, w):
    """Circuit whose output qubit reads 1 with probability Pl(w).

    Pl(w) = sum over clades A containing leaf w of m(A). The label
    register holds (l_A, r_A), with r on q+1 bits because r_root = n needs
    the extra bit, and out = 1[l <= w] AND 1[r > w].

    Requires collapse_unary() first: two nodes with the same leaf set
    would share a label and the state preparation would silently merge
    them. The assertion below enforces it rather than trusting the caller.
    """
    _require_qiskit()
    n = tree.n
    q = nq(n)
    qr = q + 1

    lo, hi = leaf_intervals(tree)
    labels = [(int(lo[A]), int(hi[A])) for A in range(tree.M)]
    if len(set(labels)) != len(labels):
        raise ValueError(
            "duplicate leaf sets in the frame: run coherence.collapse_unary() "
            "before building this circuit, or distinct nodes will be merged.")

    L = QuantumRegister(q, "l")
    R = QuantumRegister(qr, "r")
    eL = QuantumRegister(q + 1, "eL")
    eR = QuantumRegister(qr + 1, "eR")
    anc = QuantumRegister(3, "anc")        # gtL, gtR, out
    cr = ClassicalRegister(1, "c")
    qc = QuantumCircuit(L, R, eL, eR, anc, cr, name="Pl")

    amp = np.zeros(1 << (q + qr))
    for A in range(tree.M):
        if m[A] > 0:
            # label register is L (high bits) then R (low bits)
            amp[(int(lo[A]) << qr) | int(hi[A])] = np.sqrt(max(m[A], 0.0))
    nrm = np.linalg.norm(amp)
    if nrm == 0:
        raise ValueError("mass function is empty: nothing to prepare")
    # ENDIANNESS. `initialize` assigns the LOW bit of the amplitude index to
    # the FIRST qubit in the list, while `_leq_const` reads reg[0] as the
    # MSB. Passing the registers in order would therefore compare the labels
    # bit-reversed. Reversing the qubit list here puts the MSB on L[0], which
    # is the convention the comparators and `bits()` share.
    qc.initialize(amp / nrm, list(reversed(list(L) + list(R))))

    _leq_const(qc, list(L), w, list(eL), anc[0], q)      # gtL = 1[l > w]
    _leq_const(qc, list(R), w, list(eR), anc[1], qr)     # gtR = 1[r > w]
    # out = 1 iff NOT(l > w) AND (r > w), i.e. l <= w < r
    qc.x(anc[0])
    qc.ccx(anc[0], anc[1], anc[2])
    qc.x(anc[0])
    qc.measure(anc[2], cr[0])
    return qc


def plausibility_from_circuit(tree, m, w, shots=None, seed=0):
    """Pl(w) read off the circuit above. Compare against mass.plausibility."""
    _require_qiskit()
    qc = plausibility_circuit(tree, m, w)
    if shots is None:
        bare = qc.remove_final_measurements(inplace=False)
        sv = Statevector(bare)
        out_qubit = bare.num_qubits - 1       # anc[2] is the last qubit
        rho = partial_trace(sv, [i for i in range(bare.num_qubits)
                                 if i != out_qubit])
        return float(np.real(rho.data[1, 1]))
    from qiskit_aer import AerSimulator
    sim = AerSimulator(seed_simulator=int(seed))
    counts = sim.run(qc, shots=int(shots)).result().get_counts()
    return counts.get("1", 0) / int(shots)


# ------------------------------------------- C. purification |Xi> (entangled)
def purification_state(tree, m):
    """|Xi> = sum_A sqrt(m(A)) |A>_N |F_A>_W, as a Qiskit Statevector.

    This is the only entangled object in the programme. It is prepared by
    exact state injection, so treat it as a simulator construct: the
    circuit is not a hardware recipe and no gate count is claimed for it.
    """
    _require_qiskit()
    n, q = tree.n, nq(tree.n)
    qN = max(1, int(np.ceil(np.log2(tree.M))))
    lo, hi = leaf_intervals(tree)
    psi = np.zeros((1 << qN, 1 << q))
    for A in range(tree.M):
        if m[A] > 0:
            psi[A, lo[A]:hi[A]] = np.sqrt(m[A] / (hi[A] - lo[A]))
    vec = psi.ravel()
    nrm = np.linalg.norm(vec)
    if nrm == 0:
        raise ValueError("mass function is empty: nothing to purify")
    return Statevector(vec / nrm), qN, q


def purification_circuit(tree, m):
    """The injection circuit for |Xi>, for drawing and resource reporting."""
    _require_qiskit()
    sv, qN, q = purification_state(tree, m)
    qc = QuantumCircuit(qN + q, name="Xi")
    qc.initialize(sv.data, list(range(qN + q)))
    return qc


def reduced_density_matrix(tree, m):
    """rho_W = Tr_N |Xi><Xi|: the frame-register state after tracing labels."""
    _require_qiskit()
    sv, qN, q = purification_state(tree, m)
    # Qiskit orders qubits little-endian: our N register occupies the HIGH
    # bits of the index, which are the LAST qubits in Qiskit's numbering.
    keep_is_W = list(range(q))
    trace_out = [i for i in range(qN + q) if i not in keep_is_W]
    return DensityMatrix(partial_trace(sv, trace_out))


def entanglement_entropy(tree, m, base=2):
    """von Neumann entropy of rho_W, the N:W entanglement entropy of |Xi>."""
    _require_qiskit()
    rho = reduced_density_matrix(tree, m).data
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-12]
    if ev.size == 0:
        return 0.0
    return float(-(ev * (np.log(ev) / np.log(base))).sum())


# ------------------------------------------------------------- resources
def circuit_resources(qc, basis=("cx", "ccx", "h", "x", "initialize")):
    """Gate counts and depth, for the resource table in the paper.

    Reported, never assumed: a circuit using `initialize` has its cost
    hidden inside that instruction, and this function says so by counting
    it separately instead of transpiling it away.
    """
    _require_qiskit()
    ops = dict(qc.count_ops())
    return {
        "num_qubits": qc.num_qubits,
        "depth": qc.depth(),
        "ops": ops,
        "two_qubit_gates": sum(v for k, v in ops.items()
                               if k in ("cx", "cz", "swap")),
        "toffoli": ops.get("ccx", 0),
        "uses_state_injection": "initialize" in ops,
    }
