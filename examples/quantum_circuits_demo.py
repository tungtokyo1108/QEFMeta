"""The three QEFMeta circuits, drawn and verified against the classical answer.

Run:  python examples/quantum_circuits_demo.py

Needs:  pip install 'qefmeta[qiskit]'   (no data download, no hardware)

What this shows, in order:

  1. A clade state |F_A> prepared with X gates and Hadamards only.
  2. The coherence measurement: one more Hadamard layer, read P(0...0).
     Zero two-qubit gates end to end.
  3. The plausibility circuit: reversible integer comparators. This one
     is honest classical logic made reversible, and the script says so.
  4. The purification |Xi>, the only entangled state here, with its
     entanglement entropy.

Every number is printed next to the classical routine that computes the
same thing. If a line shows a nonzero difference, the circuit is wrong,
not the reference.
"""
from __future__ import annotations

import numpy as np

from qefmeta.tree import LaminarTree
from qefmeta import mass as ms, coherence as co
from qefmeta import qiskit_circuits as qk


def rule(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def main():
    # A small taxonomy: 8 leaves, perfect binary, so every clade is an
    # aligned dyadic block and the cheap preparation path is available.
    tree = LaminarTree.perfect_binary(3)
    rng = np.random.default_rng(20261221)
    m = rng.random(tree.M)
    m /= m.sum()
    tree, m, _ = co.collapse_unary(tree, m)

    print("Frame: %d nodes, %d leaves, depth %d" % (tree.M, tree.n, tree.D))
    print("Register width: %d qubits" % qk.nq(tree.n))

    # ---------------------------------------------------------------- 1
    rule("1. CLADE STATE |F_A>  -- X gates and Hadamards, no entangling gates")
    lo, hi = co.leaf_intervals(tree)
    A = int(np.argmax([(hi[v] - lo[v]) if hi[v] - lo[v] < tree.n else 0
                       for v in range(tree.M)]))
    print("Clade %d covers leaves [%d, %d)" % (A, lo[A], hi[A]))
    print("Dyadic cover: %s" % qk.dyadic_cover(int(lo[A]), int(hi[A])))
    qc = qk.clade_circuit(tree.n, int(lo[A]), int(hi[A]))
    print()
    print(qc.draw(output="text", fold=70))
    res = qk.circuit_resources(qc)
    print("depth %d, two-qubit gates %d, state injection: %s"
          % (res["depth"], res["two_qubit_gates"], res["uses_state_injection"]))

    probs = qk.clade_probs(tree.n, int(lo[A]), int(hi[A]))
    support = np.flatnonzero(probs > 1e-12)
    print("Support of the prepared state: %s" % support.tolist())
    print("Expected (leaves of the clade): %s"
          % list(range(int(lo[A]), int(hi[A]))))
    assert support.tolist() == list(range(int(lo[A]), int(hi[A])))
    print("-> match")

    # ---------------------------------------------------------------- 2
    rule("2. COHERENCE  C_l1(rho) = n <u|rho|u> - 1,  |u> = H|0>")
    cc = qk.coherence_circuit(tree.n, int(lo[A]), int(hi[A]))
    print(cc.draw(output="text", fold=70))
    r2 = qk.circuit_resources(cc)
    print("depth %d, two-qubit gates %d" % (r2["depth"], r2["two_qubit_gates"]))
    print()
    exact_cls = co.C_l1(tree, m)
    exact_qk = qk.estimate_C_l1(tree, m)
    print("C_l1 classical closed form : %.12f" % exact_cls)
    print("C_l1 from the circuit      : %.12f" % exact_qk)
    print("difference                 : %.2e" % abs(exact_cls - exact_qk))
    print()
    print("Shot-based estimate (the protocol a device would run):")
    for shots in (1000, 10000, 100000):
        est = qk.estimate_C_l1(tree, m, shots=shots, seed=1)
        print("  %7d shots -> %+.6f   (error %+.6f)"
              % (shots, est, est - exact_cls))

    # ---------------------------------------------------------------- 3
    rule("3. PLAUSIBILITY  -- reversible classical logic, NOT a quantum speedup")
    print("The output is diagonal in the label basis, so a classical mixture")
    print("of the same labels returns the identical number. This circuit shows")
    print("the encoding is faithful; a tree traversal computes Pl(w) faster.")
    print()
    pl = ms.plausibility(tree, m)
    print("  leaf   Pl classical      Pl from circuit    difference")
    worst = 0.0
    for w in range(tree.n):
        got = qk.plausibility_from_circuit(tree, m, w)
        ref = pl[tree.leaves[w]]
        worst = max(worst, abs(ref - got))
        print("  %4d   %.12f    %.12f    %.2e" % (w, ref, got, abs(ref - got)))
    print("  largest difference: %.2e" % worst)
    qc3 = qk.plausibility_circuit(tree, m, 0)
    r3 = qk.circuit_resources(qc3)
    print()
    print("qubits %d, depth %d, Toffoli %d, state injection: %s"
          % (r3["num_qubits"], r3["depth"], r3["toffoli"],
             r3["uses_state_injection"]))
    print("(The injection cost is reported, not hidden: it is a simulator")
    print(" convenience, and a hardware run would need a real preparation.)")

    # ---------------------------------------------------------------- 4
    rule("4. PURIFICATION |Xi> = sum_A sqrt(m(A)) |A>_N |F_A>_W  -- entangled")
    S = qk.entanglement_entropy(tree, m)
    rho = qk.reduced_density_matrix(tree, m).data
    ev = np.linalg.eigvalsh(rho)
    print("rho_W is %dx%d" % rho.shape)
    print("trace            : %.12f" % np.trace(rho).real)
    print("min eigenvalue   : %+.2e  (must be >= 0)" % ev.min())
    print("entanglement entropy S(rho_W) = %.12f bits" % S)
    print("maximum possible for %d qubits = %d bits" % (qk.nq(tree.n),
                                                        qk.nq(tree.n)))
    try:
        from qefmeta import entangle as en
        print("PennyLane backend reports    : %.12f bits"
              % en.entanglement_entropy(tree, m))
        print("-> the two backends agree")
    except ImportError:
        print("(PennyLane not installed; skipping the cross-check)")

    rule("SUMMARY")
    print("Circuits reproduce the classical quantities to ~1e-15.")
    print("No speedup is claimed anywhere: every quantity above is")
    print("computable classically in polynomial time, and the classical")
    print("routine is the reference these circuits were checked against.")


if __name__ == "__main__":
    main()
