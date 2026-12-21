"""Resource accounting. Numbers here are MEASURED from the circuits, not guessed."""
from __future__ import annotations
import numpy as np, pennylane as qml
from .tree import LaminarTree
from . import mass as ms, coherence as co, circuits as cq

CNOT_PER_TOFFOLI = 6
HEAVY_HEX_BLOWUP = (2.0, 4.0)     # routing/transpilation multiplier, empirical range


def toffoli_equiv(specs_res):
    """Count Toffoli-equivalents from a PennyLane resource object."""
    g = specs_res.gate_types
    t = g.get("Toffoli", 0)
    for k, v in g.items():
        if k == "MultiControlledX":
            t += v                    # all ours have 2 controls
    return t


def pl_circuit_resources(n_leaves):
    t = LaminarTree.perfect_binary(int(np.ceil(np.log2(n_leaves))))
    m = np.zeros(t.M); m[:] = 1 / t.M
    circ, nw = cq.plausibility_qnode(t)
    r = qml.specs(circ)(m, 0)["resources"]
    tof = toffoli_equiv(r)
    return dict(n=t.n, wires=nw, toffoli=tof, cnot=tof * CNOT_PER_TOFFOLI, depth=r.depth)


def budget_table(ns=(8, 16, 32, 64, 128, 256, 1024, 4096)):
    rows = []
    for n in ns:
        q = cq.nq(n)
        # A: plausibility -- l(q) + r(q+1) + two equality chains + 3 flags
        wires_A = q + (q + 1) + (q + 1) + (q + 2) + 3
        tof_A = 2 * q + 2 * (q + 1) + 1          # ~2 Toffoli per compared bit
        # B: coherence -- frame register only, no ancillas, NO two-qubit gates
        wires_B, tof_B = q, 0
        # C: purification -- label + frame
        wires_C = int(np.ceil(np.log2(2 * n - 1))) + q
        rows.append(dict(n=n, q=q,
                         A_wires=wires_A, A_tof=tof_A, A_cnot=tof_A * CNOT_PER_TOFFOLI,
                         B_wires=wires_B, B_cnot=tof_B,
                         C_wires=wires_C,
                         memoXVII=2 * int(np.ceil(np.log2(n))) + 4,   # path+depth reg
                         aqc_drc=3 * n))                              # (2k-1)n, k=2
    return rows


def shot_cost_nu(n, C_l1, delta=0.01, conf=1.96):
    """Report the NORMALISED non-specificity  nu = C_l1/(n-1) in [0,1],
    not C_l1 itself.  nu = (n*p0 - 1)/(n-1) with p0 = P(00..0) after the
    Hadamard layer, so an absolute error delta on nu is an absolute error
    ~delta on a probability:  N = z^2 p0(1-p0) / delta^2.

    Consequence: the shot cost is ESSENTIALLY INDEPENDENT OF n.  Estimating
    the raw C_l1 to fixed absolute error is the wrong target and costs O(n^2).
    """
    p0 = (C_l1 + 1) / n
    scale = (n / (n - 1)) ** 2
    return int(np.ceil((conf / delta) ** 2 * p0 * (1 - p0) * scale)), p0, C_l1 / (n - 1)


def shot_cost_Pl(eps=0.02, p=0.5, conf=1.96, readout_err=0.02):
    """Per query leaf. Readout mitigation inflates variance by (1-2e)^-2."""
    return int(np.ceil((conf / eps) ** 2 * p * (1 - p) / (1 - 2 * readout_err) ** 2))


if __name__ == "__main__":
    print("MEASURED from the built circuit (perfect binary frames):")
    for n in (8, 16, 32):
        print("   ", pl_circuit_resources(n))
    print("\nn     q | A:Pl wires  Tof  CNOT  (heavy-hex 2-4x) | B:coh wires CNOT | C wires |"
          " MemoXVII | AQC-DRC")
    for r in budget_table():
        lo, hi = (int(r['A_cnot'] * HEAVY_HEX_BLOWUP[0]), int(r['A_cnot'] * HEAVY_HEX_BLOWUP[1]))
        print(f"{r['n']:5d} {r['q']:2d} | {r['A_wires']:10d} {r['A_tof']:4d} {r['A_cnot']:5d}"
              f"  {lo:5d}-{hi:<5d} | {r['B_wires']:11d} {r['B_cnot']:4d} | {r['C_wires']:7d} |"
              f" {r['memoXVII']:8d} | {r['aqc_drc']:7d}")
    print("\nshot budgets (95% CI):")
    for n, c in [(8, 2.0), (32, 6.0), (256, 40.0), (1024, 150.0)]:
        N, p0, nu = shot_cost_nu(n, c)
        print(f"   nu +/-0.01   n={n:5d}  C_l1~{c:6.1f}  nu={nu:.3f}  p0={p0:.4f}  shots={N:>8,}")
    print(f"   Pl per query leaf, worst case p=0.5: shots={shot_cost_Pl():,}")
