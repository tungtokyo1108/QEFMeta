<table border="0">
  <tr>
    <td>
      <img src="Logo.png" width="950" valign="middle">
    </td>
    <td>
      <h1>QEFMeta — Quantum Evidence Fusion for Metagenomics</h1>
      <h3>Tung Dang, Artem Lysenko, and Tatsuhiko Tsunoda (2026). </h3>
    </td>
  </tr>
</table>

## The workflow of QBayMic

<img src="QEFMeta_main.png" width="1000" height="800">

Evidence fusion on taxonomic frames, with an amplitude-domain fusion
operator and the quantum circuits that measure its representation.

## What this is

A taxonomy is a *laminar* family of sets: two clades are either nested or
disjoint, never partially overlapping. That structure makes
Dempster-Shafer belief functions computable without enumerating the power
set, and it is what the whole package is built on.

Two profilers that disagree about a sample are two mass functions on this
frame. QEFMeta fuses them in the amplitude domain:

```
sqrt(m(A)) = (1/S) Σ_k w_k sqrt(m_k(A)) exp(i Δθ_k(A))
```

The interference term carries one phase per **source × clade**, not one
discount per source. That granularity is the point:

> Whether two profilers are independent is not a property of the
> profilers. It is a property of the clade.

Kraken 2 and MetaPhlAn share reference-database provenance on
*Enterobacteriaceae*, so agreement there is not independent corroboration.
On a clade where one uses a marker absent from the other's database they
are close to independent. One discount per source cannot express this.

### What is not claimed

**No speedup, anywhere.** Every quantity in this package is computable
classically in polynomial time, and the classical routine is the reference
implementation that the circuits are tested against. The circuits exist to
show that the evidence representation is a legitimate quantum state and
that its coherence is measurable with a shallow circuit — not to compute
anything faster. `fuse.fusion_dequantisation_ledger()` states the costs
explicitly.

The plausibility circuit in particular is reversible **classical** logic:
its output is diagonal in the label basis, so a classical mixture of the
same labels returns the identical number. It certifies the encoding; a
tree traversal computes `Pl(w)` faster.

## Install

```bash
pip install -e .                  # classical engine: numpy + scipy only
pip install -e '.[qiskit]'        # + Qiskit circuits
pip install -e '.[all]'           # + PennyLane + pytest
```

Python 3.10 or newer. The classical engine deliberately has no quantum
dependency: a reader who only wants to check the fusion algebra should not
have to install a circuit simulator.

## Verify it works

```bash
pip install -e '.[all]'
pytest
```

55 tests, about 70 seconds, no downloads. They check:

| what | why it is tested |
|---|---|
| `Bel`/`Pl` vs brute-force power-set DS | the laminar shortcut must equal textbook Dempster-Shafer |
| fusion support ⊆ union of sources, **every phase** | Lemma A, the structural reason containment holds |
| `Δθ = π/2` reproduces the weighted classical average | makes the phase interpretable as one parameter |
| `enforce_safe` rejects `cos Δθ < 0` | negative interference breaks Proposition 1; the guard must fire |
| Qiskit circuits vs the classical routines | two backends and a classical oracle must agree to 1e-10 |
| clade-state support is exactly the clade | catches qubit-ordering bugs that coherence tests miss |
| coherence circuit uses zero two-qubit gates | the paper's claim, asserted rather than restated |

## Run the demos

```bash
python examples/fusion_demo.py            # classical engine, no quantum deps
python examples/quantum_circuits_demo.py  # needs [qiskit]
```

`fusion_demo.py` fuses two disagreeing profiles and shows the phase
sweep, the zero-leakage property, and the safety guard firing.

`quantum_circuits_demo.py` draws all three circuits and prints each
quantity next to the classical value it must match. Sample output:

```
C_l1 classical closed form : 1.548130866366
C_l1 from the circuit      : 1.548130866366
difference                 : 1.55e-15

entanglement entropy S(rho_W) = 2.575608265751 bits
PennyLane backend reports    : 2.575608265751 bits
-> the two backends agree
```

## The circuits

Three classes, separated by what they actually require. Blurring them is
the most common way to overstate this kind of work.

**A. Plausibility** — reversible integer comparators, ~2q Toffoli per
comparison. Classical logic made reversible. Certifies the encoding.

**B. Coherence** — prepare `|F_A>`, one Hadamard layer, read `P(0…0)`.
**Zero two-qubit gates** when the clade is an aligned dyadic block, which
is the common case on a binarised frame. This is the only part that looks
like a near-term hardware experiment, and `budget.shot_cost_nu()` models
its shot cost.

**C. Purification** — `|Ξ⟩ = Σ_A sqrt(m(A)) |A⟩_N |F_A⟩_W`, the only
genuinely entangled state here. Prepared by exact state injection, so it
is a **simulator construct**: no gate count is claimed for it and small
frames only.

Both `qiskit_circuits.py` (Qiskit 2.x) and `circuits.py` (PennyLane) are
provided and tested against each other. Neither is privileged.

### A note on qubit ordering

Qiskit numbers qubit 0 as the *low* bit of a basis-state index; this
package reads registers most-significant-first throughout, because the
dyadic preparation and the integer comparators both need that convention.
`qiskit_circuits` converts once, at the boundary, in
`_msb_first_permutation`.

This is worth stating because getting it wrong is almost invisible: a
reversed register still gives the **correct** `C_l1`, since coherence
depends only on the multiset of amplitudes and is invariant under
permuting basis states. It was caught by checking the *support* of the
prepared state, which is now a regression test.

## Reproducing the paper

The benchmark tables are **not** reproducible from this repository alone,
and the repository does not pretend otherwise.

Table 1 compares eleven fusion operators across 30 simulated communities.
Each community is built by simulating reads from reference genomes and
classifying them with Kraken 2 against **two database variants**, so
reproducing it from scratch needs:

- reference genomes (tens of GB),
- two Kraken 2 databases built from them (~163 GB as built for the paper),
- an NCBI taxonomy dump (~165 MB),
- Kraken 2 and Bracken installed.

Anyone wanting to re-run the benchmark will have to obtain the sequence
data and build the databases themselves; the manuscript's Methods section
states the accessions, database parameters and read-simulation settings.
What this repository guarantees is narrower and fully checkable: **the
fusion engine and its circuits are here, they run, and the test suite
verifies them against classical oracles and against each other.**

## Layout

```
src/qefmeta/
  tree.py             laminar frame, Huffman binarisation
  mass.py             Bel, Pl, pignistic, Dempster, brute-force oracle
  coherence.py        rho, l1 coherence, unary collapse
  fuse.py             the amplitude fusion operator  <- the method
  entangle.py         purification, entropies (PennyLane)
  circuits.py         circuits (PennyLane)
  qiskit_circuits.py  circuits (Qiskit)               <- start here
  budget.py           gate counts and shot-cost models
  validation.py       community simulation, containment checks
  ncbi.py             taxonomy parsing, Kraken output -> mass function
  reads.py            read simulation
tests/                pytest suite
examples/             runnable demos
```

## Citation

Manuscript under review. Please cite the paper once published; this
README will be updated with the reference.

## License

MIT — see [LICENSE](LICENSE).
