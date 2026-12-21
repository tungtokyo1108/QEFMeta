"""Entanglement structure of the evidential state, and the circuits that read it.

This module adds the second axis of the quantum layer. Sections 3.5-3.8 of the
manuscript work entirely with rho and its l1-coherence, which measures HOW VAGUE
each piece of evidence is. Nothing in the current development measures HOW MANY
mutually exclusive vague claims are in play. That second quantity is the
label-frame entanglement of the purification |Xi>, and it is NOT a function of
the first: over random laminar mass functions corr(C_l1, S) = -0.38, and mass
functions with identical C_l1 differ in S by up to 0.47 bits.

  C_l1(rho)  ->  expected focal-element cardinality - 1   (vagueness)
  S(rho)     ->  entropy of the evidential mixture        (diversity)

Read together they separate profiles that either alone conflates: one profiler
resolving every read to a single genus, and another spreading the same reads
over many genera, can have the same ignorance iota and the same nu.

NOTHING HERE IS A SPEEDUP, and the module says so in code: `dequantisation_ledger`
returns the classical cost of every quantity it computes. Both are O(n^3) or
better classically. The contribution is that S(rho) is (a) a meaningful and
independent evidential quantity, (b) obtainable on hardware without tomography
via classical shadows or a SWAP test, and (c) structurally constrained by the
taxonomy in a way that has no classical counterpart (Observation E1).
"""
from __future__ import annotations
import numpy as np
import pennylane as qml

from .tree import LaminarTree
from . import mass as ms
from .coherence import leaf_intervals, rho_R2, purification, entropy, C_l1


# ============================================================ structure
def clade_state(tree, v, lo=None, hi=None):
    """|F_A> for node v, as a vector on the n-dimensional frame register."""
    if lo is None:
        lo, hi = leaf_intervals(tree)
    x = np.zeros(tree.n)
    x[lo[v]:hi[v]] = 1.0 / np.sqrt(hi[v] - lo[v])
    return x


def verify_clade_recursion(tree, tol=1e-12):
    """Observation E1.  sqrt(|A|) |F_A> = sum_{C child of A} sqrt(|C|) |F_C>.

    The clade states are not linearly independent: they satisfy an exact
    recursion mirroring the tree. Consequently 2n-1 focal elements occupy an
    n-dimensional register, and rank(rho) can be strictly less than the number
    of focal elements -- evidence that is DISTINCT as sets is LINEARLY
    DEPENDENT as states. Returns the worst deviation over all internal nodes.
    """
    lo, hi = leaf_intervals(tree)
    worst = 0.0
    for v in range(tree.M):
        ch = tree.children[v]
        if len(ch) == 0:
            continue
        lhs = clade_state(tree, v, lo, hi) * np.sqrt(tree.size[v])
        rhs = sum(clade_state(tree, int(c), lo, hi) * np.sqrt(tree.size[int(c)])
                  for c in ch)
        worst = max(worst, float(np.abs(lhs - rhs).max()))
    return worst


def evidential_rank(tree, m, tol=1e-10):
    """rank(rho) vs |supp m|.  The deficit counts linear dependences among the
    clade states carrying mass -- a purely representational quantity."""
    rho = rho_R2(tree, m)
    r = int(np.linalg.matrix_rank(rho, tol=tol))
    s = int((np.asarray(m) > tol).sum())
    return r, s, s - r


# ============================================================ the observable
def entanglement_entropy(tree, m, rho=None):
    """S(rho) = the label:frame entanglement entropy of |Xi> (Definition 8).

    Equals the von Neumann entropy of the frame-register reduced state. This is
    the second axis: evidential DIVERSITY, as against C_l1's VAGUENESS.
    """
    if rho is None:
        rho = rho_R2(tree, m)
    return entropy(rho)


def evidential_profile_2d(tree, m):
    """The pair (nu, S/log2 n) -- both normalised to [0,1]. Report both."""
    rho = rho_R2(tree, m)
    nu = C_l1(tree, m) / (tree.n - 1) if tree.n > 1 else 0.0
    s = entropy(rho)
    return float(nu), float(s / np.log2(tree.n)) if tree.n > 1 else 0.0, float(s)


# ============================================================ circuits
def purification_wires(tree):
    qN = max(1, int(np.ceil(np.log2(max(tree.M, 2)))))
    qW = max(1, int(np.ceil(np.log2(max(tree.n, 2)))))
    return qN, qW


def purification_state(tree, m):
    """|Xi> = sum_A sqrt(m(A)) |A>_label |F_A>_frame, as a flat statevector."""
    qN, qW = purification_wires(tree)
    lo, hi = leaf_intervals(tree)
    psi = np.zeros((1 << qN, 1 << qW))
    for A in range(tree.M):
        if m[A] > 0:
            psi[A, lo[A]:hi[A]] = np.sqrt(m[A] / (hi[A] - lo[A]))
    v = psi.ravel()
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 0 else v


def entropy_qnode(tree, m):
    """Circuit C: prepare |Xi>, return the label:frame von Neumann entropy
    directly. Simulator construct -- qml.vn_entropy is not a hardware
    observable. Use `swap_test_purity` or `shadow_purity` on hardware."""
    qN, qW = purification_wires(tree)
    psi = purification_state(tree, m)
    dev = qml.device("default.qubit", wires=qN + qW)

    @qml.qnode(dev)
    def circ():
        qml.StatePrep(psi, wires=range(qN + qW))
        return qml.vn_entropy(wires=range(qN, qN + qW), log_base=2)
    return circ


def mutual_info_qnode(tree, m):
    """Label:frame quantum mutual information of |Xi>. For a pure global state
    I(N:W) = 2 S(rho), so this is a consistency check on the entropy path."""
    qN, qW = purification_wires(tree)
    psi = purification_state(tree, m)
    dev = qml.device("default.qubit", wires=qN + qW)

    @qml.qnode(dev)
    def circ():
        qml.StatePrep(psi, wires=range(qN + qW))
        return qml.mutual_info(wires0=range(qN), wires1=range(qN, qN + qW),
                               log_base=2)
    return circ


# ------------------------------------------------ hardware-realisable purity
def _prep_clade(l, h, wires):
    """Amplitude-load |F_A> on the given wires (used by the SWAP test)."""
    v = np.zeros(1 << len(wires))
    v[l:h] = 1.0 / np.sqrt(h - l)
    qml.StatePrep(v, wires=wires)


def swap_test_purity(tree, m, shots=None, seed=0):
    """Tr(rho^2) by a destructive SWAP test on two copies of the frame register.

    Purity is the hardware-friendly entanglement witness: it needs one ancilla,
    a Hadamard pair and n_qubit controlled-SWAPs, and NO tomography. The Renyi-2
    entropy S_2 = -log2 Tr(rho^2) lower-bounds the von Neumann entropy and
    vanishes exactly when |Xi> is product, i.e. when the evidence is a single
    clade. This is the entanglement measurement we would actually run.
    """
    qN, qW = purification_wires(tree)
    lo, hi = leaf_intervals(tree)
    idx = np.flatnonzero(np.asarray(m) > 0)
    w = np.asarray(m)[idx] / np.asarray(m)[idx].sum()
    anc = 2 * qW
    dev = qml.device("default.qubit", wires=2 * qW + 1, shots=shots)

    @qml.qnode(dev)
    def circ(loA, hiA, loB, hiB):
        _prep_clade(loA, hiA, list(range(qW)))
        _prep_clade(loB, hiB, list(range(qW, 2 * qW)))
        qml.Hadamard(anc)
        for i in range(qW):
            qml.CSWAP(wires=[anc, i, qW + i])
        qml.Hadamard(anc)
        return qml.probs(wires=[anc])

    rng = np.random.default_rng(seed)
    if shots is None:
        # exact: Tr(rho^2) = sum_{A,B} m(A)m(B) |<F_A|F_B>|^2, and the SWAP test
        # returns P(0) = (1 + |<F_A|F_B>|^2)/2 for the pair (A,B)
        tot = 0.0
        for a, ma in zip(idx, np.asarray(m)[idx]):
            for b, mb in zip(idx, np.asarray(m)[idx]):
                p0 = float(circ(int(lo[a]), int(hi[a]), int(lo[b]), int(hi[b]))[0])
                tot += ma * mb * (2 * p0 - 1)
        return float(tot)
    hits = 0
    pairs = rng.choice(len(idx), size=(int(shots), 2), p=w)
    for a, b in pairs:
        A, B = idx[a], idx[b]
        p = circ(int(lo[A]), int(hi[A]), int(lo[B]), int(hi[B]))
        hits += float(p[0])
    p0 = hits / int(shots)
    return float(2 * p0 - 1)


def renyi2_entropy(tree, m, purity=None):
    """S_2 = -log2 Tr(rho^2). Lower bound on S(rho); zero iff rho is pure."""
    if purity is None:
        purity = swap_test_purity(tree, m)
    purity = max(float(purity), 1e-15)
    return float(-np.log2(purity))


def shadow_purity(tree, m, shots=2000, seed=0, unbiased=True):
    """Tr(rho^2) from classical shadows of the frame register.

    Shadows estimate purity with single-qubit random-basis measurements and no
    two-copy interference, which is the practical route on hardware that cannot
    hold two copies. We sample A ~ m classically and shadow |F_A>, which
    realises rho exactly because rho is linear in the clade states.

    IMPORTANT: the naive estimator Tr(rho_hat^2), with rho_hat the mean snapshot,
    is BIASED UPWARD -- the same snapshot appears in both factors, contributing
    its own purity rather than a cross term. Measured bias at n=8 is +0.35 at 500
    shots, still +0.007 at 20,000. The unbiased estimator is the U-statistic over
    DISTINCT snapshot pairs,

        Tr(rho^2) = (1/(K(K-1))) sum_{i != j} Tr(rho_i rho_j),

    which is what `unbiased=True` (the default) computes. Pass unbiased=False
    only to reproduce the biased version for comparison.
    """
    qN, qW = purification_wires(tree)
    lo, hi = leaf_intervals(tree)
    idx = np.flatnonzero(np.asarray(m) > 0)
    w = np.asarray(m)[idx] / np.asarray(m)[idx].sum()
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(int(shots), w)
    dev = qml.device("default.qubit", wires=qW, shots=1)

    bits_all, recipes_all = [], []
    for A, k in zip(idx, counts):
        if not k:
            continue
        v = np.zeros(1 << qW)
        v[lo[A]:hi[A]] = 1.0 / np.sqrt(hi[A] - lo[A])

        @qml.qnode(dev)
        def circ():
            qml.StatePrep(v, wires=range(qW))
            return qml.classical_shadow(wires=range(qW))
        for _ in range(int(k)):
            b, r = circ()
            bits_all.append(np.array(b).ravel())
            recipes_all.append(np.array(r).ravel())
    if not bits_all:
        return float("nan")
    shadow = qml.ClassicalShadow(np.array(bits_all), np.array(recipes_all))
    snaps = shadow.global_snapshots()          # (K, 2^qW, 2^qW)
    K = snaps.shape[0]
    if not unbiased:
        rho_hat = snaps.mean(axis=0)
        return float(np.real(np.trace(rho_hat @ rho_hat)))
    if K < 2:
        return float("nan")
    # U-statistic: (|sum_i rho_i|^2_HS - sum_i |rho_i|^2_HS) / (K(K-1))
    tot = snaps.sum(axis=0)
    cross = np.real(np.trace(tot @ tot))
    self_ = float(np.real(sum(np.trace(s @ s) for s in snaps)))
    return float((cross - self_) / (K * (K - 1)))


# ==================================================== biological structure
# The two quantities below localise ignorance. S(rho) and nu are GLOBAL scalars:
# they say how much ignorance a profile carries, never WHERE it sits or WHICH
# taxa it involves. Both of those are biological questions, and both are
# answerable from the same evidential state.

def rank_resolution_spectrum(tree, m, ranks=None):
    """Per-rank decomposition of ignorance.

    The frame register indexes leaves by DFS position, so on a balanced frame
    qubit k is the branching decision at depth k -- a TAXONOMIC RANK. Let S_k be
    the entropy of the reduced state on the first k qubits. Then

        r_k = S_k - S_{k-1}

    is the information the profile carries about the branching decision at rank
    k, in bits. A profile resolved to depth d has r_k = 1 for k <= d and 0
    beyond: the spectrum reads off exactly where the profiler stopped. Mixed
    profiles give fractional bits equal to the fraction resolved at that rank.

    This is what nu and iota cannot do. They give one number for the whole
    profile; r_k says AT WHICH RANK the information is missing, which is the
    form a microbiologist can act on ("we resolve to genus but not species").

    LIMITATION, and it must be stated in the paper. The identification of qubit
    k with taxonomic rank k is exact only on a BALANCED frame, where every
    root-to-leaf path has the same length and q = depth. On a ragged frame
    q != depth and r_k indexes REGISTER BITS, not ranks; the spectrum is still a
    valid decomposition of S (sum r_k = S always) but loses the rank reading.
    Real taxonomies are ragged, so for rank-resolved reporting either balance the
    frame by padding, or compute the rank-restricted entropies directly from the
    depth-k clade partition rather than from qubit cuts.

    Returns (S_cumulative, r) with r of length q = ceil(log2 n).
    """
    from .coherence import rho_R2 as _rho
    q = int(np.ceil(np.log2(max(tree.n, 2))))
    rho = _rho(tree, m)
    N = 1 << q
    if rho.shape[0] < N:                      # pad to a full qubit register
        R = np.zeros((N, N))
        R[:rho.shape[0], :rho.shape[1]] = rho
        rho = R
    S = [0.0]
    for k in range(1, q + 1):
        blk = rho.reshape(1 << k, 1 << (q - k), 1 << k, 1 << (q - k))
        red = np.einsum('ijkj->ik', blk)
        tr = np.trace(red)
        S.append(entropy(red / tr) if tr > 1e-12 else 0.0)
    S = np.array(S)
    return S, np.diff(S)


def rank_entropy_profile(tree, m, nodes=None, taxid_of=None):
    """Rank-resolved ignorance on a REAL (ragged) taxonomy.

    The qubit-cut spectrum above needs a balanced frame. Real NCBI taxonomies
    are ragged, so here we cut by TAXONOMIC RANK directly: for each rank R,
    coarse-grain rho onto the partition of the frame induced by the rank-R
    clades, and report

        S_R  = entropy of the profile's distribution over rank-R clades
        U_R  = mass that could NOT be placed at rank R (sits on a strict
               ancestor of every rank-R node), i.e. the ignorance AT that rank

    U_R is the quantity a microbiologist wants: "what fraction of this sample
    could not be assigned to any genus". It is exactly the per-rank refinement
    of iota, and unlike the qubit spectrum it needs no balance assumption.

    Requires the NCBI `nodes` dict and `taxid_of` map (see hqet.ncbi).
    Returns a list of dicts, one per rank present in the tree.
    """
    from .coherence import leaf_intervals as _li
    if nodes is None or taxid_of is None:
        raise ValueError("rank_entropy_profile needs the NCBI nodes/taxid maps")
    m = np.asarray(m, float)
    RANKS = ["superkingdom", "phylum", "class", "order", "family", "genus",
             "species"]
    out = []
    for R in RANKS:
        members = [v for v in range(tree.M)
                   if nodes.get(taxid_of.get(v, -1), (0, ""))[1] == R]
        if not members:
            continue
        # mass resolved AT or BELOW each rank-R clade
        w = np.zeros(len(members))
        for i, v in enumerate(members):
            w[i] = m[v] + sum(m[u] for u in tree.descendants(v, strict=True))
        placed = float(w.sum())
        p = w / placed if placed > 1e-15 else w
        p = p[p > 1e-15]
        S = float(-(p * np.log2(p)).sum()) if len(p) else 0.0
        out.append(dict(rank=R, n_clades=len(members), placed=placed,
                        unplaced=float(1.0 - placed), entropy=S,
                        max_entropy=float(np.log2(len(members))) if members else 0.0))
    return out


def confusion_graph(tree, m, threshold=0.0, tol=1e-12):
    """Which taxa did the profiler fail to separate, and how strongly.

    rho_{ij} = h(lca(i,j)) is nonzero exactly when some focal element contains
    BOTH taxon i and taxon j -- that is, when reads exist that could belong to
    either. The off-diagonal support is therefore a weighted CONFUSION GRAPH
    over taxa, and its weight is the shared ancestral mass divided by clade size.

    This is EMPIRICAL, not a restatement of the taxonomy: the same tree with a
    different reference database gives a different graph. Removing Escherichia
    from the database raises the total confusion mass 10x (0.305 -> 3.181) and
    changes which pairs dominate.

    Returns (W, pairs) with W the thresholded weight matrix in DFS leaf order
    and pairs a list of (weight, i, j) sorted by descending weight.
    """
    from .coherence import rho_R2 as _rho
    W = _rho(tree, m).copy()
    np.fill_diagonal(W, 0.0)
    W[W <= max(threshold, tol)] = 0.0
    pairs = [(float(W[i, j]), i, j)
             for i in range(tree.n) for j in range(i + 1, tree.n) if W[i, j] > 0]
    pairs.sort(reverse=True)
    return W, pairs


def confusion_components(tree, m, threshold):
    """Connected components of the thresholded confusion graph.

    Sweeping the threshold gives a nested hierarchy of empirically confusable
    groups. On real Kraken 2 output the whole Enterobacteriaceae complex appears
    as one component at 1e-4 and splits into Escherichia and Salmonella blocks
    at 2.6e-3 -- the profiler's ACTUAL resolution limits, which need not agree
    with the nomenclature.
    """
    W, _ = confusion_graph(tree, m, threshold=threshold)
    seen, out = set(), []
    for i in range(tree.n):
        if i in seen:
            continue
        stack, comp = [i], []
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u); comp.append(u)
            stack.extend(v for v in np.flatnonzero(W[u]) if v not in seen)
        out.append(sorted(comp))
    return out


def confusion_mass(tree, m):
    """Total off-diagonal weight: one scalar summarising unresolvable evidence.

    Unlike nu this is a SUM over taxon PAIRS, so it grows with both the amount
    of ambiguous mass and the number of taxa sharing it. It is the natural
    scalar summary of the confusion graph.
    """
    W, _ = confusion_graph(tree, m)
    return float(W.sum())


# ============================================================ honesty
def dequantisation_ledger(tree, m):
    """Memo XIX F9, extended to the entanglement quantities.

    Every row states the classical cost. There is no speedup and this function
    exists so that no reader of this module can miss that.
    """
    n = tree.n
    s = int((np.asarray(m) > 1e-12).sum())
    return [
        dict(quantity="C_l1(rho) / nu", quantum="Hadamard layer + P(0^q)",
             classical="sum_A m(A)(|A|-1)", cost="O(n)", verdict="classical wins"),
        dict(quantity="S(rho) (entanglement)", quantum="shadows / SWAP test",
             classical="eigenvalues of the s x s Gram matrix",
             cost=f"O(s^3), s={s}", verdict="classical wins"),
        dict(quantity="Tr(rho^2) (purity)", quantum="SWAP test, 1 ancilla",
             classical="sum_{A,B} m(A)m(B)|<F_A|F_B>|^2",
             cost=f"O(s^2), s={s}", verdict="classical wins"),
        dict(quantity="rank(rho)", quantum="spectrum estimation",
             classical="rank of the Gram matrix", cost=f"O(s^3), s={s}",
             verdict="classical wins"),
        dict(quantity="Pl(w)", quantum="comparator + ancilla",
             classical="sum over ancestors", cost="O(depth)",
             verdict="classical wins"),
    ]


def gram_matrix(tree, m, tol=1e-12):
    """G_{AB} = sqrt(m(A)m(B)) <F_A|F_B>, over focal elements only.

    S(rho) = H(spec(G)) because rho and G share their nonzero spectrum. On a
    laminar frame <F_A|F_B> = sqrt(|A n B|^2/(|A||B|)) = sqrt(min/max) when
    nested and 0 when disjoint, so G is computable in O(s^2) WITHOUT forming
    the n x n density matrix -- the classical algorithm the ledger cites.
    """
    idx = np.flatnonzero(np.asarray(m) > tol)
    lo, hi = leaf_intervals(tree)
    s = len(idx)
    G = np.zeros((s, s))
    for i, a in enumerate(idx):
        for j, b in enumerate(idx):
            la, ha, lb, hb = lo[a], hi[a], lo[b], hi[b]
            inter = max(0, min(ha, hb) - max(la, lb))
            if inter:
                G[i, j] = np.sqrt(m[a] * m[b]) * inter / np.sqrt(
                    (ha - la) * (hb - lb))
    return G, idx
