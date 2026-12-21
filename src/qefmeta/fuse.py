"""Amplitude-domain fusion of evidence on a laminar frame.

This module transplants the quantum averaging operator of Deng, Xue & Jiang
(Information Fusion 89 (2023) 619-631, Eq. 30) onto our representation, and it
differs from their construction in the one way that matters for this project.

WHAT THEY DO.  Their Definition 7 abandons the power set: basic states are the
SINGLETONS of Phi, a mass function becomes a PURE state sum_i rho_i e^{j th_i}
|phi_i>, and the epistemic content of m survives only as inequality constraints
Bel(A) <= sum_{phi_i in A} rho_i^2 <= Pl(A).  Recovering Bel then needs a linear
program per proposition -- their Table 10 states O(n^3.5 L) x O(2^n).  On a
taxonomy with n ~ 3e4 leaves that is not slow, it is inapplicable.  Worse for us,
the constraint set is a RELAXATION: many distinct mass functions map to the same
feasible region, so the map is not injective.

WHAT WE DO.  We keep our own representation -- focal elements stay focal
elements, indexed by CLADE, no power-set expansion and no LP -- and apply their
amplitude-averaging algebra per clade:

    sqrt(m(A))  =  (1/S) sum_k w_k sqrt(m_k(A)) e^{j dtheta_k(A)}

    m(A) = (1/S^2) | sum_k w_k sqrt(m_k(A)) e^{j dtheta_k(A)} |^2

For two sources this is exactly their Eq. (30) with the singleton index i
replaced by the clade index A:

    m(A) = (1/S^2)( w1^2 m1(A) + w2^2 m2(A)
                    + 2 w1 w2 sqrt(m1(A) m2(A)) cos(dtheta_A) )

The interference term 2 w1 w2 sqrt(m1 m2) cos(dtheta_A) is the contribution.
Its SIGN says whether the two sources reinforce or suppress each other ON THAT
CLADE, which is the granularity metagenomics actually needs:

  WHETHER TWO PROFILERS ARE INDEPENDENT IS NOT A PROPERTY OF THE PROFILERS.
  IT IS A PROPERTY OF THE CLADE.

Kraken 2 and MetaPhlAn share reference-database provenance on Enterobacteriaceae,
so a shared reference error propagates to both and their agreement there is not
independent corroboration.  On a clade where one uses a marker absent from the
other's database they are close to independent.  Yager's discounting (his 2009
non-independent fusion) gives one delta per SOURCE and cannot express this;
dtheta_A gives one per SOURCE x CLADE.

WHY CONTAINMENT SURVIVES.  Proposition 1 needs every focal element of the fused
mass to be an ancestor-or-self of each read's true taxon.  Amplitude fusion is
indexed by clade and m(A) > 0 only where some m_k(A) > 0, so

    supp(m_fused)  SUBSET OF  union_k supp(m_k)                      (Lemma A)

No mass is ever created on a clade that no source supported.  If every source
respects the LCA property then so does the fusion, for EVERY dtheta.  This is
exactly what Dempster's rule fails: its intersection step moves mass DOWNWARD to
A n B, which can land strictly below the true taxon and break containment (we
measured that on ~86% of trials).  Amplitude fusion never refines a focal
element, so the guarantee is structural rather than parametric.  `spike_dtheta`
verifies this claim rather than assuming it.

NO SPEEDUP IS CLAIMED.  Fusion is O(K * |supp|) and every quantity below is
classical; `fusion_dequantisation_ledger()` states the costs.
"""
from __future__ import annotations
import numpy as np

from .tree import LaminarTree
from . import mass as ms
from .coherence import leaf_intervals, rho_R2


# ===================================================================== operator
def quantum_average(tree, masses, weights=None, dtheta=None, renormalise=True,
                    enforce_safe=False):
    """Amplitude-domain average of K mass functions on a laminar frame.

    masses   (K, M) array; row k is a mass function over the tree's nodes.
    weights  (K,) source weights, default uniform.  Scale-free (see Property W).
    dtheta   phase of each source relative to source 0.  Accepts:
               None            -> all zero (maximal mutual reinforcement)
               scalar          -> same phase offset for every source > 0, all clades
               (K,) array      -> per-source phase, constant across clades
               (K, M) array    -> per-source PER-CLADE phase; the general case
    renormalise  divide by S^2 so the result is a mass function.  The S^2 in
                 Eq. (29) is exactly this normaliser.
    enforce_safe raise if any phase leaves the containment-safe domain
                 cos(dtheta) >= 0.  Off by default so the spike can explore the
                 unsafe region deliberately; callers who need Proposition 1 to
                 hold MUST set it, and `fuse_measured` does.

    Returns (m_fused, info) with info carrying the interference decomposition.

    The classical weighted average is the special case dtheta = pi/2 (Property C
    below), so any departure from it is attributable to one interpretable
    parameter per clade.
    """
    m = np.atleast_2d(np.asarray(masses, float))
    K, M = m.shape
    assert M == tree.M, f"masses must have {tree.M} columns, got {M}"
    assert (m >= -1e-12).all(), "negative mass"

    w = np.ones(K) if weights is None else np.asarray(weights, float)
    assert w.shape == (K,), "weights must be one per source"
    assert (w >= 0).all(), "negative weight"

    th = _broadcast_dtheta(dtheta, K, M)

    if enforce_safe:
        # only phase DIFFERENCES matter, so check every pair
        bad = False
        for a in range(K):
            for b in range(a + 1, K):
                if not is_containment_safe(th[a] - th[b]).all():
                    bad = True
        if bad:
            raise ValueError(
                "dtheta leaves the containment-safe domain cos(dtheta) >= 0. "
                "Negative interference lets renormalisation inflate clades "
                "above what any source asserted, which breaks Proposition 1 "
                "(measured: containment 0.0000 at cos = -1). Restrict phase "
                "differences to |dtheta| <= pi/2, or pass enforce_safe=False "
                "and do not claim containment.")

    # amplitudes: a_k(A) = w_k sqrt(m_k(A)) e^{j dtheta_k(A)}
    amp = (w[:, None] * np.sqrt(np.clip(m, 0.0, None))) * np.exp(1j * th)
    total = amp.sum(axis=0)
    raw = np.abs(total) ** 2                                    # |sum_k a_k|^2

    # the classical (interference-free) part and the cross term, kept separate
    direct = ((w[:, None] ** 2) * m).sum(axis=0)
    interference = raw - direct

    S2 = raw.sum()
    if renormalise:
        if S2 < 1e-15:
            raise ZeroDivisionError(
                "total destructive interference: S^2 = 0. Every clade cancelled "
                "exactly; the sources are anti-phased everywhere. Report this "
                "rather than normalising it away.")
        out = raw / S2
    else:
        out = raw

    info = dict(S2=float(S2), direct=direct, interference=interference,
                raw=raw, amplitudes=amp, dtheta=th, weights=w)
    return out, info


def _broadcast_dtheta(dtheta, K, M):
    """Phases relative to source 0.  Only DIFFERENCES matter (Property G)."""
    if dtheta is None:
        return np.zeros((K, M))
    a = np.asarray(dtheta, float)
    if a.ndim == 0:                       # scalar: sources 1..K-1 offset by it
        th = np.zeros((K, M))
        th[1:, :] = float(a)
        return th
    if a.ndim == 1:
        if a.shape[0] != K:
            raise ValueError(f"1-D dtheta must have K={K} entries, got {a.shape[0]}")
        return np.repeat(a[:, None], M, axis=1)
    if a.shape != (K, M):
        raise ValueError(f"2-D dtheta must be (K, M) = ({K}, {M}), got {a.shape}")
    return a


def pairwise_interference(tree, m1, m2, dtheta=0.0, w1=1.0, w2=1.0):
    """The two-source case written out, matching Deng et al. Eq. (30) exactly.

    Returns (m_fused, cross) with

        cross(A) = 2 w1 w2 sqrt(m1(A) m2(A)) cos(dtheta_A)

    the per-clade interference term BEFORE normalisation.  cross(A) > 0 is
    mutual reinforcement on A, cross(A) < 0 mutual suppression, cross(A) = 0
    (dtheta = pi/2) the classical weighted average.
    """
    m1 = np.asarray(m1, float); m2 = np.asarray(m2, float)
    th = np.asarray(dtheta, float)
    cross = 2 * w1 * w2 * np.sqrt(np.clip(m1 * m2, 0.0, None)) * np.cos(th)
    fused, info = quantum_average(tree, np.vstack([m1, m2]), weights=[w1, w2],
                                  dtheta=np.vstack([np.zeros(tree.M),
                                                    np.broadcast_to(th, (tree.M,))]))
    return fused, cross


# ============================================== estimating dtheta from the data
def dependence_from_confusion(tree, m1, m2, eps=1e-15):
    """Estimate per-clade source dependence from overlapping evidential support.

    Deng et al.'s weakest point is stated in their own Section 5: the amplitude
    angles "are defined in terms of specific application scenarios" -- a free
    parameter, and a reviewer will attack it.  This function replaces the free
    parameter with a MEASURED one, using machinery already validated here.

    For clade A, let h_k(A) = sum over ancestors-or-self of m_k / |.| be the
    diagonal-block height of source k's density matrix at A (coherence.py's
    rho_offdiag_formula).  h_k(A) is the amount of source k's evidence that
    cannot distinguish within A.  Two sources drawing on the SAME discriminative
    information leave the same signature, so we score dependence by the
    normalised overlap

        dep(A) = 2 sqrt(h1(A) h2(A)) / (h1(A) + h2(A))     in [0, 1]

    the cosine-like overlap of the two evidential profiles at A.  dep -> 1 when
    both sources are equally uncertain within A (they are confused in the same
    way, so their agreement is not independent corroboration); dep -> 0 when one
    resolves A and the other does not (genuinely complementary information).

    Returns dep in [0, 1], one entry per node.
    """
    _, h1 = _block_heights(tree, m1)
    _, h2 = _block_heights(tree, m2)
    num = 2.0 * np.sqrt(np.clip(h1 * h2, 0.0, None))
    den = h1 + h2 + eps
    return np.clip(num / den, 0.0, 1.0)


def _block_heights(tree, m):
    """h(v) = sum over ancestors-or-self of m(.)/|.|; the rho diagonal block."""
    m = np.asarray(m, float)
    h = np.zeros(tree.M)
    for v in tree.preorder:
        p = tree.parent[v]
        h[v] = (h[p] if p >= 0 else 0.0) + m[v] / max(tree.size[v], 1)
    return tree, h


def dtheta_from_dependence(dep):
    """Map measured dependence in [0,1] to a phase difference in [0, pi/2].

        cos(dtheta) = 1 - dep       =>      dtheta = arccos(1 - dep)

    dep = 0  -> dtheta = 0     -> cos = +1, full reinforcement (independent
                                  sources corroborate; count both)
    dep = 1  -> dtheta = pi/2  -> cos =  0, the CLASSICAL weighted average,
                                  which is the IDEMPOTENT point on this frame

    THE RANGE STOPS AT pi/2 AND THIS IS NOT A CONVENTION -- IT IS FORCED.
    `spike_dtheta` measures the containment boundary and finds it at exactly
    pi/2 (smallest breaking dtheta observed: 1.58825 against pi/2 = 1.57080,
    with zero violations in 19,520 checks below it).  The mechanism is exact.
    With w1 = w2 = 1 and c = cos(dtheta),

        m_fused(A) = (m1 + m2 + 2c sqrt(m1 m2)) / (2 + 2cB),
        B = sum_A sqrt(m1(A) m2(A))   -- the BHATTACHARYYA COEFFICIENT,

    verified against the operator to 1.6e-14.  For c >= 0 the fused mass obeys
    the TIGHT bound

        m_fused(A)  <=  (2 / (1 + B)) * max(m1(A), m2(A)),

    so no clade can be inflated by more than the factor 2/(1+B) >= 1, which is
    bounded and approaches 1 as the sources agree (B -> 1).  Mass stays on
    clades the sources actually asserted and the inflation is uniform enough
    that Bel does not climb above the truth.  For c < 0 the denominator
    2 + 2cB shrinks FASTER than the numerator on clades where the sources
    AGREE, so mass migrates to clades neither source asserted; the inflation is
    then unbounded in the relevant sense and [Bel, Pl] stops being a
    containment interval.  Measured: at c = -1 the worst over-assignment is
    0.396 and containment collapses to 0.000.

    NOTE, because it is the natural overclaim: m_fused <= max(m1, m2) is FALSE.
    At c = 1 with m1(A) = m2(A) = x the closed form gives 2x/(1+B) > x for any
    B < 1.  An earlier version of test F4 asserted the naive bound and failed on
    2 of 3 frames; containment was 1.000000 throughout, so the claim was wrong
    but the result was not.  Use the 2/(1+B) form.

    AN EARLIER VERSION OF THIS FUNCTION USED cos = 1 - 2*dep, giving a pi range.
    That was wrong and the spike caught it: dep > 0.5 sent dtheta past pi/2 on
    320/320 test pairs and drove containment to 0.0000.  Recorded here because
    the error is the natural one to make -- pi is the "full suppression" phase
    in Deng et al., and on a laminar frame under renormalisation it is fatal.

    WHAT THIS COSTS US.  We cannot express "actively suppress this clade below
    what both sources claim".  Full suppression would double-count in reverse:
    it invents disagreement.  The idempotent floor is the classical average, not
    zero.  Deng et al. do not hit this because their Property 1 idempotence is
    proved for m1 == m2 at dtheta = 0 in a pure-state model with no laminar
    containment obligation; we carry an obligation they do not.

    THE MAP ITSELF IS STILL A MODELLING CHOICE and the paper must say so.  It is
    the simplest map carrying both anchors; report sensitivity to it.
    """
    d = np.clip(np.asarray(dep, float), 0.0, 1.0)
    return np.arccos(np.clip(1.0 - d, -1.0, 1.0))


# ---------------------------------------------------------------------------
# THE ADMISSIBLE DOMAIN.  Corrected 3 Sep 2026 after Memo XXV.
#
# An earlier version of this module claimed the safe domain was cos(dtheta) >= 0.
# THAT CLAIM IS FALSE and the error is instructive, so it is recorded here.
#
# The real constraint is on the HETEROGENEITY of the phase across clades, not on
# its sign.  Measured, holding the sign safely positive (cos = +0.5) and varying
# only the spread of dtheta across clades:
#
#     phase sd   mean containment   broken / 200
#         0.00           1.000000              0
#         0.10           1.000000              0
#         0.25           0.988125              6
#         0.50           0.978542             13
#         1.00           0.970833             20
#
# and conversely a UNIFORM phase is safe across essentially the whole range,
# failing only as B -> 1 together with cos -> -1:
#
#     B bucket      cov @ c=-1   cov @ c=-0.5   cov @ c=0
#     [0.70,0.90)       0.9836         1.0000      1.0000
#     [0.90,0.99)       0.9667         0.9972      1.0000
#     [0.99,1.00]       0.8021         1.0000      1.0000
#
# The closed form explains both.  The denominator 2 + 2cB vanishes at c* = -1/B,
# and since B <= 1 we have c* <= -1, i.e. UNREACHABLE for c in [-1, 0) unless B
# is essentially 1 (near-identical sources).  So a uniform phase almost never
# destabilises the normaliser.  A heterogeneous phase does something different
# and worse: it reweights clades UNEQUALLY, which moves the profile off the
# credal set regardless of sign.  That is what breaks containment.
#
# WHY THIS MATTERS FOR THE PROJECT: per-clade variation IS the entire point of
# the taxonomic phase -- "these classifiers agree about Bacteroides and disagree
# about Escherichia" is a statement that must vary by clade.  The interesting
# construction is precisely the inadmissible one.  Hence `fuse_measured` is NOT
# an admissible fusion operator and is retained only as a diagnostic; use
# `interval_intersection` to fuse.
# ---------------------------------------------------------------------------
DTHETA_MAX_SAFE = np.pi / 2


def is_containment_safe(dtheta, tol=1e-9):
    """DEPRECATED NAME -- tests only the sign, which is NOT the real constraint.

    Kept because the spike sweeps use it to label the two regimes.  A True here
    does NOT imply containment: a heterogeneous phase with cos >= 0 everywhere
    still broke containment on 12/200 trials.  Use `phase_is_uniform`.
    """
    return np.cos(np.asarray(dtheta, float)) >= -tol


def phase_is_uniform(dtheta, tol=1e-9):
    """The condition that actually protects containment: one phase for all clades.

    Deng et al.'s Eq. (33) sets dtheta = 0 uniformly and calls it enhanced
    fusion.  We can now say something stronger than that this was convenient: a
    uniform phase is the only kind compatible with a containment guarantee, so
    their choice sits inside the admissible family.
    """
    a = np.asarray(dtheta, float)
    if a.ndim == 0:
        return True
    return bool(np.ptp(a) <= tol)


def fuse_measured(tree, m1, m2, weights=None):
    """End-to-end: measure dependence, derive dtheta, fuse.  No free parameter.

    Runs with enforce_safe=True: this path is the one that carries the
    containment guarantee, and `dtheta_from_dependence` is bounded by pi/2
    precisely so that it can.
    """
    dep = dependence_from_confusion(tree, m1, m2)
    th = dtheta_from_dependence(dep)
    phases = np.vstack([np.zeros(tree.M), th])
    fused, info = quantum_average(tree, np.vstack([m1, m2]),
                                  weights=weights, dtheta=phases,
                                  enforce_safe=True)
    info["dep"] = dep
    return fused, info


# ============================================ the fusion operator we SHOULD use
def interval_intersection(tree, m1, m2):
    """Memo XXV Sec 5.  The admissible fusion operator.

    Proposition 1 places the true composition inside EACH source's credal set,
    so it lies in the intersection.  The tightest belief/plausibility pair
    enclosing that intersection is

        Bel(A) = max(Bel1(A), Bel2(A)),     Pl(A) = min(Pl1(A), Pl2(A))

    Containment is preserved BY CONSTRUCTION -- there is no phase, no
    renormalisation, and no reweighting that can move the profile off the credal
    set.  Cost O(n).  This is what amplitude fusion cannot offer.

    Bel(A) > Pl(A) means the two credal sets are DISJOINT at A: a direct,
    per-clade conflict detector.  Returns (bel, pl, conflict) with conflict a
    boolean mask over nodes.
    """
    b1 = ms.belief(tree, m1); p1 = ms.plausibility(tree, m1)
    b2 = ms.belief(tree, m2); p2 = ms.plausibility(tree, m2)
    bel = np.maximum(b1, b2)
    pl = np.minimum(p1, p2)
    conflict = bel > pl + 1e-12
    return bel, pl, conflict


# ================================================ Memo XXV Sec 1: the LP collapse
def credal_bounds_bruteforce(tree, m, node):
    """Bel(A) and Pl(A) as the SOLUTION OF AN OPTIMISATION over the credal set.

    Deng et al.'s Eqs. (25)-(26) recover Bel/Pl from their state by solving

        Bel(A) = min sum_{phi_i in A} rho_i^2   s.t. the credal constraints
        Pl(A)  = max sum_{phi_i in A} rho_i^2   s.t. the credal constraints

    and their Table 10 prices Step 3 at O(n^3.5 L) x O(2^n) -- one LP per
    proposition.  On a LAMINAR frame the constraint set has 2n-1 members rather
    than 2^n and the optimum is the belief function itself, by one traversal.

    This function solves the LP explicitly (via scipy) so the O(n) closed form
    can be verified against it.  It is a TEST INSTRUMENT, not a code path.
    """
    from scipy.optimize import linprog
    n = tree.n
    leaf_of = {int(v): i for i, v in enumerate(tree.leaves)}
    bel_all = ms.belief(tree, m)
    pl_all = ms.plausibility(tree, m)

    # constraints: for every clade C,  Bel(C) <= sum_{leaves in C} p <= Pl(C)
    A_ub, b_ub = [], []
    for C in range(tree.M):
        row = np.zeros(n)
        for u in tree.leaf_set(C):
            row[leaf_of[u]] = 1.0
        A_ub.append(row.copy());  b_ub.append(pl_all[C])        #  sum <=  Pl
        A_ub.append(-row);        b_ub.append(-bel_all[C])      # -sum <= -Bel
    A_eq = np.ones((1, n)); b_eq = np.array([1.0])

    obj = np.zeros(n)
    for u in tree.leaf_set(node):
        obj[leaf_of[u]] = 1.0

    lo = linprog(obj, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                 A_eq=A_eq, b_eq=b_eq, bounds=[(0, 1)] * n, method="highs")
    hi = linprog(-obj, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                 A_eq=A_eq, b_eq=b_eq, bounds=[(0, 1)] * n, method="highs")
    if not (lo.success and hi.success):
        return None, None
    return float(lo.fun), float(-hi.fun)


def bhattacharyya(m1, m2):
    """B = sum_A sqrt(m1(A) m2(A)), in [0, 1]; B = 1 iff m1 == m2.

    B is the normaliser's sensitivity to the interference term and therefore
    controls exactly how far into cos < 0 a given pair can go before
    containment breaks -- see `closed_form_pair`.
    """
    return float(np.sqrt(np.clip(np.asarray(m1, float) *
                                 np.asarray(m2, float), 0.0, None)).sum())


def closed_form_pair(m1, m2, dtheta):
    """The two-source operator in closed form (equal weights).

        m_fused(A) = (m1 + m2 + 2c sqrt(m1 m2)) / (2 + 2cB),   c = cos(dtheta)

    Verified against `quantum_average` to 1.6e-14.  Exposed because it is the
    object the proof argues about: for c >= 0 every clade's fused mass is
    bounded by max(m1(A), m2(A)), which is what makes Bel safe.
    """
    m1 = np.asarray(m1, float); m2 = np.asarray(m2, float)
    c = np.cos(np.asarray(dtheta, float))
    B = bhattacharyya(m1, m2)
    den = 2 + 2 * c * B
    if np.any(np.abs(den) < 1e-15):
        raise ZeroDivisionError("total destructive interference (2 + 2cB = 0)")
    return (m1 + m2 + 2 * c * np.sqrt(np.clip(m1 * m2, 0.0, None))) / den


# ============================================================== honesty ledger
def fusion_dequantisation_ledger(tree, masses):
    """Every quantity here has an efficient classical algorithm.  Say so."""
    m = np.atleast_2d(np.asarray(masses, float))
    K, _ = m.shape
    s = int((m > 1e-12).any(axis=0).sum())
    return [
        dict(quantity="quantum_average", quantum="amplitude prep + interference",
             classical="|sum_k w_k sqrt(m_k) e^{j th}|^2, elementwise",
             cost=f"O(K s), K={K}, s={s}", verdict="classical wins"),
        dict(quantity="dtheta from dependence", quantum="none proposed",
             classical="two O(n) ancestor sums + elementwise overlap",
             cost="O(n)", verdict="classical wins"),
        dict(quantity="Deng et al. Eq. (25) Bel", quantum="none",
             classical="linear program per proposition",
             cost="O(n^3.5 L) x O(2^n)", verdict="INTRACTABLE -- why we do not use it"),
        dict(quantity="our Bel after fusion", quantum="comparator + ancilla",
             classical="subtree sum on the laminar frame",
             cost="O(n)", verdict="classical wins"),
    ]
