"""Real NCBI taxonomy -> LaminarTree, and real Kraken 2 output -> mass function.

This closes the loop between the theory and real software.  Definition 4 says
the evidential profile is just the normalised histogram of profiler assignment
nodes; here that histogram comes from an actual `kraken2` run, not a simulator.

The frame Omega is the set of SPECIES present in the reference database, and
the laminar family F is the real NCBI clade structure above them.
"""
from __future__ import annotations
import numpy as np
from .tree import LaminarTree


def parse_nodes(path):
    """nodes.dmp -> {taxid: (parent, rank)}"""
    out = {}
    with open(path) as fh:
        for line in fh:
            f = [x.strip() for x in line.split("|")]
            out[int(f[0])] = (int(f[1]), f[2])
    return out


def parse_names(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            f = [x.strip() for x in line.split("|")]
            if len(f) > 3 and f[3] == "scientific name":
                out[int(f[0])] = f[1]
    return out


def build_frame(nodes, leaf_taxids):
    """Build the taxonomic frame: leaves = leaf_taxids, plus all their ancestors.

    Returns (tree, taxid_of_node, node_of_taxid).  Unary chains are NOT collapsed
    here -- run coherence.collapse_unary when the quantum layer needs it, so the
    classical layer keeps the real NCBI ranks for reporting.
    """
    keep = set()
    for t in leaf_taxids:
        u = t
        while True:
            keep.add(u)
            p = nodes[u][0]
            if p == u:
                break
            u = p
    # order: root first, then BFS, so LaminarTree's parent[0] == -1 holds
    root = 1
    order, queue = [], [root]
    children = {}
    for t in keep:
        p = nodes[t][0]
        if t != root:
            children.setdefault(p, []).append(t)
    for k in children:
        children[k].sort()
    while queue:
        v = queue.pop(0)
        order.append(v)
        queue.extend(children.get(v, []))
    idx = {t: i for i, t in enumerate(order)}
    parent = np.full(len(order), -1, dtype=int)
    for t in order:
        if t != root:
            parent[idx[t]] = idx[nodes[t][0]]
    return LaminarTree(parent), {i: t for t, i in idx.items()}, idx


def mass_from_kraken(kraken_output, node_of_taxid, tree, nodes=None):
    """Definition 4, applied to real Kraken 2 output.

    kraken_output: path to kraken2's per-read output (the default 5-column
    format).  Column 1 is 'C'/'U', column 2 the read id, column 3 the assigned
    taxid.  Unclassified reads (taxid 0) carry mass to the root = Omega.

    A taxid outside the frame (Kraken 2 can assign to a node we pruned) is
    walked up to the nearest ancestor that IS in the frame.  That is the
    conservative choice: it can only widen the interval, never narrow it.
    Returns (mass, n_reads, n_unclassified, assignment_rank_histogram).
    """
    counts = np.zeros(tree.M)
    n = nu = 0
    ranks = {}
    with open(kraken_output) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 3:
                continue
            n += 1
            tid = int(f[2])
            if tid == 0:
                counts[0] += 1
                nu += 1
                ranks["unclassified"] = ranks.get("unclassified", 0) + 1
                continue
            u = tid
            while u not in node_of_taxid:
                if nodes is None or nodes[u][0] == u:
                    u = 1
                    break
                u = nodes[u][0]
            counts[node_of_taxid[u]] += 1
            if nodes is not None:
                r = nodes.get(u, (u, "no rank"))[1]
                ranks[r] = ranks.get(r, 0) + 1
    m = counts / counts.sum() if counts.sum() else counts
    return m, n, nu, ranks


def lca_violations(kraken_output, reads, node_of_taxid, tree, nodes):
    """Count reads where the LCA property (Definition 5) actually FAILS.

    tau(r) must lie in Gamma(alpha(r)), i.e. the assigned node must be the true
    taxon's node or an ancestor of it.  Note the true taxon may itself be an
    INTERNAL node of the frame (a species with a sequenced subspecies), so
    testing membership of the assigned node's leaf set is wrong -- use the
    ancestor relation, which is what Definition 5 actually says.

    Returns (n_violating, n_total, {(true, assigned): count}).
    """
    truth = {rid: taxid for rid, _, taxid, _ in reads}
    anc_cache = {}
    viol = tot = 0
    pairs = {}
    with open(kraken_output) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 3:
                continue
            tot += 1
            tid = int(f[2])
            if tid == 0:                      # root: Omega contains everything
                continue
            u = tid
            while u not in node_of_taxid:
                if nodes[u][0] == u:
                    u = 1
                    break
                u = nodes[u][0]
            node = node_of_taxid[u]
            tnode = node_of_taxid[truth[f[1]]]
            if tnode not in anc_cache:
                anc_cache[tnode] = set(tree.ancestors(tnode, strict=True)) | {tnode}
            if node not in anc_cache[tnode]:
                viol += 1
                pairs[(truth[f[1]], u)] = pairs.get((truth[f[1]], u), 0) + 1
    return viol, tot, pairs


def true_composition(reads, node_of_taxid, tree):
    """p_R over leaves, in DFS leaf order -- the realised read composition."""
    counts = np.zeros(tree.M)
    for _, _, taxid, _ in reads:
        counts[node_of_taxid[taxid]] += 1
    p = counts / counts.sum() if counts.sum() else counts
    return p[tree.leaves]


def clade_composition(reads, node_of_taxid, tree):
    """p_R(A) for EVERY clade A -- Proposition 1 as stated."""
    counts = np.zeros(tree.M)
    for _, _, taxid, _ in reads:
        counts[node_of_taxid[taxid]] += 1
    tot = counts.sum()
    out = np.zeros(tree.M)
    for v in tree.postorder:
        out[v] = counts[v] + sum(out[c] for c in tree.children[v])
    return out / tot if tot else out
