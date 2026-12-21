"""Laminar (taxonomic) tree structures. Classical layer -- no quantum here."""
from __future__ import annotations
import numpy as np


class LaminarTree:
    """Rooted tree over a taxonomy. Nodes 0..M-1 in BFS order, root = 0.

    Supports arbitrary arity (real taxonomies multifurcate). The quantum
    encodings in encoding.py require a *binary* tree -- use binarize().
    """

    def __init__(self, parent: np.ndarray):
        parent = np.asarray(parent, dtype=int)
        assert parent[0] == -1, "node 0 must be the root"
        self.parent = parent
        M = len(parent)
        self.M = M
        self.children = [[] for _ in range(M)]
        for v in range(1, M):
            self.children[parent[v]].append(v)
        self.children = [np.array(c, dtype=int) for c in self.children]
        self.is_leaf = np.array([len(c) == 0 for c in self.children])
        self.depth = np.zeros(M, dtype=int)
        for v in range(1, M):
            self.depth[v] = self.depth[parent[v]] + 1
        self.D = int(self.depth.max())
        self.preorder = self._preorder()
        self.postorder = self.preorder[::-1].copy()
        # DFS (preorder) leaf order -- this is the FRAME REGISTER indexing.
        # Clades are contiguous intervals in this order, for ANY arity.
        self.leaves = np.array([v for v in self.preorder if self.is_leaf[v]], dtype=int)
        self.leaf_pos = {int(v): i for i, v in enumerate(self.leaves)}
        self.n = len(self.leaves)
        # |A| = number of leaves under A
        self.size = np.zeros(M, dtype=int)
        for v in self.postorder:
            self.size[v] = 1 if self.is_leaf[v] else sum(self.size[c] for c in self.children[v])

    def _preorder(self):
        order, stack = [], [0]
        while stack:
            v = stack.pop()
            order.append(v)
            stack.extend(self.children[v][::-1])
        return np.array(order, dtype=int)

    def path(self, v) -> list[int]:
        """Child-index path from root to v (0-based sibling index per level)."""
        out = []
        while self.parent[v] >= 0:
            p = self.parent[v]
            out.append(int(np.flatnonzero(self.children[p] == v)[0]))
            v = p
        return out[::-1]

    def ancestors(self, v, strict=True) -> list[int]:
        out, u = [], (self.parent[v] if strict else v)
        while u >= 0:
            out.append(int(u))
            u = self.parent[u]
        return out

    def descendants(self, v, strict=True) -> list[int]:
        out, stack = [], list(self.children[v])
        if not strict:
            out.append(int(v))
        while stack:
            u = stack.pop()
            out.append(int(u))
            stack.extend(self.children[u])
        return out

    def leaf_set(self, v) -> list[int]:
        return [u for u in self.descendants(v, strict=False) if self.is_leaf[u]]

    @staticmethod
    def perfect_binary(D: int) -> "LaminarTree":
        """Perfect binary tree of depth D: 2^D leaves, 2^(D+1)-1 nodes."""
        M = 2 ** (D + 1) - 1
        parent = np.full(M, -1, dtype=int)
        for v in range(1, M):
            parent[v] = (v - 1) // 2
        return LaminarTree(parent)


def binarize_huffman(tree: LaminarTree, weight: np.ndarray):
    """Canonical binarisation of a multifurcating taxonomy.

    At each node, repeatedly merge the two lightest children under a dummy
    node (Huffman).  Frequent taxa therefore get SHORT paths, so circuit
    depth tracks the entropy of the composition rather than the arity of the
    taxonomy.  Deterministic given `weight`; ties broken by original index.

    Returns (binary_tree, node_map) with node_map[old_node] = new_node.
    Dummy nodes carry no mass and are not in node_map.
    """
    w = np.asarray(weight, float) + 1e-15
    # subtree weights, so a heavy clade is not buried behind a dummy
    W = np.zeros(tree.M)
    for v in tree.postorder:
        W[v] = w[v] + sum(W[c] for c in tree.children[v])

    parent, is_dummy, node_map = [-1], [False], {0: 0}
    stack = [(0, 0)]
    while stack:
        old, new = stack.pop()
        ch = list(tree.children[old])
        if not ch:
            continue
        # allocate one new node per real child
        slot = {}
        for c in ch:
            parent.append(-2); is_dummy.append(False)   # parent fixed below
            slot[c] = len(parent) - 1
            node_map[c] = slot[c]
        items = [(W[c], int(c), slot[c]) for c in ch]
        while len(items) > 2:
            items.sort(key=lambda t: (t[0], t[1]))
            (w1, c1, s1), (w2, c2, s2) = items[0], items[1]
            parent.append(-2); is_dummy.append(True)
            d = len(parent) - 1
            parent[s1] = d; parent[s2] = d
            items = items[2:] + [(w1 + w2, min(c1, c2), d)]
        for _, _, s in items:
            parent[s] = new
        for c in ch:
            stack.append((c, slot[c]))

    # nodes were appended out of BFS order; relabel by BFS to satisfy LaminarTree
    parent = np.array(parent)
    assert (parent[1:] >= 0).all(), "unassigned parent"
    order, queue = [], [0]
    child_of = {i: [] for i in range(len(parent))}
    for v in range(1, len(parent)):
        child_of[parent[v]].append(v)
    while queue:
        v = queue.pop(0); order.append(v); queue.extend(child_of[v])
    relab = {old: i for i, old in enumerate(order)}
    new_parent = np.full(len(parent), -1, dtype=int)
    for old in order[1:]:
        new_parent[relab[old]] = relab[parent[old]]
    bt = LaminarTree(new_parent)
    bt.is_dummy = np.array([is_dummy[o] for o in order])
    return bt, {k: relab[v] for k, v in node_map.items()}
