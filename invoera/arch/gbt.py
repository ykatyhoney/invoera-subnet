"""cwm-gbt/1: boosted trees stored as arrays, evaluated by our code.

A boosted-tree model from a common library enters as it is.

For each head h of invoera.arch.features.HEADS (F_h features, O_h outputs), with T_h trees per output and L_h leaves
per tree read from the shapes (1 <= T_h <= MAX_TREES, 2 <= L_h <= MAX_LEAVES), the pack holds five tensors:

  h.feature    I32 [O_h, T_h, L_h - 1]  the feature an inner node splits on: in [0, F_h) for a used node, -1 for an
                                        unused one
  h.threshold  F64 [O_h, T_h, L_h - 1]  go left when x[feature] <= threshold; |v| <= 1e12, 0 where unused
  h.left       I32 [O_h, T_h, L_h - 1]  a child >= 0 is an inner node with an index greater than its parent's; a
  h.right                               child < 0 is leaf -child - 1 (< L_h); 0 where unused
  h.leaf       F64 [O_h, T_h, L_h]      a leaf's value; |v| <= 1e6, 0 where unused
  h.bias       F64 [O_h]                |v| <= 1e6

25 tensors, no other. Node 0 of every tree is used. The used nodes and leaves of a tree are exactly those reached
from node 0, each reached once, at most MAX_DEPTH splits deep; a node is used if and only if its feature is not -1
(numpy would read -1 as the last column without an error, so a reached node marked -1 is refused, and so is an
unreached node with a feature). A tree of one leaf has no form here: its value belongs in the bias.

Output: z[r, o] = bias[o] + the leaf of tree 0 + the leaf of tree 1 + ..., added in tree order in float64. Every
step is an element-wise IEEE operation, so the bytes are the same on any x86-64 and any thread count.
"""
from __future__ import annotations

import hashlib

import numpy as np

from invoera.arch.features import FEATURES, HEAD_NAMES, OUTPUTS
from invoera.arch.pack import PackError

ID = "cwm-gbt/1"
SERIES = False                  # the request holds no history
MAX_TREES = 1000                # keeps a pack's case within the capacity plan's budget: the time-worst legal shape
                                # (a search in the runner's environment) was 4,000 trees x 65 leaves at 0.33/0.36/0.44
                                # CPU-s per case (min/median/max), and is about 0.16 s at 1,000 trees
MAX_LEAVES = 256
MAX_DEPTH = 16
THRESHOLD_BOUND = 1e12
LEAF_BOUND = 1e6
PARTS = ("feature", "threshold", "left", "right", "leaf", "bias")

SPEC = (
    "cwm-gbt/1\n"
    "heads " + " ".join(f"{h}:{FEATURES[h]}:{OUTPUTS[h]}" for h in HEAD_NAMES) + "\n"
    "h.feature I32 [O,T,L-1] in [0,F) used, -1 unused\n"
    "h.threshold F64 [O,T,L-1] 1e12, 0 unused\n"
    "h.left h.right I32 [O,T,L-1] child>parent or leaf -c-1<L, 0 unused\n"
    "h.leaf F64 [O,T,L] 1e6, 0 unused\n"
    "h.bias F64 [O] 1e6\n"
    f"T 1..{MAX_TREES} L 2..{MAX_LEAVES} depth<={MAX_DEPTH} node 0 used, used <=> reached once <=> feature>=0\n"
    "left when x[feature]<=threshold; z = bias + leaves in tree order, float64\n"
).encode()
SPEC_SHA256 = hashlib.sha256(SPEC).hexdigest()

__all__ = ["ID", "MAX_DEPTH", "MAX_LEAVES", "MAX_TREES", "SERIES", "SPEC", "SPEC_SHA256", "Model", "build",
           "forward", "layout"]


def _refuse(text: str):
    raise PackError("layout", f"{ID}: {text}")


def layout(tensors) -> dict:
    """The bound of each tensor from names, dtypes and shapes only, or PackError("layout")."""
    want = {f"{h}.{p}" for h in HEAD_NAMES for p in PARTS}
    if set(tensors) != want:
        _refuse("the tensors must be exactly the five of each head and the biases")
    bounds = {}
    for h in HEAD_NAMES:
        t = {p: tensors[f"{h}.{p}"] for p in PARTS}
        if any(t[p][0] != "I32" for p in ("feature", "left", "right")) \
                or any(t[p][0] != "F64" for p in ("threshold", "leaf", "bias")):
            _refuse("a tensor of the wrong dtype")
        shape = t["feature"][1]
        if len(shape) != 3:
            _refuse("node tensors are [outputs, trees, leaves - 1]")
        O, T, N = shape
        if O != OUTPUTS[h] or not 1 <= T <= MAX_TREES or not 1 <= N <= MAX_LEAVES - 1:
            _refuse("outputs, trees or leaves outside their bounds")
        if any(t[p][1] != (O, T, N) for p in ("threshold", "left", "right")) or t["leaf"][1] != (O, T, N + 1) \
                or t["bias"][1] != (O,):
            _refuse("the tensors of a head disagree on their sizes")
        bounds.update({f"{h}.feature": None, f"{h}.left": None, f"{h}.right": None,
                       f"{h}.threshold": THRESHOLD_BOUND, f"{h}.leaf": LEAF_BOUND, f"{h}.bias": LEAF_BOUND})
    return bounds


class Model:
    """A checked cwm-gbt/1 pack: per head, its arrays (read-only views of the pack)."""

    def __init__(self, heads: dict):
        self.heads = heads


def _structure(h: str, feature, threshold, left, right, leaf) -> None:
    """Every tree at once, level by level from node 0: children in range and below their parent, each node and leaf
    reached at most once, depth at most MAX_DEPTH, and used <=> reached <=> feature >= 0."""
    O, T, N = feature.shape
    L = N + 1
    trees = O * T
    lf, rt = left.reshape(trees, N).astype(np.int64), right.reshape(trees, N).astype(np.int64)
    node_hits = np.zeros((trees, N), dtype=np.int64)
    leaf_hits = np.zeros((trees, L), dtype=np.int64)
    tree, node = np.arange(trees), np.zeros(trees, dtype=np.int64)
    for _ in range(MAX_DEPTH):
        np.add.at(node_hits, (tree, node), 1)
        if (node_hits[tree, node] > 1).any():           # at once: a shared child would double the next level
            _refuse(f"a {h} node or leaf reached twice")
        nt, nn = [], []
        for child in (lf[tree, node], rt[tree, node]):
            inner = child >= 0
            if (child[inner] <= node[inner]).any() or (child[inner] >= N).any():
                _refuse(f"a {h} child node out of order or out of range")
            lv = -child[~inner] - 1
            if (lv >= L).any():
                _refuse(f"a {h} leaf out of range")
            np.add.at(leaf_hits, (tree[~inner], lv), 1)
            nt.append(tree[inner])
            nn.append(child[inner])
        tree, node = np.concatenate(nt), np.concatenate(nn)
        if not tree.size:
            break
    else:
        if tree.size:
            _refuse(f"a {h} tree deeper than {MAX_DEPTH} splits")
    if (node_hits > 1).any() or (leaf_hits > 1).any():
        _refuse(f"a {h} node or leaf reached twice")
    used = node_hits.reshape(O, T, N) == 1
    f = feature.astype(np.int64)
    if (f[used] < 0).any() or (f[used] >= FEATURES[h]).any():
        _refuse(f"a used {h} node without a feature in range")
    if (f[~used] != -1).any():
        _refuse(f"an unused {h} node with a feature")
    if (threshold[~used] != 0).any() or (left[~used] != 0).any() or (right[~used] != 0).any():
        _refuse(f"an unused {h} node that is not all zeros")
    if (leaf[leaf_hits.reshape(O, T, L) == 0] != 0).any():
        _refuse(f"an unused {h} leaf that is not zero")


def build(tensors) -> Model:
    """The model of a loaded pack's tensors (a layout() pack), or PackError("layout") for a structure it refuses."""
    heads = {}
    for h in HEAD_NAMES:
        t = {p: tensors[f"{h}.{p}"] for p in PARTS}
        _structure(h, t["feature"], t["threshold"], t["left"], t["right"], t["leaf"])
        heads[h] = t
    return Model(heads)


def _head(t: dict, x: np.ndarray) -> np.ndarray:
    O, T, N = t["feature"].shape
    R = x.shape[0]
    K = O * T
    feat, thr = t["feature"].reshape(-1), t["threshold"].reshape(-1)
    lf, rt = t["left"].reshape(-1), t["right"].reshape(-1)
    xt = np.ascontiguousarray(x.T).reshape(-1)            # x[r, f] at f * R + r
    base = (np.arange(K, dtype=np.int64) * N)[:, None]
    col = np.arange(R, dtype=np.int64)[None, :]
    s = np.zeros((K, R), dtype=np.int64)                  # >= 0 an inner node, < 0 a leaf (-s - 1)
    for _ in range(MAX_DEPTH):
        inner = s >= 0
        if not inner.any():
            break
        at = base + np.where(inner, s, 0)
        go = xt.take(feat.take(at) * R + col) <= thr.take(at)
        s = np.where(inner, np.where(go, lf.take(at), rt.take(at)), s)
    vals = t["leaf"].reshape(-1).take((np.arange(K, dtype=np.int64) * (N + 1))[:, None] - s - 1).reshape(O, T, R)
    acc = np.concatenate([np.broadcast_to(t["bias"][:, None, None], (O, 1, R)), vals], axis=1)
    return np.add.accumulate(acc, axis=1)[:, -1, :].T.copy()     # in tree order, one addition at a time


def forward(model: Model, heads: dict, series=None, index=None) -> dict:
    """{head: float64 [rows, O_h]} for the request's rows ({head: float64 [rows, F_h]}); the series is not read."""
    return {h: _head(model.heads[h], np.asarray(heads[h], dtype=np.float64)) for h in HEAD_NAMES}
