"""Test helpers: write packs of the listed architectures, random and at their caps, and requests of the most rows."""
import json
import struct
from pathlib import Path

import numpy as np

from invoera.arch import features as F
from invoera.arch import gbt, seq
from invoera.arch.pack import FORMAT, PACK_FILE

MAX_PARAMS = 1 << 24                       # pack_max_params as the contract is to set it
MAX_ROWS = {"event": 9, "cont": 40, "rm_units": 39, "rm_lost": 1, "loss": 40}   # a case's most rows per head
MAX_PRODUCTS = 40
_DT = {np.dtype("<f4"): "F32", np.dtype("<f8"): "F64", np.dtype("<i4"): "I32"}


def pack_bytes(arch: str, tensors: dict) -> bytes:
    h, parts, at = {"__metadata__": {"format": FORMAT, "arch": arch}}, [], 0
    for name in sorted(tensors):
        a = np.ascontiguousarray(tensors[name])
        raw = a.tobytes()
        h[name] = {"dtype": _DT[a.dtype], "shape": list(a.shape), "data_offsets": [at, at + len(raw)]}
        parts.append(raw)
        at += len(raw)
    text = json.dumps(h, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + b"".join(parts)


def write_pack(folder: Path, arch: str, tensors: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / PACK_FILE).write_bytes(pack_bytes(arch, tensors))
    return folder


# -- cwm-gbt/1 -------------------------------------------------------------------------------------------------------
def tree(rng, leaves: int, depth: int = gbt.MAX_DEPTH, spine: bool = False):
    """(left, right, leaf of each slot) of one tree with this many leaves, nodes numbered as made (a child after its
    parent), no leaf deeper than depth splits; spine makes one path exactly depth splits long first."""
    left, right, ndepth = [], [], []
    slots = []                                         # (node, side)

    def add(parent, side):
        n = len(left)
        left.append(None), right.append(None)
        ndepth.append(1 if parent is None else ndepth[parent] + 1)
        if parent is not None:
            (left if side == 0 else right)[parent] = n
        slots.extend([(n, 0), (n, 1)])
        return n

    add(None, None)
    while len(left) < leaves - 1:
        if spine and len(left) < depth:
            k = max(range(len(slots)), key=lambda i: ndepth[slots[i][0]])
        else:
            ok = [i for i, (n, _) in enumerate(slots) if ndepth[n] < depth]
            k = ok[rng.integers(len(ok))]
        n, side = slots.pop(k)
        add(n, side)
    ids = rng.permutation(len(slots))
    for (n, side), i in zip(slots, ids):
        (left if side == 0 else right)[n] = -int(i) - 1
    return np.array(left, "<i4"), np.array(right, "<i4")


def gbt_tensors(rng, T: int, L: int, used_leaves=None, templates: int = 6, spine: bool = False) -> dict:
    """A random cwm-gbt/1 pack: every tree of a head shares one of a few shapes (used_leaves leaves of L), with its
    own features, thresholds and leaf values."""
    k = used_leaves or L
    shapes = [tree(rng, k, spine=spine and i == 0) for i in range(templates)]
    out = {}
    for h in F.HEAD_NAMES:
        O, Fh, N = F.OUTPUTS[h], F.FEATURES[h], L - 1
        pick = rng.integers(templates, size=(O, T))
        pick[0, 0] = 0
        left = np.zeros((O, T, N), "<i4")
        right = np.zeros((O, T, N), "<i4")
        for i, (lf, rt) in enumerate(shapes):
            left[pick == i, :k - 1], right[pick == i, :k - 1] = lf, rt
        used = np.zeros((O, T, N), bool)
        used[..., :k - 1] = True
        feature = np.where(used, rng.integers(Fh, size=(O, T, N)), -1).astype("<i4")
        threshold = np.where(used, rng.normal(size=(O, T, N)), 0.0).astype("<f8")
        leaf = np.zeros((O, T, L), "<f8")
        leaf[..., :k] = rng.normal(scale=0.1, size=(O, T, k))
        out.update({f"{h}.feature": feature, f"{h}.threshold": threshold, f"{h}.left": left, f"{h}.right": right,
                    f"{h}.leaf": leaf, f"{h}.bias": rng.normal(size=O).astype("<f8")})
    return out


def gbt_reference(tensors: dict, heads: dict) -> dict:
    """The trees walked one row, one tree at a time, in plain Python."""
    out = {}
    for h in F.HEAD_NAMES:
        x = heads[h]
        fe, th, lf, rt, lv, b = (tensors[f"{h}.{p}"] for p in gbt.PARTS)
        O, T, _ = fe.shape
        z = np.zeros((x.shape[0], O))
        for r in range(x.shape[0]):
            for o in range(O):
                acc = float(b[o])
                for t in range(T):
                    n = 0
                    while n >= 0:
                        n = int(lf[o, t, n] if x[r, fe[o, t, n]] <= th[o, t, n] else rt[o, t, n])
                    acc += float(lv[o, t, -n - 1])
                z[r, o] = acc
        out[h] = z
    return out


def gbt_worst_shape() -> tuple[int, int]:
    """The time-worst legal cwm-gbt/1 shape (a search over trees and leaves in the runner's environment): the most
    trees, and the most leaves the parameter cap then allows; with a path 16 splits deep in every tree and random
    thresholds, so the rows spread over the nodes."""
    T = gbt.MAX_TREES
    per = (MAX_PARAMS - sum(F.OUTPUTS.values())) // (sum(F.OUTPUTS.values()) * T)
    return T, min(gbt.MAX_LEAVES, (per + 4) // 5)


# -- cwm-seq/1 -------------------------------------------------------------------------------------------------------
def seq_tensors(rng, d: int, layers: int, H: int, scale: float = 0.1) -> dict:
    out = {}
    for name, shape in seq._shapes(d, layers, H).items():
        if name.endswith((".g",)):
            a = 1 + rng.normal(scale=0.05, size=shape)
        elif name.endswith(".in_scale"):
            a = rng.uniform(0.01, 1, size=shape)
        elif name.endswith(".in_shift"):
            a = rng.normal(scale=3, size=shape)                  # on the features' own scale
        else:
            a = rng.normal(scale=scale / np.sqrt(shape[0]) if len(shape) == 2 else scale, size=shape)
        out[name] = a.astype("<f4")
    return out


def seq_cap_hidden() -> int:
    return max(H for H in seq.HIDDEN if sum(int(np.prod(s)) for s in seq._shapes(256, 4, H).values()) <= MAX_PARAMS)


def seq_reference(tensors: dict, heads: dict, series, index) -> dict:
    """The same function in float64 with einsum, written apart from the module."""
    t = {k: v.astype(np.float64) for k, v in tensors.items()}
    d = t["enc.patch.w"].shape[1]
    L = len({k.split(".")[1] for k in t if k.split(".")[1].isdigit()})
    P = series.shape[0]

    def ln(x, g, b):
        m = x.mean(-1, keepdims=True)
        return (x - m) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * g + b

    x = np.einsum("ptc,cd->ptd", series.astype(np.float64).reshape(P, 26, 63), t["enc.patch.w"]) \
        + t["enc.patch.b"] + t["enc.pos"]
    for l in range(L):
        p = f"enc.{l}."
        y = ln(x, t[p + "ln1.g"], t[p + "ln1.b"])
        qkv = np.einsum("ptd,de->pte", y, t[p + "qkv.w"]) + t[p + "qkv.b"]
        q, k, v = np.split(qkv, 3, axis=-1)
        sp = lambda a: a.reshape(P, 26, 4, d // 4)
        q, k, v = sp(q), sp(k), sp(v)
        s = np.einsum("pihe,pjhe->phij", q, k) / np.sqrt(d // 4)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("phij,pjhe->pihe", s, v).reshape(P, 26, d)
        x = x + np.einsum("ptd,de->pte", o, t[p + "out.w"]) + t[p + "out.b"]
        y = ln(x, t[p + "ln2.g"], t[p + "ln2.b"])
        f = np.maximum(np.einsum("ptd,de->pte", y, t[p + "ff1.w"]) + t[p + "ff1.b"], 0)
        x = x + np.einsum("pte,ed->ptd", f, t[p + "ff2.w"]) + t[p + "ff2.b"]
    e = ln(x, t["enc.lnf.g"], t["enc.lnf.b"]).mean(1)
    c = e.mean(0)
    out = {"embed": e}
    for h in F.HEAD_NAMES:
        xs = (heads[h] - t[f"{h}.in_shift"]) * t[f"{h}.in_scale"]
        ep = np.array([e[i] if i >= 0 else np.zeros(d) for i in index[h]]).reshape(len(xs), d)
        z = np.concatenate([xs, ep, np.tile(c, (len(xs), 1))], 1)
        z = np.maximum(z @ t[f"{h}.w1"] + t[f"{h}.b1"], 0)
        z = np.maximum(z @ t[f"{h}.w2"] + t[f"{h}.b2"], 0)
        out[h] = z @ t[f"{h}.w3"] + t[f"{h}.b3"]
    return out


# -- requests --------------------------------------------------------------------------------------------------------
def random_request(rng, rows=None, P: int = MAX_PRODUCTS):
    """(heads, series, index) as decode_request gives them, with random values in the features' ranges."""
    rows = rows or MAX_ROWS
    heads = {h: np.where(rng.random((rows[h], F.FEATURES[h])) < 0.1, F.NA,
                         rng.normal(scale=3, size=(rows[h], F.FEATURES[h]))) for h in F.HEAD_NAMES}
    s = rng.normal(size=(P, F.SERIES_DAYS, F.SERIES_CHANNELS)).astype("<f4")
    s[:, :20] = 0
    index = {h: rng.integers(-1 if h == "event" else 0, P, size=rows[h]).astype("<i4") for h in F.HEAD_NAMES}
    return heads, s, index
