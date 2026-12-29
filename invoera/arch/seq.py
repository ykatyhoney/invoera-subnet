"""cwm-seq/1: a small patch transformer over each product's daily history, with an MLP per head. All float32.

Sizes read from the shapes: d in DIMS, 1 <= layers <= MAX_LAYERS, H in HIDDEN. The series of a request
(invoera.arch.features.series, [P, 182, 9]) is cut into PATCHES patches of PATCH_DAYS days x 9 channels (63 numbers,
day by day). Tensors (l = 0 .. layers - 1, h a head of invoera.arch.features.HEADS with F_h features, O_h outputs):

  enc.patch.w [63, d]   enc.patch.b [d]   enc.pos [26, d]
  enc.l.ln1.g, enc.l.ln1.b, enc.l.ln2.g, enc.l.ln2.b [d]
  enc.l.qkv.w [d, 3d]   enc.l.qkv.b [3d]   enc.l.out.w [d, d]   enc.l.out.b [d]
  enc.l.ff1.w [d, 4d]   enc.l.ff1.b [4d]   enc.l.ff2.w [4d, d]   enc.l.ff2.b [d]
  enc.lnf.g, enc.lnf.b [d]
  h.in_shift, h.in_scale [F_h]
  h.w1 [F_h + 2d, H]  h.b1 [H]  h.w2 [H, H]  h.b2 [H]  h.w3 [H, O_h]  h.b3 [O_h]

Bounds: |in_shift| <= 1e9, |in_scale| <= 1e6, every other value <= 1e4 in size.

Forward: tokens = patches @ patch.w + patch.b + pos; each layer, pre-norm, x += attention(ln1(x)), x += ff(ln2(x)),
attention with HEADS_ATTN heads over the 26 tokens of one product (no mask; the history's mask channel tells padding
apart), softmax with its maximum subtracted, ff = relu(x @ ff1.w + ff1.b) @ ff2.w + ff2.b; LayerNorm eps 1e-5. The
product's embedding e_p is the mean over its tokens of lnf(x); the shop's context c is the mean of e_p over the
products. A row of head h reads [(x - in_shift) * in_scale, e_p of its product (zeros for a row about none), c],
then relu(. @ w1 + b1), relu(. @ w2 + b2), . @ w3 + b3: O_h outputs, returned as float64.

Matrix products go through numpy's BLAS: the bytes are the same only under one thread and one kernel, which the
runner pins (its machine class); the tests pin this code to an independent float64 reference to 1e-4.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

from invoera.arch.features import FEATURES, HEAD_NAMES, OUTPUTS, SERIES_CHANNELS, SERIES_DAYS
from invoera.arch.pack import PackError

ID = "cwm-seq/1"
SERIES = True                   # the request holds the history and each row's product
DIMS = (32, 64, 128, 256)
HIDDEN = (64, 128, 256, 512, 1024)
MAX_LAYERS = 4
HEADS_ATTN = 4
PATCH_DAYS = 7
PATCHES = SERIES_DAYS // PATCH_DAYS
PATCH = PATCH_DAYS * SERIES_CHANNELS
EPS = np.float32(1e-5)
SHIFT_BOUND, SCALE_BOUND, WEIGHT_BOUND = 1e9, 1e6, 1e4
F32 = np.float32

SPEC = (
    "cwm-seq/1\n"
    "heads " + " ".join(f"{h}:{FEATURES[h]}:{OUTPUTS[h]}" for h in HEAD_NAMES) + "\n"
    f"series {SERIES_DAYS}x{SERIES_CHANNELS} patches {PATCHES}x{PATCH_DAYS} d {DIMS} layers 1..{MAX_LAYERS} "
    f"H {HIDDEN} attention heads {HEADS_ATTN} F32 all\n"
    "enc.patch.w [63,d] enc.patch.b [d] enc.pos [26,d]\n"
    "enc.l.ln1.g/b enc.l.ln2.g/b [d] enc.l.qkv.w [d,3d] .b [3d] enc.l.out.w [d,d] .b [d] "
    "enc.l.ff1.w [d,4d] .b [4d] enc.l.ff2.w [4d,d] .b [d] enc.lnf.g/b [d]\n"
    "h.in_shift h.in_scale [F] h.w1 [F+2d,H] h.b1 [H] h.w2 [H,H] h.b2 [H] h.w3 [H,O] h.b3 [O]\n"
    "bounds in_shift 1e9 in_scale 1e6 other 1e4\n"
    "pre-norm, eps 1e-5, relu, softmax minus max, e_p = mean lnf over tokens, c = mean e_p, "
    "row = [(x-shift)*scale, e_p or 0, c] -> relu w1 -> relu w2 -> w3, float64 out\n"
).encode()
SPEC_SHA256 = hashlib.sha256(SPEC).hexdigest()

__all__ = ["DIMS", "HIDDEN", "ID", "MAX_LAYERS", "SERIES", "SPEC", "SPEC_SHA256", "Model", "build", "forward",
           "layout"]

_LAYER = re.compile(r"enc\.([0-9])\.")


def _refuse(text: str):
    raise PackError("layout", f"{ID}: {text}")


def _names(layers: int) -> set:
    out = {"enc.patch.w", "enc.patch.b", "enc.pos", "enc.lnf.g", "enc.lnf.b"}
    for l in range(layers):
        out |= {f"enc.{l}.{p}" for p in ("ln1.g", "ln1.b", "ln2.g", "ln2.b", "qkv.w", "qkv.b", "out.w", "out.b",
                                         "ff1.w", "ff1.b", "ff2.w", "ff2.b")}
    for h in HEAD_NAMES:
        out |= {f"{h}.{p}" for p in ("in_shift", "in_scale", "w1", "b1", "w2", "b2", "w3", "b3")}
    return out


def _shapes(d: int, layers: int, H: int) -> dict:
    s = {"enc.patch.w": (PATCH, d), "enc.patch.b": (d,), "enc.pos": (PATCHES, d), "enc.lnf.g": (d,),
         "enc.lnf.b": (d,)}
    for l in range(layers):
        s.update({f"enc.{l}.ln1.g": (d,), f"enc.{l}.ln1.b": (d,), f"enc.{l}.ln2.g": (d,), f"enc.{l}.ln2.b": (d,),
                  f"enc.{l}.qkv.w": (d, 3 * d), f"enc.{l}.qkv.b": (3 * d,), f"enc.{l}.out.w": (d, d),
                  f"enc.{l}.out.b": (d,), f"enc.{l}.ff1.w": (d, 4 * d), f"enc.{l}.ff1.b": (4 * d,),
                  f"enc.{l}.ff2.w": (4 * d, d), f"enc.{l}.ff2.b": (d,)})
    for h in HEAD_NAMES:
        F, O = FEATURES[h], OUTPUTS[h]
        s.update({f"{h}.in_shift": (F,), f"{h}.in_scale": (F,), f"{h}.w1": (F + 2 * d, H), f"{h}.b1": (H,),
                  f"{h}.w2": (H, H), f"{h}.b2": (H,), f"{h}.w3": (H, O), f"{h}.b3": (O,)})
    return s


def sizes(tensors) -> tuple[int, int, int]:
    """(d, layers, H) as the shapes give them; not checked."""
    layers = len({m.group(1) for m in map(_LAYER.match, tensors) if m})
    return tensors["enc.patch.w"][1][1], layers, tensors[f"{HEAD_NAMES[0]}.w1"][1][1]


def layout(tensors) -> dict:
    """The bound of each tensor from names, dtypes and shapes only, or PackError("layout")."""
    if "enc.patch.w" not in tensors or f"{HEAD_NAMES[0]}.w1" not in tensors \
            or len(tensors["enc.patch.w"][1]) != 2 or len(tensors[f"{HEAD_NAMES[0]}.w1"][1]) != 2:
        _refuse("the tensors must be exactly those of its sizes")
    d, layers, H = sizes(tensors)
    if d not in DIMS or H not in HIDDEN or not 1 <= layers <= MAX_LAYERS:
        _refuse("d, layers or H outside their sets")
    want = _shapes(d, layers, H)
    if set(tensors) != set(want):
        _refuse("the tensors must be exactly those of its sizes")
    for name, (dtype, shape) in tensors.items():
        if dtype != "F32" or tuple(shape) != want[name]:
            _refuse("a tensor of the wrong dtype or shape")
    return {name: SHIFT_BOUND if name.endswith(".in_shift") else SCALE_BOUND if name.endswith(".in_scale")
            else WEIGHT_BOUND for name in tensors}


class Model:
    """A checked cwm-seq/1 pack: its tensors (read-only views) and sizes."""

    def __init__(self, tensors, d: int, layers: int, H: int):
        self.t, self.d, self.layers, self.H = tensors, d, layers, H


def build(tensors) -> Model:
    """The model of a loaded pack's tensors (a layout() pack). Every value was checked by the reader; there is no
    index tensor, so there is nothing more to refuse."""
    shapes = {n: (("F32"), a.shape) for n, a in tensors.items()}
    d, layers, H = sizes(shapes)
    return Model(tensors, d, layers, H)


def _ln(x, g, b):
    m = x.mean(-1, keepdims=True, dtype=F32)
    v = ((x - m) ** 2).mean(-1, keepdims=True, dtype=F32)
    return (x - m) / np.sqrt(v + EPS) * g + b


def embed(model: Model, series: np.ndarray) -> np.ndarray:
    """float32 [P, d]: each product's embedding from its history."""
    t, d = model.t, model.d
    P = series.shape[0]
    x = np.ascontiguousarray(series, dtype=F32).reshape(P, PATCHES, PATCH) @ t["enc.patch.w"] \
        + t["enc.patch.b"] + t["enc.pos"]
    dh = d // HEADS_ATTN
    scale = F32(1 / np.sqrt(dh))
    for l in range(model.layers):
        p = f"enc.{l}."
        y = _ln(x, t[p + "ln1.g"], t[p + "ln1.b"])
        qkv = y @ t[p + "qkv.w"] + t[p + "qkv.b"]                                       # [P, 26, 3d]
        q, k, v = (qkv[..., i * d:(i + 1) * d].reshape(P, PATCHES, HEADS_ATTN, dh).transpose(0, 2, 1, 3)
                   for i in range(3))
        a = (q @ k.transpose(0, 1, 3, 2)) * scale                                       # [P, 4, 26, 26]
        a = np.exp(a - a.max(-1, keepdims=True))
        a = a / a.sum(-1, keepdims=True, dtype=F32)
        o = (a @ v).transpose(0, 2, 1, 3).reshape(P, PATCHES, d)
        x = x + (o @ t[p + "out.w"] + t[p + "out.b"])
        y = _ln(x, t[p + "ln2.g"], t[p + "ln2.b"])
        x = x + (np.maximum(y @ t[p + "ff1.w"] + t[p + "ff1.b"], F32(0)) @ t[p + "ff2.w"] + t[p + "ff2.b"])
    return _ln(x, t["enc.lnf.g"], t["enc.lnf.b"]).mean(1, dtype=F32)


def forward(model: Model, heads: dict, series: np.ndarray, index: dict) -> dict:
    """{head: float64 [rows, O_h]} for the request's rows, series and each row's product index (-1 none)."""
    t, d = model.t, model.d
    e = embed(model, series)
    c = e.mean(0, dtype=F32) if e.shape[0] else np.zeros(d, F32)
    e0 = np.concatenate([e, np.zeros((1, d), F32)])                                   # index -1 reads the zeros
    out = {}
    for h in HEAD_NAMES:
        x = np.asarray(heads[h], dtype=np.float64).astype(F32)
        R = x.shape[0]
        z = np.concatenate([(x - t[f"{h}.in_shift"]) * t[f"{h}.in_scale"], e0[np.asarray(index[h], np.int64)],
                            np.broadcast_to(c, (R, d))], axis=1)
        z = np.maximum(z @ t[f"{h}.w1"] + t[f"{h}.b1"], F32(0))
        z = np.maximum(z @ t[f"{h}.w2"] + t[f"{h}.b2"], F32(0))
        out[h] = (z @ t[f"{h}.w3"] + t[f"{h}.b3"]).astype(np.float64)
    return out
