"""invoera.arch.gbt, invoera.arch.seq and invoera.arch.listed: the listed architectures, their checks and forward."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_packs as AP  # noqa: E402

from invoera.arch import features as F  # noqa: E402
from invoera.arch import gbt, listed, seq  # noqa: E402
from invoera.arch.pack import PackError, load_pack  # noqa: E402
from invoera.commitment import pack_digest  # noqa: E402

LISTED = {gbt.ID: gbt, seq.ID: seq}
ROOT = Path(__file__).resolve().parents[1]
GBT_SPEC = "d1655e603ce2339bfdf50a57703470451557c0a99c6cf3492013e7b00510594f"          # pinned below
SEQ_SPEC = "5f71a724d3d6be27cd4ebc7bf645c6c5c0d32cf76cf13f3535e4d2c8f5549273"


def load(folder, **kw):
    return listed.load(folder, digest=kw.get("digest") or file_digest(folder), max_bytes=1 << 30,
                       max_params=AP.MAX_PARAMS, listed=LISTED)


def file_digest(folder):
    data = (folder / "model.safetensors").read_bytes()
    return pack_digest([["model.safetensors", hashlib.sha256(data).hexdigest(), len(data)]])


def refused(tmp_path, arch, tensors, code="layout", match=None):
    folder = AP.write_pack(tmp_path / "bad", arch, tensors)
    with pytest.raises(PackError) as e:
        listed.load(folder, digest=file_digest(folder), max_bytes=1 << 30, max_params=AP.MAX_PARAMS, listed=LISTED)
    assert e.value.code == code, e.value
    if match:
        assert match in e.value.text, e.value.text


# -- the contract's pairs --------------------------------------------------------------------------------------------
def test_the_specs_are_pinned():
    """A change to an architecture's spec is a new architecture version: a new id and a new contract pair."""
    assert gbt.SPEC_SHA256 == GBT_SPEC and seq.SPEC_SHA256 == SEQ_SPEC
    assert listed.MODULES == LISTED


def test_check_listed():
    pairs = [[gbt.ID, gbt.SPEC_SHA256], [seq.ID, seq.SPEC_SHA256]]
    assert listed.check_listed(pairs) == LISTED
    assert listed.check_listed(pairs[:1]) == {gbt.ID: gbt}
    for bad in ([], pairs * 5, [pairs[0], pairs[0]], [[gbt.ID, seq.SPEC_SHA256]], [["cwm-gbt/2", gbt.SPEC_SHA256]],
                [[gbt.ID, gbt.SPEC_SHA256.upper()]], [[gbt.ID]], [(gbt.ID, gbt.SPEC_SHA256)], "x", None):
        with pytest.raises(ValueError):
            listed.check_listed(bad)


def test_at_most_eight_architectures(monkeypatch):
    class Fake:
        def __init__(self, i):
            self.ID, self.SPEC_SHA256 = f"fake/{i}", hashlib.sha256(bytes([i])).hexdigest()
    fakes = {f.ID: f for f in map(Fake, range(9))}
    monkeypatch.setattr(listed, "MODULES", fakes)
    pairs = [[f.ID, f.SPEC_SHA256] for f in fakes.values()]
    assert len(listed.check_listed(pairs[:8])) == 8
    with pytest.raises(ValueError, match="1 to 8"):
        listed.check_listed(pairs)


def test_the_receipt_digest_is_compared_before_the_model_is_built(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    folder = AP.write_pack(tmp_path / "p", gbt.ID, AP.gbt_tensors(rng, 3, 8))
    built = []
    real = gbt.build
    monkeypatch.setattr(gbt, "build", lambda t: built.append(1) or real(t))
    with pytest.raises(PackError) as e:
        load(folder, digest="a" * 64)
    assert e.value.code == "read" and built == []
    assert load(folder).pack.arch == gbt.ID and built == [1]
    with pytest.raises(RuntimeError):
        listed.load(folder, digest="A" * 64, max_bytes=1 << 30, max_params=AP.MAX_PARAMS, listed=LISTED)


def test_an_architecture_not_listed_this_week_is_refused(tmp_path):
    rng = np.random.default_rng(2)
    folder = AP.write_pack(tmp_path / "p", seq.ID, AP.seq_tensors(rng, 32, 1, 64))
    with pytest.raises(PackError) as e:
        listed.load(folder, digest="0" * 64, max_bytes=1 << 30, max_params=AP.MAX_PARAMS, listed={gbt.ID: gbt})
    assert e.value.code == "arch"


# -- cwm-gbt/1 -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T, L, used", [(1, 2, None), (4, 8, None), (3, 32, 9), (2, 256, 256)])
def test_gbt_forward_is_the_trees_walked_one_by_one(tmp_path, T, L, used):
    rng = np.random.default_rng(T * 1000 + L)
    t = AP.gbt_tensors(rng, T, L, used_leaves=used)
    m = load(AP.write_pack(tmp_path / "p", gbt.ID, t))
    heads, _, _ = AP.random_request(rng, rows={"event": 5, "cont": 3, "rm_units": 0, "rm_lost": 1, "loss": 4})
    got = gbt.forward(m.model, heads)
    want = AP.gbt_reference(t, heads)
    for h in F.HEAD_NAMES:
        assert got[h].dtype == np.float64 and got[h].shape == (heads[h].shape[0], F.OUTPUTS[h])
        assert got[h].tobytes() == want[h].tobytes()            # the same additions in the same order


def test_gbt_splits_go_left_on_equal():
    rng = np.random.default_rng(3)
    t = AP.gbt_tensors(rng, 1, 2)
    for h in F.HEAD_NAMES:
        t[f"{h}.feature"][:] = 0
        t[f"{h}.threshold"][:] = 1.5
        t[f"{h}.left"][:], t[f"{h}.right"][:] = -1, -2
        t[f"{h}.leaf"][:] = [10.0, 20.0]
        t[f"{h}.bias"][:] = 0
    m = gbt.build(t)
    x = {h: np.zeros((3, F.FEATURES[h])) for h in F.HEAD_NAMES}
    for h in F.HEAD_NAMES:
        x[h][:, 0] = [1.5, np.nextafter(1.5, 2), -9]
    out = gbt.forward(m, x)
    assert out["event"][:, 0].tolist() == [10.0, 20.0, 10.0]


def _one_tree(L, left, right, feature=None, leaf=None):
    """A gbt pack whose every tree is this one tree."""
    rng = np.random.default_rng(4)
    t = AP.gbt_tensors(rng, 1, L)
    N = L - 1
    for h in F.HEAD_NAMES:
        O = F.OUTPUTS[h]
        lf, rt = np.zeros(N, "<i4"), np.zeros(N, "<i4")
        lf[:len(left)], rt[:len(right)] = left, right
        t[f"{h}.left"] = np.broadcast_to(lf, (O, 1, N)).copy()
        t[f"{h}.right"] = np.broadcast_to(rt, (O, 1, N)).copy()
        fe = np.full(N, -1, "<i4")
        fe[:len(left)] = 0
        if feature is not None:
            fe[:] = feature
        t[f"{h}.feature"] = np.broadcast_to(fe, (O, 1, N)).copy()
        th = np.zeros(N)
        th[:len(left)] = 0.5
        t[f"{h}.threshold"] = np.broadcast_to(th, (O, 1, N)).copy()
        lv = np.zeros(L)
        lv[:len(left) + 1] = 1.0
        if leaf is not None:
            lv[:] = leaf
        t[f"{h}.leaf"] = np.broadcast_to(lv, (O, 1, L)).copy()
    return t


def _chain(splits):
    """A tree of `splits` inner nodes in a chain down the left: depth = splits."""
    left = [n + 1 for n in range(splits - 1)] + [-1]
    right = [-(n + 2) for n in range(splits)]
    return left, right


def test_gbt_depth_16_is_allowed_and_17_is_refused(tmp_path):
    left, right = _chain(16)
    t = _one_tree(32, left, right)
    m = gbt.build(t)
    x = {h: np.full((2, F.FEATURES[h]), 0.0) for h in F.HEAD_NAMES}
    for h in F.HEAD_NAMES:
        x[h][1, 0] = 1.0                                        # row 0 goes left 16 times, row 1 right at once
        t[f"{h}.leaf"][..., 0] = 7.0                            # leaf 0 ends the 16 lefts
    m = gbt.build(t)
    out, want = gbt.forward(m, x), AP.gbt_reference(t, x)
    for h in F.HEAD_NAMES:
        assert out[h].tobytes() == want[h].tobytes()
    assert (out["loss"][0] == t["loss.bias"] + 7.0).all()
    left, right = _chain(17)
    refused(tmp_path, gbt.ID, _one_tree(32, left, right), match="deeper")


def test_gbt_s2_a_reached_node_without_a_feature_is_refused(tmp_path):
    left, right = _chain(3)
    t = _one_tree(8, left, right)
    t["loss.feature"][0, 0, 1] = -1                             # reached, marked unused: numpy would read column -1
    refused(tmp_path, gbt.ID, t, match="without a feature")


def test_gbt_s2_an_unreached_node_with_a_feature_is_refused(tmp_path):
    left, right = _chain(3)
    t = _one_tree(8, left, right)
    t["cont.feature"][0, 0, 5] = 2                              # not reached, but marked used
    refused(tmp_path, gbt.ID, t, match="unused")


WHY = {"child-not-after-parent": "out of order", "child-past-the-nodes": "out of order or out of range",
       "leaf-past-the-leaves": "leaf out of range", "node-twice": "twice", "leaf-twice": "twice",
       "feature-past-F": "without a feature", "unused-threshold": "not all zeros", "unused-left": "not all zeros",
       "unused-right": "not all zeros", "unused-leaf": "leaf that is not zero", "self-loop": "out of order"}


@pytest.mark.parametrize("case", list(WHY))
def test_gbt_structure_refusals(tmp_path, case):
    left, right = _chain(3)
    t = _one_tree(8, left, right)
    h = "rm_units"
    if case == "child-not-after-parent":
        t[f"{h}.left"][0, 0, 1] = 1 - 1
    elif case == "child-past-the-nodes":
        t[f"{h}.left"][0, 0, 2] = 7
    elif case == "leaf-past-the-leaves":
        t[f"{h}.right"][0, 0, 2] = -9
    elif case == "node-twice":
        t[f"{h}.right"][0, 0, 0] = 2                            # node 2 is also node 1's left child
    elif case == "leaf-twice":
        t[f"{h}.right"][0, 0, 2] = -1
        t[f"{h}.leaf"][0, 0, 3] = 0.0                           # the leaf left unreached is zero, as unused
    elif case == "feature-past-F":
        t[f"{h}.feature"][0, 0, 0] = F.FEATURES[h]
    elif case == "unused-threshold":
        t[f"{h}.threshold"][0, 0, 6] = 1.0
    elif case == "unused-left":
        t[f"{h}.left"][0, 0, 6] = 3
    elif case == "unused-right":
        t[f"{h}.right"][0, 0, 6] = -1
    elif case == "unused-leaf":
        t[f"{h}.leaf"][0, 0, 7] = 1.0
    elif case == "self-loop":
        t[f"{h}.left"][0, 0, 1] = 1
    refused(tmp_path, gbt.ID, t, match=WHY[case])


def test_gbt_a_child_before_its_parent_is_refused_even_when_each_node_is_reached_once(tmp_path):
    """0 -> (2, leaf 0); 2 -> (1, leaf 1); 1 -> (leaf 2, leaf 3): a proper tree, numbered out of order."""
    t = _one_tree(8, [2, -3, 1], [-1, -4, -2])
    refused(tmp_path, gbt.ID, t, match="out of order")
    t = _one_tree(8, [1, -3, -4], [2, -1, -2])                  # the same tree, numbered in order
    assert load(AP.write_pack(tmp_path / "ok", gbt.ID, t)).pack.arch == gbt.ID


def test_gbt_a_tree_that_doubles_at_every_level_is_refused_at_once():
    """left = right = the next node: 2^16 paths per tree if not stopped at the first node reached twice."""
    L, T = 256, gbt.MAX_TREES
    t = AP.gbt_tensors(np.random.default_rng(5), 1, 2)
    nxt = np.arange(1, L, dtype="<i4")
    nxt[-1] = -1
    for h in F.HEAD_NAMES:
        O = F.OUTPUTS[h]
        t[f"{h}.left"] = np.broadcast_to(nxt, (O, T, L - 1)).copy()
        t[f"{h}.right"] = t[f"{h}.left"].copy()
        t[f"{h}.feature"] = np.zeros((O, T, L - 1), "<i4")
        t[f"{h}.threshold"] = np.zeros((O, T, L - 1))
        t[f"{h}.leaf"] = np.zeros((O, T, L))
    import time
    t0 = time.process_time()
    with pytest.raises(PackError, match="twice"):
        gbt.build(t)
    assert time.process_time() - t0 < 5


def _gbt_layout(T=2, L=4, **change):
    lay = {}
    for h in F.HEAD_NAMES:
        O = F.OUTPUTS[h]
        lay.update({f"{h}.feature": ("I32", (O, T, L - 1)), f"{h}.threshold": ("F64", (O, T, L - 1)),
                    f"{h}.left": ("I32", (O, T, L - 1)), f"{h}.right": ("I32", (O, T, L - 1)),
                    f"{h}.leaf": ("F64", (O, T, L)), f"{h}.bias": ("F64", (O,))})
    for k, v in change.items():
        k = k.replace("__", ".")
        if v is None:
            del lay[k]
        else:
            lay[k] = v
    return MappingProxyType(lay)


def test_gbt_layout_bounds():
    b = gbt.layout(_gbt_layout())
    assert b["event.threshold"] == 1e12 and b["event.leaf"] == 1e6 and b["event.bias"] == 1e6
    assert b["event.feature"] is None and b["event.left"] is None
    assert gbt.MAX_TREES == 1000 and gbt.layout(_gbt_layout(T=1000, L=256))
    bad = [_gbt_layout(T=1001), _gbt_layout(L=257), _gbt_layout(event__bias=None),
           _gbt_layout(extra=("F64", (1,))), _gbt_layout(event__feature=("F64", (1, 2, 3))),
           _gbt_layout(event__leaf=("F32", (1, 2, 4))), _gbt_layout(loss__feature=("I32", (4, 2, 3))),
           _gbt_layout(loss__leaf=("F64", (5, 2, 5))), _gbt_layout(cont__bias=("F64", (2,))),
           _gbt_layout(cont__feature=("I32", (1, 6))), _gbt_layout(rm_lost__left=("I32", (5, 2, 2)))]
    for lay in bad:
        with pytest.raises(PackError) as e:
            gbt.layout(lay)
        assert e.value.code == "layout"
    with pytest.raises(PackError):
        gbt.layout(_gbt_layout(L=1))
    lay = dict(_gbt_layout())
    for p in ("feature", "threshold", "left", "right", "leaf"):
        dt, (O, T, n) = lay[f"event.{p}"]
        lay[f"event.{p}"] = (dt, (2, T, n))
    lay["event.bias"] = ("F64", (2,))
    with pytest.raises(PackError, match="outputs"):
        gbt.layout(MappingProxyType(lay))           # every tensor of the head agrees, on the wrong outputs


@pytest.mark.parametrize("name, value", [("event.threshold", 2e12), ("loss.leaf", 2e6), ("cont.bias", -2e6)])
def test_gbt_value_bounds(tmp_path, name, value):
    t = AP.gbt_tensors(np.random.default_rng(6), 2, 4)
    t[name].reshape(-1)[0] = value
    refused(tmp_path, gbt.ID, t, code="values")


GBT_OUT = "d4d6ee8e49a306edca5c4481224b6f9a142fc4e1519b908ded5b6def36e266dd"


def test_gbt_outputs_are_pinned(tmp_path):
    rng = np.random.default_rng(7)
    m = load(AP.write_pack(tmp_path / "p", gbt.ID, AP.gbt_tensors(rng, 20, 16)))
    heads, _, _ = AP.random_request(rng)
    out = gbt.forward(m.model, heads)
    assert hashlib.sha256(b"".join(out[h].tobytes() for h in F.HEAD_NAMES)).hexdigest() == GBT_OUT


# -- cwm-seq/1 -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("d, layers, H, P", [(32, 1, 64, 1), (64, 2, 128, 7), (32, 4, 1024, 3)])
def test_seq_forward_matches_a_float64_reference(tmp_path, d, layers, H, P):
    rng = np.random.default_rng(d + layers + H)
    t = AP.seq_tensors(rng, d, layers, H)
    m = load(AP.write_pack(tmp_path / "p", seq.ID, t))
    heads, s, index = AP.random_request(rng, rows={"event": 4, "cont": 3, "rm_units": 2, "rm_lost": 0, "loss": 3}, P=P)
    index["event"][0] = -1
    got = seq.forward(m.model, heads, s, index)
    want = AP.seq_reference(t, heads, s, index)
    np.testing.assert_allclose(seq.embed(m.model, s), want["embed"], rtol=1e-4, atol=2e-5)
    for h in F.HEAD_NAMES:
        assert got[h].dtype == np.float64 and got[h].shape == (heads[h].shape[0], F.OUTPUTS[h])
        np.testing.assert_allclose(got[h], want[h], rtol=1e-4, atol=1e-4)
    assert m.model.d == d and m.model.layers == layers and m.model.H == H


def test_seq_a_row_reads_its_own_products_embedding():
    rng = np.random.default_rng(8)
    m = seq.build(AP.seq_tensors(rng, 32, 1, 64, scale=1.0))
    heads, s, index = AP.random_request(rng, rows={h: 2 for h in F.HEAD_NAMES}, P=3)
    for h in F.HEAD_NAMES:
        index[h][:] = [0, 1]
    base = seq.forward(m, heads, s, index)
    swapped = {h: index[h][::-1].copy() for h in F.HEAD_NAMES}
    heads2 = {h: heads[h][::-1].copy() for h in F.HEAD_NAMES}
    out = seq.forward(m, heads2, s, swapped)
    for h in F.HEAD_NAMES:
        np.testing.assert_array_equal(out[h], base[h][::-1])
    none = {h: np.full(2, -1, "<i4") for h in F.HEAD_NAMES}
    assert not np.allclose(seq.forward(m, heads, s, none)["loss"], base["loss"])


def _seq_layout(d=32, layers=1, H=64, **change):
    lay = {k: ("F32", v) for k, v in seq._shapes(d, layers, H).items()}
    for k, v in change.items():
        k = k.replace("__", ".")
        if v is None:
            del lay[k]
        else:
            lay[k] = v
    return MappingProxyType(lay)


def test_seq_layout():
    b = seq.layout(_seq_layout())
    assert b["event.in_shift"] == 1e9 and b["event.in_scale"] == 1e6 and b["enc.0.qkv.w"] == 1e4
    for d in seq.DIMS:
        for H in seq.HIDDEN:
            assert seq.layout(_seq_layout(d, 4, H))
    lay3 = dict(_seq_layout(32, 3, 64))
    gap = {k: v for k, v in lay3.items() if not k.startswith("enc.1.")}
    bad = [_seq_layout(48, 1, 64), _seq_layout(32, 1, 96), _seq_layout(32, 5, 64), MappingProxyType(gap),
           _seq_layout(enc__pos=None), _seq_layout(extra=("F32", (1,))), _seq_layout(enc__pos=("F64", (26, 32))),
           _seq_layout(enc__pos=("F32", (27, 32))), _seq_layout(event__w1=("F32", (43 + 64, 128))),
           _seq_layout(loss__w3=("F32", (64, 1))), _seq_layout(enc__patch__w=("F32", (63,))),
           _seq_layout(enc__0__qkv__w=("F32", (32, 64))), MappingProxyType({"enc.0.x": ("F32", (1,))})]
    for lay in bad:
        with pytest.raises(PackError) as e:
            seq.layout(lay)
        assert e.value.code == "layout"


@pytest.mark.parametrize("name, value, ok", [("event.in_shift", 9e8, True), ("event.in_shift", 2e9, False),
                                             ("loss.in_scale", 2e6, False), ("enc.0.ff1.w", 2e4, False),
                                             ("enc.pos", -9e3, True)])
def test_seq_value_bounds(tmp_path, name, value, ok):
    t = AP.seq_tensors(np.random.default_rng(9), 32, 1, 64)
    t[name].reshape(-1)[0] = value
    if ok:
        load(AP.write_pack(tmp_path / "p", seq.ID, t))
    else:
        refused(tmp_path, seq.ID, t, code="values")


def test_zero_rows_and_one_product(tmp_path):
    rng = np.random.default_rng(10)
    rows = {h: 0 for h in F.HEAD_NAMES}
    heads, s, index = AP.random_request(rng, rows=rows, P=1)
    mg = gbt.build(AP.gbt_tensors(rng, 2, 4))
    ms = seq.build(AP.seq_tensors(rng, 32, 1, 64))
    for out in (gbt.forward(mg, heads), seq.forward(ms, heads, s, index)):
        assert all(out[h].shape == (0, F.OUTPUTS[h]) for h in F.HEAD_NAMES)


# -- the caps: cost, memory and the same bytes, under the runner's pins ------------------------------------------------
PINNED_ENV = {"OPENBLAS_CORETYPE": "Haswell", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
              "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
              "NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR", "LC_ALL": "C", "PATH": "/usr/bin:/bin"}
CASE_SECONDS = 0.6                                     # case_ms as the contract is to set it

CAP_PROBE = r"""
import hashlib, json, sys, time
import numpy as np
sys.path[:0] = [sys.argv[4], sys.argv[4] + "/tests"]   # -I: the checkout under test, not an installed copy
import arch_packs as AP
from invoera.arch import gbt, listed, seq
folder, digest, cases = sys.argv[1], sys.argv[2], int(sys.argv[3])
t0 = time.process_time()
m = listed.load(folder, digest=digest, max_bytes=1 << 30, max_params=AP.MAX_PARAMS,
                listed={gbt.ID: gbt, seq.ID: seq})
load_s = time.process_time() - t0
rng = np.random.default_rng(11)
reqs = [AP.random_request(rng) for _ in range(cases)]
costs, hashes = [], []
for heads, s, index in reqs:
    t0 = time.process_time()
    with np.errstate(all="ignore"):
        out = m.module.forward(m.model, heads, s, index)
    costs.append(time.process_time() - t0)
    hashes.append(hashlib.sha256(b"".join(out[h].tobytes() for h in sorted(out))).hexdigest())
hwm = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmHWM:")) * 1024
print(json.dumps({"load_s": load_s, "costs": costs, "hashes": hashes, "hwm": hwm, "size": m.pack.size}))
"""


def _cap_run(folder, digest, cases=3):
    out = subprocess.run([sys.executable, "-I", "-c", CAP_PROBE, str(folder), digest, str(cases), str(ROOT)], cwd=ROOT,
                         env=PINNED_ENV, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout)


def _cap_pack(tmp_path, arch):
    rng = np.random.default_rng(12)
    if arch == gbt.ID:
        T, L = AP.gbt_worst_shape()
        t = AP.gbt_tensors(rng, T, L, spine=True, templates=1)
    else:
        t = AP.seq_tensors(rng, max(seq.DIMS), seq.MAX_LAYERS, AP.seq_cap_hidden())
    n = sum(a.size for a in t.values())
    assert n <= AP.MAX_PARAMS
    folder = AP.write_pack(tmp_path / "cap", arch, t)
    del t
    return folder, n


@pytest.mark.parametrize("arch", [gbt.ID, seq.ID])
def test_a_cap_pack_gives_the_same_bytes_within_the_memory_bound(tmp_path, arch):
    """The time-worst legal pack of each architecture (gbt: the most trees, the most leaves the parameter cap then
    allows, a path 16 splits deep in every tree; seq: every size at its largest under pack_max_params), the most rows
    of a case, the runner's environment: two processes give the same bytes, within the memory bound. Its time is
    test_timing_a_cap_pack_case_fits_the_budget, kept apart so that a busy machine cannot fail a correctness test."""
    folder, n = _cap_pack(tmp_path, arch)
    digest = file_digest(folder)
    a, b = _cap_run(folder, digest), _cap_run(folder, digest)
    assert n > AP.MAX_PARAMS * 0.6
    assert a["hashes"] == b["hashes"] and len(set(a["hashes"])) == 3
    assert a["hwm"] < 4 * a["size"] + (300 << 20)


TIMING = os.environ.get("INVOERA_TIMING") == "1"


@pytest.mark.skipif(not TIMING, reason="a measurement: run it on a quiet machine with INVOERA_TIMING=1, its own job")
@pytest.mark.parametrize("arch", [gbt.ID, seq.ID])
def test_timing_a_cap_pack_case_fits_the_budget(tmp_path, arch):
    """A measurement, not a correctness test (off by default, so the normal suite never runs it): every case of the
    time-worst legal pack, the slowest included, under the case_ms the contract is to set. Measured at these shapes on a box at
    load 32: at most 0.24 s (gbt) and 0.21 s (seq) of CPU per case, a margin of 2.5 under load."""
    folder, _ = _cap_pack(tmp_path, arch)
    digest = file_digest(folder)
    a, b = _cap_run(folder, digest), _cap_run(folder, digest)
    assert max(a["costs"] + b["costs"]) < CASE_SECONDS, (a["costs"], b["costs"])
