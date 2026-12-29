"""invoera.arch.pack: the pack reader refuses every malformed or hostile file with a fixed code, and nothing else."""
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from image_env import image_only  # noqa: E402

from invoera.arch import image as I  # noqa: E402
from invoera.arch import pack as P  # noqa: E402
from invoera.arch import sample as S  # noqa: E402
from invoera.commitment import pack_digest  # noqa: E402

_KNOWN_ANSWER = S.known_answer


@pytest.fixture(autouse=True)
def image_stands_in(monkeypatch):
    """The machine check's first and last steps, the image's barrier and the sampler's known answer, are stood in
    for: they hold only on the image in its exact environment (test_arch_image runs them there). What lies between,
    the memory file, is under test here."""
    monkeypatch.setattr(I, "check", lambda **_: I.LIBC_VERSION)
    monkeypatch.setattr(S, "known_answer", lambda: I.LIBC_VERSION)

MAXB, MAXP = 1 << 20, 10_000


def toy_layout(layout):
    """A test architecture: any names, F32/F64 bounded by 100, I32 unbounded."""
    return {name: (None if dtype == "I32" else 100.0) for name, (dtype, shape) in layout.items()}


ARCHS = {"toy/1": toy_layout}


def file_bytes(tensors, meta=None, header=None, pad=True, order=None):
    """A safetensors file: tensors name -> numpy array (written in order, or in name order)."""
    meta = {"format": P.FORMAT, "arch": "toy/1"} if meta is None else meta
    names = order or sorted(tensors)
    h, data, at = {"__metadata__": meta}, b"", 0
    for name in names:
        a = tensors[name]
        dt = {np.dtype("<f4"): "F32", np.dtype("<f8"): "F64", np.dtype("<i4"): "I32"}[a.dtype]
        raw = a.tobytes()
        h[name] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [at, at + len(raw)]}
        data, at = data + raw, at + len(raw)
    text = header if header is not None else json.dumps(h, separators=(",", ":")).encode()
    if pad:
        text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + data


def good():
    return {"w": np.arange(12, dtype="<f4").reshape(3, 4) / 7, "b": np.ones(3, dtype="<f8"),
            "idx": np.array([[0, 1], [2, -1]], dtype="<i4")}


def write(folder: Path, data: bytes) -> Path:
    folder.mkdir(exist_ok=True)
    (folder / P.PACK_FILE).write_bytes(data)
    return folder


def load(folder, **kw):
    return P.load_pack(folder, max_bytes=kw.get("max_bytes", MAXB), max_params=kw.get("max_params", MAXP),
                       archs=kw.get("archs", ARCHS))


def refused(tmp_path, data, code, **kw):
    with pytest.raises(P.PackError) as e:
        load(write(tmp_path / "p", data), **kw)
    assert e.value.code == code, e.value
    return e.value


def test_a_good_pack_loads_as_read_only_views_with_its_pack_digest(tmp_path):
    t = good()
    data = file_bytes(t)
    pack = load(write(tmp_path / "p", data))
    assert pack.arch == "toy/1" and pack.size == len(data)
    assert pack.file_sha256 == hashlib.sha256(data).hexdigest()
    assert pack.digest == pack_digest([["model.safetensors", pack.file_sha256, len(data)]])
    assert set(pack.tensors) == set(t)
    for name, a in t.items():
        got = pack.tensors[name]
        assert got.dtype == a.dtype and got.shape == a.shape and got.tobytes() == a.tobytes()
        assert not got.flags.writeable
    with pytest.raises(TypeError):
        pack.tensors["w"] = None


def test_header_order_need_not_be_data_order(tmp_path):
    data = file_bytes(good(), order=["w", "idx", "b"])
    assert load(write(tmp_path / "p", data)).tensors["b"].tolist() == [1.0, 1.0, 1.0]


def test_the_folder_holds_the_one_file_and_nothing_else(tmp_path):
    data = file_bytes(good())
    f = write(tmp_path / "extra", data)
    (f / "README.md").write_text("hi")
    with pytest.raises(P.PackError) as e:
        load(f)
    assert e.value.code == "files"
    (tmp_path / "empty").mkdir()
    with pytest.raises(P.PackError, match="files"):
        load(tmp_path / "empty")
    with pytest.raises(P.PackError, match="files"):
        load(tmp_path / "missing")
    sub = tmp_path / "sub"
    (sub / P.PACK_FILE).mkdir(parents=True)
    with pytest.raises(P.PackError, match="files"):
        load(sub)
    real = write(tmp_path / "real", data)
    link = tmp_path / "link"
    link.mkdir()
    os.symlink(real / P.PACK_FILE, link / P.PACK_FILE)
    with pytest.raises(P.PackError, match="files"):
        load(link)
    os.symlink(real, tmp_path / "dirlink")
    with pytest.raises(P.PackError, match="files"):
        load(tmp_path / "dirlink")
    fifo = tmp_path / "fifo"
    fifo.mkdir()
    os.mkfifo(fifo / P.PACK_FILE)
    with pytest.raises(P.PackError, match="files"):
        load(fifo)


def test_size_is_checked_before_the_file_is_read(tmp_path, monkeypatch):
    data = file_bytes(good())
    f = write(tmp_path / "p", data)
    calls = []
    real_read = os.read
    monkeypatch.setattr(P.os, "read", lambda fd, n: calls.append(n) or real_read(fd, n))
    real_readv = os.readv
    monkeypatch.setattr(P.os, "readv", lambda fd, bufs: calls.append("readv") or real_readv(fd, bufs))
    with pytest.raises(P.PackError) as e:
        load(f, max_bytes=len(data) - 1)
    assert e.value.code == "size" and calls == []
    assert load(f, max_bytes=len(data)).size == len(data)


@pytest.mark.parametrize("data", [b"", b"\x01" * 9, struct.pack("<Q", 1) + b"{}", struct.pack("<Q", 0) + b"{}" * 8,
                                  struct.pack("<Q", P.MAX_HEADER_BYTES + 1) + b" " * (P.MAX_HEADER_BYTES + 8),
                                  struct.pack("<Q", 64) + b'{"a":"b"}', struct.pack("<Q", 2 ** 63) + b"{}" * 8])
def test_header_length(tmp_path, data):
    refused(tmp_path, data, "header-length")


def _hdr(text: bytes) -> bytes:
    return struct.pack("<Q", len(text)) + text


SYNTAX = [
    b' {"__metadata__":{"format":"cwm-pack/1","arch":"toy/1"}}',
    b'{"__metadata__":{"format":"cwm-pack/1","arch":"toy\\/1"}}',
    b'{"__metadata__":{"format":"cwm-pack/1","arch":"t\xc3\xa9"}}',
    b'{"__metadata__":{"format":"cwm-pack/1","arch":"toy 1"}}',
    b'{"__metadata__":{"format":"cwm-pack/1","arch":""}}',
    b'{"a":{"dtype":"F32","shape":[1.0],"data_offsets":[0,4]}}',
    b'{"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}',
    b'{"a":{"dtype":"F32","shape":[01],"data_offsets":[0,4]}}',
    b'{"a":{"dtype":"F32","shape":[1e0],"data_offsets":[0,4]}}',
    b'{"a":{"dtype":"F32","shape":[1234567890123],"data_offsets":[0,4]}}',
    b'{"a":{"dtype":"F32","shape":[[1]],"data_offsets":[0,4]}}',
    b'{"a":{"dtype":"F32","shape":[1,1,1,1,1],"data_offsets":[0,4]}}',
    b'{"a":{"dtype":"F32","shape":[1,],"data_offsets":[0,4]}}',
    b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"x":true}}',
    b'{"a":{"dtype":null,"shape":[1],"data_offsets":[0,4]}}',
    b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',
    b'{"a":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}',
    b'{"a":{"b":{"c":"d"}}}',
    b'{"a":["F32"]}',
    b'{"a":1}',
    b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}',
    b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}x',
    b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}\n',
    b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}{}',
    b'{"a" "x"}',
    b'{a:"x"}',
    b'["a"]',
    b'{"a":[1]}',
    b'{"' + b"k" * (P.MAX_STRING + 1) + b'":"x"}',
    b"{" + b",".join(b'"k%d":"x"' % i for i in range(P.MAX_TENSORS + 3)) + b"}",
]


@pytest.mark.parametrize("text", SYNTAX)
def test_header_syntax(tmp_path, text):
    refused(tmp_path, _hdr(text) + b"\0" * 4, "header-syntax")


@pytest.mark.parametrize("meta", [None, {}, {"format": P.FORMAT}, {"format": "cwm-pack/2", "arch": "toy/1"},
                                  {"format": P.FORMAT, "arch": "toy/1", "name": "mine"}, "x"])
def test_metadata(tmp_path, meta):
    t = good()
    h = {name: {"dtype": d, "shape": list(a.shape), "data_offsets": o} for name, d, a, o in
         [("w", "F32", t["w"], [0, 48])]}
    if meta is not None:
        h["__metadata__"] = meta
    text = json.dumps(h, separators=(",", ":")).encode()
    refused(tmp_path, _hdr(text) + t["w"].tobytes(), "metadata")


def test_an_unlisted_architecture_is_refused(tmp_path):
    refused(tmp_path, file_bytes(good(), meta={"format": P.FORMAT, "arch": "other/1"}), "arch")


def _one(dtype, shape, offs, payload=b"\0" * 4, name="a"):
    h = {"__metadata__": {"format": P.FORMAT, "arch": "toy/1"},
         name: {"dtype": dtype, "shape": shape, "data_offsets": offs}}
    return _hdr(json.dumps(h, separators=(",", ":")).encode()) + payload


@pytest.mark.parametrize("dtype", ["F16", "BF16", "I64", "U8", "I8", "BOOL", "F8_E4M3"])
def test_other_dtypes_are_refused(tmp_path, dtype):
    refused(tmp_path, _one(dtype, [1], [0, 4]), "tensor")


@pytest.mark.parametrize("shape", [[], [0], [1, 0], [2, 0, 3]])
def test_shapes_with_no_element_are_refused(tmp_path, shape):
    refused(tmp_path, _one("F32", shape, [0, 0], b""), "tensor")


def test_no_tensor_and_too_many_tensors(tmp_path):
    text = json.dumps({"__metadata__": {"format": P.FORMAT, "arch": "toy/1"}}).encode()
    refused(tmp_path, _hdr(text), "tensor")
    t = {f"t{i}": np.zeros(1, "<f4") for i in range(P.MAX_TENSORS + 1)}
    refused(tmp_path, file_bytes(t), "tensor")
    t.pop("t0")
    assert len(load(write(tmp_path / "ok", file_bytes(t))).tensors) == P.MAX_TENSORS


def test_entry_keys_must_be_exactly_the_three(tmp_path):
    h = {"__metadata__": {"format": P.FORMAT, "arch": "toy/1"}, "a": {"dtype": "F32", "shape": [1]}}
    refused(tmp_path, _hdr(json.dumps(h).encode()) + b"\0" * 4, "tensor")
    h["a"] = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4], "extra": "x"}
    refused(tmp_path, _hdr(json.dumps(h).encode()) + b"\0" * 4, "tensor")


def test_params_are_counted_before_anything_is_made(tmp_path):
    big = 10 ** 11
    refused(tmp_path, _one("F32", [big, big, big, big], [0, 4]), "params")
    t = {"a": np.zeros((50, 100), "<f4"), "b": np.zeros(5001, "<f4")}
    refused(tmp_path, file_bytes(t), "params", max_params=10_000)
    t["b"] = np.zeros(5000, "<f4")
    assert load(write(tmp_path / "ok", file_bytes(t)), max_params=10_000).size > 0


@pytest.mark.parametrize("offs", [[4, 8], [0, 3], [0, 5], [4, 0], [0], [0, 8]])
def test_offsets_of_one_tensor(tmp_path, offs):
    refused(tmp_path, _one("F32", [1], offs, b"\0" * 8), "offsets")


def test_offsets_gap_overlap_and_tail(tmp_path):
    def two(o1, o2, n):
        h = {"__metadata__": {"format": P.FORMAT, "arch": "toy/1"},
             "a": {"dtype": "F32", "shape": [1], "data_offsets": o1},
             "b": {"dtype": "F32", "shape": [1], "data_offsets": o2}}
        return _hdr(json.dumps(h).encode()) + b"\0" * n
    refused(tmp_path, two([0, 4], [8, 12], 12), "offsets")       # gap
    refused(tmp_path, two([0, 4], [0, 4], 4), "offsets")         # overlap
    refused(tmp_path, two([0, 4], [4, 8], 12), "offsets")        # bytes after the last tensor
    refused(tmp_path, two([0, 4], [4, 8], 7), "offsets")         # the file ends inside a tensor
    assert load(write(tmp_path / "ok", two([4, 8], [0, 4], 8))).size > 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1e-40, -1e-45, 101.0, -1e30])
def test_float_values(tmp_path, bad):
    t = good()
    w = t["w"].copy()
    w[1, 2] = bad
    t["w"] = w
    refused(tmp_path, file_bytes(t), "values")


@pytest.mark.parametrize("bad", [np.nan, 1e-310, 100.5])
def test_float64_values(tmp_path, bad):
    t = good()
    t["b"] = np.array([1.0, bad, 0.0], "<f8")
    refused(tmp_path, file_bytes(t), "values")


def test_zero_and_the_bound_itself_are_allowed(tmp_path):
    t = good()
    t["w"] = np.array([0.0, -0.0, 100.0, -100.0, np.finfo("<f4").tiny], "<f4")
    t["b"] = np.array([np.finfo("<f8").tiny, -100.0], "<f8")
    assert load(write(tmp_path / "p", file_bytes(t))).size > 0


def test_the_layout_check_sees_names_dtypes_and_shapes_only_before_any_array(tmp_path, monkeypatch):
    seen = []
    made = []
    real = np.frombuffer
    monkeypatch.setattr(P.np, "frombuffer", lambda *a, **k: made.append(1) or real(*a, **k))

    def refuse(layout):
        seen.append(dict(layout))
        assert made == []
        raise P.PackError("layout", "not this layout")
    with pytest.raises(P.PackError) as e:
        load(write(tmp_path / "p", file_bytes(good())), archs={"toy/1": refuse})
    assert e.value.code == "layout" and made == []
    assert seen == [{"b": ("F64", (3,)), "idx": ("I32", (2, 2)), "w": ("F32", (3, 4))}]


def test_a_broken_layout_check_is_our_fault_not_the_packs(tmp_path):
    with pytest.raises(RuntimeError):
        load(write(tmp_path / "p", file_bytes(good())), archs={"toy/1": lambda layout: {}})


def test_refusal_texts_hold_no_byte_of_the_pack(tmp_path):
    marker = "zz_marker_zz"
    e = refused(tmp_path, file_bytes(good(), meta={"format": P.FORMAT, "arch": marker}), "arch")
    assert marker not in str(e)
    e = refused(tmp_path, _one("F32", [1], [0, 4], b"\0" * 8, name=marker), "offsets")
    assert marker not in str(e)


def test_random_corruption_gives_a_pack_or_a_pack_error_only(tmp_path):
    rng = np.random.default_rng(357)
    base = bytearray(file_bytes(good()))
    f = tmp_path / "p"
    seen = set()
    for k in range(3000):
        data = bytearray(base)
        for _ in range(int(rng.integers(1, 4))):
            i = int(rng.integers(0, len(data)))
            data[i] = int(rng.integers(0, 256))
        if k % 7 == 0:
            data = data[:int(rng.integers(0, len(data)))]
        write(f, bytes(data))
        try:
            load(f)
            seen.add("ok")
        except P.PackError as e:
            seen.add(e.code)
    assert {"ok", "header-syntax", "values"} <= seen


def test_parse_header_is_bounded_without_recursion():
    deep = b'{"a":' * 5000 + b'"x"' + b"}" * 5000
    with pytest.raises(P.PackError):
        P.parse_header(deep)


def test_a_header_length_past_the_end_of_the_file(tmp_path):
    text = json.dumps({"__metadata__": {"format": P.FORMAT, "arch": "toy/1"},
                       "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    refused(tmp_path, struct.pack("<Q", len(text) + 4) + text + b"\0" * 2, "header-length")


def test_a_file_that_grows_while_it_is_read_is_refused(tmp_path, monkeypatch):
    data = file_bytes(good())
    f = write(tmp_path / "p", data)
    real = os.fstat

    class Short:
        def __init__(self, st):
            self.st_mode, self.st_size = st.st_mode, st.st_size - 1
            self.st_ino, self.st_mtime_ns, self.st_ctime_ns = st.st_ino, st.st_mtime_ns, st.st_ctime_ns
    monkeypatch.setattr(P.os, "fstat", lambda fd: Short(real(fd)))
    with pytest.raises(P.PackError) as e:
        load(f)
    assert e.value.code == "read"


@pytest.mark.parametrize("bad, code", [(np.nan, "values"), (1e-40, "values"), (500.0, "values")])
def test_values_are_checked_in_every_slice(tmp_path, monkeypatch, bad, code):
    monkeypatch.setattr(P, "CHECK_CHUNK", 5)
    t = good()
    w = t["w"].copy()
    w.reshape(-1)[-1] = bad          # in the last, short slice
    t["w"] = w
    refused(tmp_path, file_bytes(t), code)
    t = good()
    w = t["w"].copy()
    w.reshape(-1)[6] = bad           # in the second slice
    t["w"] = w
    refused(tmp_path, file_bytes(t), code)
    t = good()
    w = t["w"].copy()
    w.reshape(-1)[4] = bad           # the last element of the first slice
    t["w"] = w
    refused(tmp_path, file_bytes(t), code)


def test_the_reader_holds_about_one_copy_of_the_pack(tmp_path):
    """Peak memory: the file is read into one buffer and checked in slices, so loading adds about its size. Measured
    from a large parent: 1.32 times a 32 MiB pack, the excess a fixed ~10 MiB (numpy's first use and the slice
    temporaries), so less at larger packs; a reader that keeps a second copy reads 1.97 and
    fails the bound of 1.5. Below 0.9 the measure itself is broken (a peak read from the parent)."""
    import subprocess
    import sys
    n = (32 << 20) // 4
    t = {"w": np.linspace(-1, 1, n, dtype="<f4")}
    folder = write(tmp_path / "p", file_bytes(t))
    out = subprocess.run([sys.executable, "-c", PEAK_PROBE, str(folder)], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert 0.9 < float(out.stdout) < 1.5


# The child resets its own peak (clear_refs 5 resets VmHWM, which a fork would otherwise inherit from the large
# pytest parent) after its imports, then reads the peak after the load: the added peak over the pack's size.
PEAK_PROBE = (
    "import sys\n"
    "from invoera.arch import pack as P\n"
    "def hwm():\n"
    "    return next(int(l.split()[1]) for l in open('/proc/self/status') if l.startswith('VmHWM:')) * 1024\n"
    "open('/proc/self/clear_refs', 'w').write('5')\n"
    "base = hwm()\n"
    "pk = P.load_pack(sys.argv[1], max_bytes=1 << 30, max_params=1 << 28, archs={'toy/1': lambda l: {k: 10.0 for k in l}})\n"
    "print((hwm() - base) / pk.size)\n")


def test_a_file_that_shrinks_while_it_is_read_is_refused(tmp_path, monkeypatch):
    f = write(tmp_path / "p", file_bytes(good()))
    real = os.fstat

    class Long:
        def __init__(self, st):
            self.st_mode, self.st_size = st.st_mode, st.st_size + 8
            self.st_ino, self.st_mtime_ns, self.st_ctime_ns = st.st_ino, st.st_mtime_ns, st.st_ctime_ns
    monkeypatch.setattr(P.os, "fstat", lambda fd: Long(real(fd)))
    with pytest.raises(P.PackError) as e:
        load(f)
    assert e.value.code == "read"


def _read_hook(monkeypatch, after_first):
    """os.readv that reads READ_CHUNK = 16 bytes at a time and calls after_first() once, after the first read."""
    monkeypatch.setattr(P, "READ_CHUNK", 16)
    real = os.readv
    done = []

    def readv(fd, bufs):
        n = real(fd, bufs)
        if not done:
            done.append(1)
            after_first()
        return n
    monkeypatch.setattr(P.os, "readv", readv)


def test_a_file_truncated_mid_read_is_refused(tmp_path, monkeypatch):
    f = write(tmp_path / "p", file_bytes(good()))
    path = f / P.PACK_FILE
    _read_hook(monkeypatch, lambda: os.truncate(path, 40))
    with pytest.raises(P.PackError) as e:
        load(f)
    assert e.value.code == "read"


@pytest.mark.parametrize("restore_times", [False, True])
def test_a_file_rewritten_in_place_mid_read_never_passes_as_the_committed_pack(tmp_path, monkeypatch, restore_times):
    """The same size and inode, and mtime put back: the after-read check may not see it (the clock is coarse), but
    the digest of the bytes read is not the committed one, so the caller's comparison refuses it."""
    data = file_bytes(good())
    f = write(tmp_path / "p", data)
    path = f / P.PACK_FILE
    committed = load(f).digest

    def rewrite():
        st = os.stat(path)
        with open(path, "r+b") as h:
            h.seek(len(data) - 4)
            h.write(b"\0\0\0\0")
        if restore_times:
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    _read_hook(monkeypatch, rewrite)
    try:
        pk = load(f)
    except P.PackError as e:
        assert e.code == "read"
    else:
        assert pk.digest != committed
        read = data[:-4] + b"\0\0\0\0"
        assert pk.file_sha256 == hashlib.sha256(read).hexdigest()


def test_a_changed_ctime_is_seen(tmp_path, monkeypatch):
    f = write(tmp_path / "p", file_bytes(good()))
    real = os.fstat
    calls = []

    class Later:
        def __init__(self, st):
            self.st_mode, self.st_size, self.st_ino, self.st_mtime_ns = st.st_mode, st.st_size, st.st_ino, st.st_mtime_ns
            self.st_ctime_ns = st.st_ctime_ns + len(calls)
    monkeypatch.setattr(P.os, "fstat", lambda fd: calls.append(1) or Later(real(fd)))
    with pytest.raises(P.PackError) as e:
        load(f)
    assert e.value.code == "read"


def test_no_holder_of_a_pack_can_write_to_its_bytes(tmp_path):
    pk = load(write(tmp_path / "p", file_bytes(good())))
    w = pk.tensors["w"]
    assert not w.flags.writeable
    with pytest.raises(ValueError):
        w.setflags(write=True)
    obj = w.base
    while getattr(obj, "obj", None) is not None or getattr(obj, "base", None) is not None:
        obj = obj.obj if isinstance(obj, memoryview) else obj.base
    with pytest.raises(TypeError):
        obj[0] = 1
    with pytest.raises(TypeError):
        memoryview(obj)[0] = 1


@pytest.mark.parametrize("at", [P.CHECK_CHUNK - 1, P.CHECK_CHUNK, P.CHECK_CHUNK + 9])
@pytest.mark.parametrize("bad", [np.nan, 1e-40, 500.0])
def test_values_at_the_real_slice_boundary(tmp_path, at, bad):
    w = np.zeros(P.CHECK_CHUNK + 10, "<f4")
    w[at] = bad
    refused(tmp_path, file_bytes({"w": w}), "values", max_params=2 * P.CHECK_CHUNK, max_bytes=16 << 20)


@pytest.mark.parametrize("ws", [b"\n", b"\t", b"\r", b"\r\n"])
def test_whitespace_other_than_spaces_is_refused(tmp_path, ws):
    text = b'{"__metadata__":{"format":"cwm-pack/1","arch":"toy/1"},' + ws + b'"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    refused(tmp_path, _hdr(text) + b"\0" * 4, "header-syntax")
    refused(tmp_path, _hdr(text.replace(ws, b"") + ws) + b"\0" * 4, "header-syntax")


def test_spaces_between_tokens_are_allowed(tmp_path):
    text = b'{ "__metadata__" : { "format" : "cwm-pack/1" , "arch" : "toy/1" } , "a" : { "dtype" : "F32" , ' \
           b'"shape" : [ 1 ] , "data_offsets" : [ 0 , 4 ] } }   '
    assert load(write(tmp_path / "p", _hdr(text) + b"\0" * 4)).tensors["a"].tolist() == [0.0]


# The published caps, written out rather than read from the module: a change to one of pack.py's constants must fail
# a test, at the cap and one past it.
STRING_CAP, TENSOR_CAP, HEADER_CAP = 128, 128, 64 * 1024


def test_the_string_cap(tmp_path):
    for n, ok in ((STRING_CAP, True), (STRING_CAP + 1, False)):
        t = {"a" * n: np.zeros(1, "<f4")}
        if ok:
            assert set(load(write(tmp_path / f"s{n}", file_bytes(t))).tensors) == {"a" * n}
        else:
            refused(tmp_path, file_bytes(t), "header-syntax")


def test_the_header_cap(tmp_path):
    base = json.dumps({"__metadata__": {"format": P.FORMAT, "arch": "toy/1"},
                       "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, separators=(",", ":")).encode()
    exact = base + b" " * (HEADER_CAP - len(base))
    assert load(write(tmp_path / "ok", _hdr(exact) + b"\0" * 4)).size == 8 + HEADER_CAP + 4
    refused(tmp_path, _hdr(exact + b" ") + b"\0" * 4, "header-length")


def test_the_tensor_count_cap_at_the_parser(tmp_path):
    """The cap's tensors load; one more parses and is refused as "tensor"; one more key is a syntax refusal."""
    t = {f"t{i}": np.zeros(1, "<f4") for i in range(TENSOR_CAP)}
    assert len(load(write(tmp_path / "cap", file_bytes(t))).tensors) == TENSOR_CAP
    t[f"t{TENSOR_CAP}"] = np.zeros(1, "<f4")
    refused(tmp_path, file_bytes(t), "tensor")
    t[f"t{TENSOR_CAP + 1}"] = np.zeros(1, "<f4")
    refused(tmp_path, file_bytes(t), "header-syntax")


def test_the_entry_key_cap(tmp_path):
    keys = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
    for n, code in ((8, "tensor"), (9, "header-syntax")):
        entry = dict(keys, **{f"x{i}": "y" for i in range(n - 3)})
        h = {"__metadata__": {"format": P.FORMAT, "arch": "toy/1"}, "a": entry}
        refused(tmp_path, _hdr(json.dumps(h, separators=(",", ":")).encode()) + b"\0" * 4, code)


def test_the_read_only_map_works_where_a_shared_map_of_a_writable_sealed_fd_is_refused(tmp_path, monkeypatch):
    """Kernels before 6.7 refuse (EPERM) a shared map, even read-only, of a write-sealed memory file through a
    descriptor that may write; the reader maps through a read-only descriptor of its own, which every kernel allows."""
    import errno
    import fcntl
    import mmap
    real = mmap.mmap

    def old_kernel(fd, length, *a, **kw):
        writable = fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDWR
        sealed = writable and fcntl.fcntl(fd, fcntl.F_GET_SEALS) & fcntl.F_SEAL_WRITE
        if sealed and kw.get("access") == mmap.ACCESS_READ:
            raise PermissionError(errno.EPERM, "Operation not permitted")
        return real(fd, length, *a, **kw)
    monkeypatch.setattr(P.mmap, "mmap", old_kernel)
    data = file_bytes(good())
    assert load(write(tmp_path / "p", data)).file_sha256 == hashlib.sha256(data).hexdigest()
    P.machine_check()


@pytest.mark.parametrize("fail", ["memfd_create", "seal", "proc"])
def test_a_machine_that_cannot_hold_a_pack_is_ours_not_the_packs(tmp_path, monkeypatch, fail):
    import errno
    import fcntl
    f = write(tmp_path / "p", file_bytes(good()))
    if fail == "memfd_create":
        monkeypatch.setattr(P.os, "memfd_create", lambda *a: (_ for _ in ()).throw(OSError(errno.ENOSYS, "no")))
    elif fail == "seal":
        real = fcntl.fcntl
        monkeypatch.setattr(P.fcntl, "fcntl", lambda fd, cmd, *a: (_ for _ in ()).throw(OSError(errno.EINVAL, "no"))
                            if cmd == fcntl.F_ADD_SEALS else real(fd, cmd, *a))
    else:
        real_open = os.open
        monkeypatch.setattr(P.os, "open", lambda path, *a, **kw: (_ for _ in ()).throw(OSError(errno.ENOENT, "no"))
                            if str(path).startswith("/proc/self/fd/") else real_open(path, *a, **kw))
    with pytest.raises(RuntimeError, match="this machine cannot"):
        load(f)
    with pytest.raises(RuntimeError, match="this machine cannot"):
        P.machine_check()


def test_the_seals(tmp_path, monkeypatch):
    """Writing, shrinking, growing and further sealing are all sealed, and the reader checks that they held."""
    import fcntl
    assert P.SEALS == fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL
    real = fcntl.fcntl
    seen = []

    def spy(fd, cmd, *a):
        out = real(fd, cmd, *a)
        if cmd == fcntl.F_GET_SEALS:
            seen.append(out)
        return out
    monkeypatch.setattr(P.fcntl, "fcntl", spy)
    load(write(tmp_path / "p", file_bytes(good())))
    assert seen == [P.SEALS]
    monkeypatch.setattr(P.fcntl, "fcntl", lambda fd, cmd, *a: 0 if cmd == fcntl.F_GET_SEALS else real(fd, cmd, *a))
    with pytest.raises(RuntimeError, match="seals did not hold"):
        load(write(tmp_path / "q", file_bytes(good())))


def test_the_memory_file_behind_a_pack_refuses_a_write_and_a_resize(tmp_path):
    """Through /proc/self/map_files (where this process may open it): the memory file is sealed."""
    import fcntl
    pk = load(write(tmp_path / "p", file_bytes(good())))
    w = pk.tensors["w"]
    at = w.__array_interface__["data"][0]
    for line in open("/proc/self/maps"):
        rng, rest = line.split(" ", 1)
        lo, hi = (int(x, 16) for x in rng.split("-"))
        if lo <= at < hi:
            assert "memfd:pack" in rest and rest.split()[0].startswith("r-")
            break
    else:
        pytest.fail("the pack's mapping is not in /proc/self/maps")
    try:
        fd = os.open(f"/proc/self/map_files/{rng}", os.O_RDONLY)
    except PermissionError:
        pytest.skip("this process may not open its map_files")
    try:
        assert fcntl.fcntl(fd, fcntl.F_GET_SEALS) == P.SEALS
    finally:
        os.close(fd)
    fd = os.open(f"/proc/self/map_files/{rng}", os.O_RDWR)
    try:
        with pytest.raises(PermissionError):
            os.pwrite(fd, b"x", 0)
        with pytest.raises(PermissionError):
            os.ftruncate(fd, 1)
    finally:
        os.close(fd)
    assert pk.tensors["w"].tobytes() == good()["w"].tobytes()


def test_the_machine_check_finds_a_seal_that_lets_a_write_through(monkeypatch):
    P.machine_check()
    monkeypatch.setattr(P.os, "pwrite", lambda fd, data, at: len(data))
    with pytest.raises(RuntimeError, match="not refused"):
        P.machine_check()


class _BadMap:
    def __init__(self, data, writable):
        self.data, self.writable = bytearray(data), writable

    def __getitem__(self, k):
        return bytes(self.data[k])

    def __setitem__(self, k, v):
        if not self.writable:
            raise TypeError("read-only")
        self.data[k] = v

    def close(self):
        pass


@pytest.mark.parametrize("bad, match", [("bytes", "does not hold"), ("write", "took a write")])
def test_the_machine_check_finds_a_map_that_misbehaves(monkeypatch, bad, match):
    real = P._seal_and_map

    def mapped(mem, size):
        m = real(mem, size)
        data = m[:]
        m.close()
        return _BadMap(data[::-1] if bad == "bytes" else data, bad == "write")
    monkeypatch.setattr(P, "_seal_and_map", mapped)
    with pytest.raises(RuntimeError, match=match):
        P.machine_check()


def test_the_machine_check_runs_the_barrier_first_and_the_known_answer_last(monkeypatch):
    calls = []
    monkeypatch.setattr(I, "check", lambda **_: calls.append("barrier") or I.LIBC_VERSION)
    real = P._memfd
    monkeypatch.setattr(P, "_memfd", lambda n: calls.append("memfd") or real(n))
    monkeypatch.setattr(S, "known_answer", lambda: calls.append("known") or "2.39-known")
    assert P.machine_check() == "2.39-known" and calls == ["barrier", "memfd", "known"]

    def wrong():
        raise RuntimeError("this machine's draws differ from the known answer")
    monkeypatch.setattr(S, "known_answer", wrong)
    with pytest.raises(RuntimeError, match="known answer"):
        P.machine_check()


@image_only
def test_on_the_image_the_machine_check_runs_the_real_known_answer(monkeypatch):
    monkeypatch.setattr(S, "known_answer", _KNOWN_ANSWER)
    assert P.machine_check() == I.LIBC_VERSION
    monkeypatch.setattr(S, "KNOWN_ANSWER", "0" * 64)
    with pytest.raises(RuntimeError, match="known answer"):
        P.machine_check()
