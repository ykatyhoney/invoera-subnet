"""The reader of a miner's pack (cwm-pack/1): one file of tensors, read as data, never run.

A pack is a folder holding exactly one regular file, model.safetensors. Its identity is the pack digest of the
pack commitment (invoera.commitment.pack_digest over [["model.safetensors", sha-256, size]]), the same value the
commitment binds, the store is keyed by and the runner reports.

The file has the safetensors layout: an 8-byte little-endian header length L, L bytes of JSON header, then the
tensors' raw little-endian bytes. It is read by this module only, never by the safetensors library, torch or the json
module, in this order, each step a PackError with a fixed code and nothing made from the data before step 6:

 1. the folder holds model.safetensors and nothing else, a regular file opened without following a link, of at most
    max_bytes bytes (fstat, before it is read); it is read whole into one buffer of its size, so the reader's peak
    memory is about the file's size, and that buffer is sealed and mapped read-only once filled, so no holder of a
    Pack can write to its bytes; a file that grows, shrinks or is replaced during the read is refused, and any
    other change shows in the digest of the bytes read, which the caller must compare with the commitment;
 2. 2 <= L <= MAX_HEADER_BYTES and 8 + L <= size; the header starts with "{"; spaces, and no other whitespace (no
    tab or line break), may separate its tokens and follow the object;
 3. the header is parsed by this module's own narrowed JSON parser (parse_header): ASCII; strings of the characters
    A-Z a-z 0-9 _ . / : - only (no escape); whole numbers of at most MAX_DIGITS digits, no sign, no leading zero, no
    fraction or exponent; objects at the top and as its entries only; arrays of whole numbers only; no repeated key;
    no true, false or null;
 4. "__metadata__" is exactly {"format": "cwm-pack/1", "arch": <id>}, and <id> names a listed architecture;
 5. every other entry is a tensor {"dtype", "shape", "data_offsets"}: a dtype of DTYPES, a shape of 1 to MAX_RANK
    dimensions each at least 1, at most MAX_TENSORS tensors and max_params elements in all; sorted by their offsets
    the tensors cover the data exactly, from 0 to the end of the file, with no gap or overlap, each exactly its
    elements x its width long; then the architecture's own layout check (names, dtypes, shapes) sees the names,
    dtypes and shapes only and gives each float tensor's largest allowed magnitude;
 6. only now is each tensor made: numpy.frombuffer over its checked range, a read-only view, no copy;
 7. every float is finite, 0 or at least the dtype's smallest normal in size (no subnormal), and within its bound,
    checked in slices of CHECK_CHUNK elements.

load_pack(folder, max_bytes=..., max_params=..., archs=...) returns a Pack or raises PackError, whatever the bytes.
The architectures (invoera.arch.<arch>) give archs: id -> layout(tensors) -> {name: max |value| or None}, raising
PackError("layout", ...) for a layout they refuse.
"""
from __future__ import annotations

import fcntl
import hashlib
import mmap
import os
import stat
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from invoera.commitment import pack_digest

FORMAT = "cwm-pack/1"
PACK_FILE = "model.safetensors"
MAX_HEADER_BYTES = 64 << 10      # a full cwm-seq/1 header at its caps is about 4 KiB
MAX_TENSORS = 128
MAX_RANK = 4
MAX_DIGITS = 12
MAX_STRING = 128
READ_CHUNK = 1 << 24             # bytes read per call
CHECK_CHUNK = 1 << 20            # elements checked per slice: the value checks' temporaries stay a few MiB
DTYPES = {"F32": np.dtype("<f4"), "F64": np.dtype("<f8"), "I32": np.dtype("<i4")}
TENSOR_KEYS = frozenset(("dtype", "shape", "data_offsets"))
META_KEYS = frozenset(("format", "arch"))
_STRING_CHARS = frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_./:-")
_DIGITS = frozenset(b"0123456789")
_SPACE = frozenset(b" ")             # the only whitespace: no tab or line break anywhere in a header

CODES = ("files", "size", "read", "header-length", "header-syntax", "metadata", "arch", "tensor", "params",
         "offsets", "layout", "values")

__all__ = ["CODES", "DTYPES", "FORMAT", "PACK_FILE", "SEALS", "Pack", "PackError", "load_pack", "machine_check",
           "parse_header", "read_pack_file"]


class PackError(ValueError):
    """A pack refused: code is one of CODES, text a fixed sentence that holds no byte of the pack."""

    def __init__(self, code: str, text: str):
        if code not in CODES:
            raise RuntimeError(f"unknown pack refusal code {code!r}")
        super().__init__(f"{code}: {text}")
        self.code, self.text = code, text


@dataclass(frozen=True)
class Pack:
    arch: str
    digest: str            # invoera.commitment.pack_digest of the pack
    file_sha256: str
    size: int
    tensors: MappingProxyType   # name -> read-only numpy array


# -- step 1: the folder and the file --------------------------------------------------------------------------------
def read_pack_file(folder, max_bytes: int) -> memoryview:
    """The bytes of folder/model.safetensors, as a read-only view of one buffer of the file's size: the folder must
    hold that one regular file and nothing else. The file's size, inode, mtime and ctime are compared before and after
    the read, and the read must end exactly at the size: a file that grows, shrinks or is replaced while it is read
    is refused. A change of content in place within the same size and clock tick is not seen here: it is caught by
    the digest of the bytes read (Pack.digest), which the caller (invoera.arch.listed.load) compares with the
    commitment's after this module's checks and before the model is built.

    The buffer is a memory file sealed against writing, resizing and further seals, mapped read-only through a
    read-only descriptor of its own (a shared read-only map of the writable descriptor is refused on kernels before
    6.7). A machine where that fails is ours, never the pack's: RuntimeError, and machine_check() finds it before
    any pack is read."""
    if type(max_bytes) is not int or max_bytes < 1:
        raise RuntimeError("max_bytes must be a whole number of at least 1")
    try:
        dir_fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        raise PackError("files", "the pack folder cannot be opened as a folder") from None
    try:
        try:
            names = os.listdir(dir_fd)
        except OSError:
            raise PackError("files", "the pack folder cannot be listed") from None
        if names != [PACK_FILE]:
            raise PackError("files", f"the pack folder must hold {PACK_FILE} and nothing else")
        try:
            fd = os.open(PACK_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
        except OSError:
            raise PackError("files", f"{PACK_FILE} cannot be opened as a plain file") from None
    finally:
        os.close(dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PackError("files", f"{PACK_FILE} is not a regular file")
        if st.st_size > max_bytes:
            raise PackError("size", f"{PACK_FILE} is larger than the contract's pack_max_bytes ({max_bytes})")
        if st.st_size == 0:
            return memoryview(b"")
        # One buffer of the file's size, filled in place (no second copy): a sealed memory file, filled through a
        # writable map that is then closed, and served through a read-only map, so nothing can write to it after.
        mem = _memfd(st.st_size)
        try:
            with _ours("map the memory file for writing"):
                fill = mmap.mmap(mem, st.st_size)
            with fill:
                view, got = memoryview(fill), 0
                try:
                    while got < st.st_size:
                        n = os.readv(fd, [view[got:got + READ_CHUNK]])
                        if not n:
                            break
                        got += n
                finally:
                    view.release()
            after = os.fstat(fd)
            if got != st.st_size or os.read(fd, 1) or _stamp(after) != _stamp(st):
                raise PackError("read", f"{PACK_FILE} grew, shrank or was replaced while it was read")
            return memoryview(_seal_and_map(mem, st.st_size)).toreadonly()
        finally:
            os.close(mem)
    finally:
        os.close(fd)


SEALS = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL


class _ours:
    """An OSError of the machine (not of the pack's file) becomes RuntimeError: a validator fault."""

    def __init__(self, what: str):
        self.what = what

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if kind is not None and issubclass(kind, OSError):
            raise RuntimeError(f"this machine cannot {self.what}: {value.strerror}") from None
        return False


def _memfd(size: int) -> int:
    with _ours("make a sealable memory file"):
        mem = os.memfd_create("pack", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        try:
            os.ftruncate(mem, size)
        except BaseException:
            os.close(mem)
            raise
        return mem


def _seal_and_map(mem: int, size: int) -> mmap.mmap:
    """Seal the memory file and map it read-only through a read-only descriptor of its own."""
    with _ours("seal a memory file and map it read-only"):
        fcntl.fcntl(mem, fcntl.F_ADD_SEALS, SEALS)
        if fcntl.fcntl(mem, fcntl.F_GET_SEALS) & SEALS != SEALS:
            raise OSError(0, "the seals did not hold")
        ro = os.open(f"/proc/self/fd/{mem}", os.O_RDONLY | os.O_CLOEXEC)
        try:
            return mmap.mmap(ro, size, access=mmap.ACCESS_READ)
        finally:
            os.close(ro)


def machine_check() -> str:
    """Before boot, in this order: the image's barrier (invoera.arch.image.check: the pinned C library, the exact
    environment, no preload, every executable mapping against the image's manifest, numpy's dispatch and OpenBLAS's
    core and threads); this machine can hold a pack as read_pack_file does (a sealed memory file, mapped read-only,
    that refuses a write); and, as a second layer, the sampler's known answer (invoera.arch.sample.known_answer). The
    C library's version for the boot line, or RuntimeError, a validator fault."""
    from invoera.arch import image, sample

    image.check()
    data = b"cwm-pack machine check"
    mem = _memfd(len(data))
    try:
        with _ours("write a memory file"):
            os.write(mem, data)
        m = _seal_and_map(mem, len(data))
        with _ours("keep a sealed memory file sealed"):
            try:
                os.pwrite(mem, b"x", 0)
            except PermissionError:
                pass
            else:
                raise OSError(0, "a write to a sealed memory file was not refused")
    finally:
        os.close(mem)
    try:
        if m[:] != data:
            raise RuntimeError("this machine's read-only map of a memory file does not hold its bytes")
        try:
            m[0] = 0
        except TypeError:
            pass
        else:
            raise RuntimeError("this machine's read-only map of a memory file took a write")
    finally:
        m.close()
    return sample.known_answer()


def _stamp(st) -> tuple:
    return st.st_size, st.st_ino, st.st_mtime_ns, st.st_ctime_ns


# -- step 3: the header's own parser --------------------------------------------------------------------------------
class _Syntax(Exception):
    pass


def _skip(b: bytes, i: int) -> int:
    while i < len(b) and b[i] in _SPACE:
        i += 1
    return i


def _string(b: bytes, i: int) -> tuple[str, int]:
    if i >= len(b) or b[i] != 0x22:
        raise _Syntax
    j = i + 1
    while j < len(b) and b[j] in _STRING_CHARS:
        j += 1
    if j >= len(b) or b[j] != 0x22 or j - i - 1 > MAX_STRING or j == i + 1:
        raise _Syntax
    return b[i + 1:j].decode("ascii"), j + 1


def _whole(b: bytes, i: int) -> tuple[int, int]:
    j = i
    while j < len(b) and b[j] in _DIGITS:
        j += 1
    if j == i or j - i > MAX_DIGITS or (b[i] == 0x30 and j - i > 1):
        raise _Syntax
    return int(b[i:j].decode("ascii")), j


def _array(b: bytes, i: int) -> tuple[list, int]:
    """[ whole, whole, ... ]: at most MAX_RANK values (a shape) or exactly two (offsets) is checked by the caller."""
    out = []
    i = _skip(b, i + 1)
    if i < len(b) and b[i] == 0x5D:
        return out, i + 1
    while True:
        v, i = _whole(b, _skip(b, i))
        out.append(v)
        if len(out) > MAX_RANK:
            raise _Syntax
        i = _skip(b, i)
        if i < len(b) and b[i] == 0x2C:
            i += 1
            continue
        if i < len(b) and b[i] == 0x5D:
            return out, i + 1
        raise _Syntax


def _object(b: bytes, i: int, inner: bool, limit: int) -> tuple[dict, int]:
    """{ "key": value, ... } with no repeated key and at most limit keys; values are strings, whole-number arrays and,
    at the top only, objects."""
    if i >= len(b) or b[i] != 0x7B:
        raise _Syntax
    out: dict = {}
    i = _skip(b, i + 1)
    if i < len(b) and b[i] == 0x7D:
        return out, i + 1
    while True:
        key, i = _string(b, _skip(b, i))
        if key in out or len(out) >= limit:
            raise _Syntax
        i = _skip(b, i)
        if i >= len(b) or b[i] != 0x3A:
            raise _Syntax
        i = _skip(b, i + 1)
        if i >= len(b):
            raise _Syntax
        c = b[i]
        if c == 0x22:
            out[key], i = _string(b, i)
        elif c == 0x5B and inner:
            out[key], i = _array(b, i)
        elif c == 0x7B and not inner:
            out[key], i = _object(b, i, True, 8)
        else:
            raise _Syntax
        i = _skip(b, i)
        if i < len(b) and b[i] == 0x2C:
            i += 1
            continue
        if i < len(b) and b[i] == 0x7D:
            return out, i + 1
        raise _Syntax


def parse_header(header: bytes) -> dict:
    """The header's object, or PackError("header-syntax"). Spaces may separate tokens and follow the object (writers
    pad to 8 bytes); a tab, line feed or carriage return is refused."""
    try:
        # "{" first is _object's own first check; room for one tensor too many, refused as "tensor"
        obj, i = _object(header, 0, False, MAX_TENSORS + 2)
        if any(c != 0x20 for c in header[i:]):
            raise _Syntax
    except _Syntax:
        raise PackError("header-syntax", "the header is not the narrowed JSON a pack header is written in") from None
    return obj


# -- steps 2 to 7 ---------------------------------------------------------------------------------------------------
def _layout(obj: dict, archs, size_data: int, max_params: int):
    meta = obj.get("__metadata__")
    if type(meta) is not dict or set(meta) != META_KEYS or meta.get("format") != FORMAT \
            or type(meta.get("arch")) is not str:
        raise PackError("metadata", f'__metadata__ must be exactly {{"format": "{FORMAT}", "arch": <a listed id>}}')
    arch = meta["arch"]
    if arch not in archs:
        raise PackError("arch", "the pack names an architecture the contract does not list")
    entries = [(k, v) for k, v in obj.items() if k != "__metadata__"]
    if not entries:
        raise PackError("tensor", "the pack holds no tensor")
    if len(entries) > MAX_TENSORS:
        raise PackError("tensor", f"more than {MAX_TENSORS} tensors")
    params, spans, layout = 0, [], {}
    for name, t in entries:
        if type(t) is not dict or set(t) != TENSOR_KEYS:
            raise PackError("tensor", "a tensor entry must hold exactly dtype, shape and data_offsets")
        dtype, shape, offs = t["dtype"], t["shape"], t["data_offsets"]
        if type(dtype) is not str or dtype not in DTYPES:
            raise PackError("tensor", f"a dtype other than {', '.join(DTYPES)}")
        if type(shape) is not list or not 1 <= len(shape) <= MAX_RANK or any(d < 1 for d in shape):
            raise PackError("tensor", f"a shape must have 1 to {MAX_RANK} dimensions, each at least 1")
        if type(offs) is not list or len(offs) != 2:
            raise PackError("offsets", "data_offsets must be [start, end]")
        n = 1
        for d in shape:
            n *= d
            if n > max_params:
                break
        params += n
        if params > max_params:
            raise PackError("params", f"more than the contract's pack_max_params ({max_params}) elements")
        start, end = offs
        if end < start or end - start != n * DTYPES[dtype].itemsize:
            raise PackError("offsets", "a tensor's byte range is not exactly its elements times its width")
        spans.append((start, end, name))
        layout[name] = (dtype, tuple(shape))
    spans.sort()
    at = 0
    for start, end, _ in spans:
        if start != at:
            raise PackError("offsets", "the tensors do not cover the data exactly, from 0, without gap or overlap")
        at = end
    if at != size_data:
        raise PackError("offsets", "the tensors do not end exactly at the end of the file")
    bounds = archs[arch](MappingProxyType(layout))
    if type(bounds) is not dict or set(bounds) != set(layout):
        raise RuntimeError("an architecture's layout check must give a bound for every tensor")
    return arch, layout, {name: (start, end) for start, end, name in spans}, bounds


def _check_values(name: str, a: np.ndarray, bound) -> None:
    """Finite, not subnormal, within bound: checked a slice of CHECK_CHUNK elements at a time, so the temporaries
    never approach the tensor's size."""
    if a.dtype.kind != "f":
        if bound is not None:
            raise RuntimeError("an integer tensor has no magnitude bound")
        return
    if type(bound) not in (int, float) or not bound > 0:
        raise RuntimeError("a float tensor needs a positive magnitude bound")
    tiny = np.finfo(a.dtype).tiny
    flat = a.reshape(-1)
    for at in range(0, flat.size, CHECK_CHUNK):
        x = flat[at:at + CHECK_CHUNK]
        if not np.isfinite(x).all():
            raise PackError("values", "a float that is not finite")
        mag = np.abs(x)
        if ((mag < tiny) & (x != 0)).any():
            raise PackError("values", "a subnormal float")
        if (mag > bound).any():
            raise PackError("values", "a float beyond its tensor's bound")


def load_pack(folder, *, max_bytes: int, max_params: int, archs) -> Pack:
    """The pack in folder, checked in the order of this module's docstring, or PackError."""
    if type(max_params) is not int or max_params < 1:
        raise RuntimeError("max_params must be a whole number of at least 1")
    data = read_pack_file(folder, max_bytes)
    size = len(data)
    if size < 10:
        raise PackError("header-length", "the file is too short to hold a header")
    length = int.from_bytes(bytes(data[:8]), "little")
    if not 2 <= length <= MAX_HEADER_BYTES or 8 + length > size:
        raise PackError("header-length", f"the header length must be 2 to {MAX_HEADER_BYTES} and fit in the file")
    obj = parse_header(bytes(data[8:8 + length]))     # at most MAX_HEADER_BYTES copied
    base = 8 + length
    arch, layout, spans, bounds = _layout(obj, archs, size - base, max_params)
    tensors = {}
    for name, (dtype, shape) in layout.items():
        start, end = spans[name]
        a = np.frombuffer(data, dtype=DTYPES[dtype], count=(end - start) // DTYPES[dtype].itemsize,
                          offset=base + start).reshape(shape)
        _check_values(name, a, bounds[name])
        tensors[name] = a
    sha = hashlib.sha256(data).hexdigest()
    return Pack(arch, pack_digest([[PACK_FILE, sha, size]]), sha, size, MappingProxyType(tensors))
