"""CI only: every file the pack reader accepts, the safetensors library accepts too, with the same tensors.

The library is never part of the runner's environment, nor of this repo's locks; without it this test is skipped.
"""
import numpy as np
import pytest

safetensors_numpy = pytest.importorskip("safetensors.numpy")
from safetensors import safe_open  # noqa: E402

from invoera.arch import pack as P  # noqa: E402
from test_arch_pack import ARCHS, MAXB, MAXP, file_bytes, good, write  # noqa: E402


def corpus():
    yield file_bytes(good())
    yield file_bytes(good(), order=["w", "idx", "b"])
    yield file_bytes({f"t{i}": np.full(i + 1, i / 3, "<f4") for i in range(P.MAX_TENSORS)})
    rng = np.random.default_rng(3571)
    base = bytearray(file_bytes(good()))
    for _ in range(3000):
        data = bytearray(base)
        for _ in range(int(rng.integers(1, 4))):
            data[int(rng.integers(0, len(data)))] = int(rng.integers(0, 256))
        yield bytes(data)


def test_what_we_accept_the_library_reads_the_same(tmp_path):
    accepted = 0
    for k, data in enumerate(corpus()):
        folder = write(tmp_path / f"p{k}", data)
        try:
            pack = P.load_pack(folder, max_bytes=MAXB, max_params=MAXP, archs=ARCHS)
        except P.PackError:
            continue
        accepted += 1
        theirs = safetensors_numpy.load(data)
        assert set(theirs) == set(pack.tensors)
        for name, a in pack.tensors.items():
            assert theirs[name].dtype == a.dtype and theirs[name].shape == a.shape
            assert theirs[name].tobytes() == a.tobytes()
        with safe_open(str(folder / P.PACK_FILE), framework="np") as f:
            assert f.metadata() == {"format": P.FORMAT, "arch": pack.arch}
    assert accepted >= 3
