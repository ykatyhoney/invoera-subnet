"""The cwm-pack-v1 commitment and the pack digest (docs/pack-commitment.md), against tests/vectors/cwm-pack-v1.json."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from invoera.commitment import MAX_BYTES, PACK_FILES_MAX, PackCommitment, Submission, pack_digest, pack_path_ok

V = json.loads((Path(__file__).resolve().parent / "vectors" / "cwm-pack-v1.json").read_text())


def test_the_vector_digest_and_binding_in_closed_form():
    # the digest is the sha-256 of the canonical text the vector spells out; the binding is commit-v1's secure_hash
    assert V["canonical"] == '[["config.json","%s",2],["weights/model.safetensors","%s",7]]\n' % (
        hashlib.sha256(b"{}").hexdigest(), hashlib.sha256(b"weights").hexdigest())
    assert hashlib.sha256(V["canonical"].encode()).hexdigest() == V["pack_digest"] == pack_digest(V["files"])
    assert pack_digest(list(reversed(V["files"]))) == V["pack_digest"]
    assert hashlib.sha256((V["pack_digest"] + V["hotkey"]).encode()).hexdigest()[:32] == V["binding"]
    c = PackCommitment.of("example/cwm-pack", "0123456789abcdef0123456789abcdef01234567", V["pack_digest"], V["hotkey"])
    assert c.binding == V["binding"] and c.encode() == V["commitment"]
    assert PackCommitment.parse(V["commitment"]) == c


def test_the_binding_is_the_committing_hotkeys():
    c = PackCommitment.parse(V["commitment"])
    assert c.matches(V["pack_digest"], V["hotkey"])
    assert not c.matches(V["pack_digest"], V["other_hotkey"])          # a copied string fails for the copier
    assert PackCommitment.of("example/cwm-pack", c.revision, V["pack_digest"], V["other_hotkey"]).binding \
        == V["other_binding"] != V["binding"]
    assert not c.matches(V["pack_digest"].upper(), V["hotkey"]) and not c.matches(None, V["hotkey"])


@pytest.mark.parametrize("item", V["refused"], ids=lambda r: r["why"])
def test_every_refused_vector_is_refused(item):
    assert PackCommitment.parse(item["text"]) is None


def test_a_commit_v1_string_is_not_a_pack_commitment_and_back():
    v1 = V["commitment"].removeprefix("cwm-pack-v1:")
    assert Submission.parse(v1) is not None and PackCommitment.parse(v1) is None
    assert Submission.parse(V["commitment"]) is None


def test_encode_refuses_what_parse_would_refuse():
    with pytest.raises(ValueError, match="128"):
        PackCommitment("example/" + "a" * 90, "0" * 40, "0" * 32).encode()
    for bad in (PackCommitment("example--x/a", "0" * 40, "0" * 32), PackCommitment("example/a", "0" * 39, "0" * 32),
                PackCommitment("example/a", "0" * 40, "A" * 32)):
        with pytest.raises(ValueError):
            bad.encode()
    with pytest.raises(ValueError):
        PackCommitment.of("example/a", "0" * 40, "A" * 64, V["hotkey"])
    assert MAX_BYTES == 128


@pytest.mark.parametrize("path,ok", [
    ("config.json", True), ("a/b/c/d", True), ("a/b/c/d/e", False), ("", False), ("/a", False), ("a/", False),
    ("a//b", False), (".", False), ("..", False), ("a/../b", False), (".hidden", False), ("-x", False),
    ("a" * 64, True), ("a" * 65, False), ("a\\b", False), ("a b", False), ("ä", False),
    ("/".join(["a" * 49] * 4), True), ("/".join(["a" * 50] * 4), False),
])
def test_the_pack_path_rule(path, ok):
    assert pack_path_ok(path) is ok


@pytest.mark.parametrize("files,why", [
    ([], "at least one file"),
    ([("x", "a" * 64, 1), ("x", "b" * 64, 2)], "twice"),
    ([("x", "A" * 64, 1)], "64 lowercase hex"),
    ([("x", "a" * 63, 1)], "64 lowercase hex"),
    ([("x", "a" * 64, -1)], "size"),
    ([("x", "a" * 64, True)], "size"),
    ([("x", "a" * 64, 2 ** 40 + 1)], "size"),
    ([("../x", "a" * 64, 1)], "path rule"),
    ([("x", "a" * 64)], "(path, sha256, size)"),
    ([(f"f{i}", "a" * 64, 1) for i in range(PACK_FILES_MAX + 1)], f"more than {PACK_FILES_MAX}"),
])
def test_pack_digest_refuses(files, why):
    with pytest.raises(ValueError, match=why.replace("(", r"\(").replace(")", r"\)")):
        pack_digest(files)
