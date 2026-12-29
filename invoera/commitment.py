"""A miner's on-chain commitment: which adapter to evaluate, pinned to one Hugging Face commit.

Format (commit-v1): "<hf_repo_id>@<revision>:<sha>", stored as one Raw field of at most 128 bytes.
revision is the 40-hex Hugging Face commit of the upload. sha is the first 32 hex digits of
sha256(<sha256 of adapter_model.safetensors> + <committing hotkey's ss58 address>).

Binding the hash to the hotkey stops replays: commitments are visible before they land, but a
copier who sends someone else's string, even ahead of it, fails verification for their own hotkey.
They cannot compute the right hash until the weights are public, and by then they are later.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

MAX_BYTES = 128  # one Raw field of the chain's commitments pallet
SHA_CHARS = 32
# Hugging Face's repo id rules, slightly stricter: each part starts and ends with a letter or digit.
REPO_PART = r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?"
PATTERN = re.compile(rf"(?P<repo>{REPO_PART}/{REPO_PART})@(?P<revision>[0-9a-f]{{40}}):(?P<sha>[0-9a-f]{{{SHA_CHARS}}})")


def valid_repo(repo: str) -> bool:
    """True for "<namespace>/<name>" ids that Hugging Face accepts: no "--" or "..", no ".git" ending."""
    return (re.fullmatch(f"{REPO_PART}/{REPO_PART}", repo) is not None
            and "--" not in repo and ".." not in repo and not repo.endswith(".git"))


def secure_hash(adapter_sha256: str, hotkey: str) -> str:
    return hashlib.sha256((adapter_sha256.lower() + hotkey).encode()).hexdigest()[:SHA_CHARS]


@dataclass(frozen=True)
class Submission:
    repo: str
    revision: str
    sha: str  # secure_hash(adapter weights sha256, committing hotkey)

    @classmethod
    def of(cls, repo: str, revision: str, adapter_sha256: str, hotkey: str) -> Submission:
        return cls(repo, revision.lower(), secure_hash(adapter_sha256, hotkey))

    def encode(self) -> str:
        text = f"{self.repo}@{self.revision}:{self.sha}"
        if not PATTERN.fullmatch(text) or not valid_repo(self.repo):
            raise ValueError(f"not a valid commitment: {text!r}; check the Hugging Face repo name")
        if len(text.encode()) > MAX_BYTES:
            raise ValueError(f"the commitment is {len(text.encode())} bytes and the chain allows {MAX_BYTES}: "
                             "use a shorter Hugging Face repo name")
        return text

    @classmethod
    def parse(cls, text) -> Submission | None:
        """The submission in a commitment string, or None if it is not a valid one."""
        if not isinstance(text, str) or len(text.encode()) > MAX_BYTES:
            return None
        match = PATTERN.fullmatch(text.strip())
        if not match or not valid_repo(match["repo"]):
            return None
        return cls(match["repo"], match["revision"], match["sha"])

    def matches(self, adapter_sha256: str, hotkey: str) -> bool:
        """True if these weights, committed by this hotkey, are what the commitment names."""
        return secure_hash(adapter_sha256, hotkey) == self.sha


# The world-model competition's pack commitment (contract-v2.0; docs/pack-commitment.md).

PACK_FORMAT = "cwm-pack-v1"
PACK_FILES_MAX = 256            # files in one pack
PACK_FILE_BYTES_MAX = 2 ** 40   # one file's size: an integer every port holds exactly
_PART = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"
_PACK_PATH = re.compile(rf"{_PART}(?:/{_PART}){{0,3}}")   # 1 to 4 parts, no "." or ".." part, no empty part
PACK_PATH_MAX = 200
_HEX64 = re.compile(r"[0-9a-f]{64}")
PACK_PATTERN = re.compile(rf"{PACK_FORMAT}:(?P<repo>{REPO_PART}/{REPO_PART})@(?P<revision>[0-9a-f]{{40}})"
                          rf":(?P<binding>[0-9a-f]{{{SHA_CHARS}}})")


def pack_path_ok(path) -> bool:
    """A pack file's path: 1 to 4 parts joined by "/", each 1 to 64 letters, digits, ".", "_" or "-" starting with a
    letter or digit, at most 200 characters in all."""
    return (type(path) is str and len(path) <= PACK_PATH_MAX and _PACK_PATH.fullmatch(path) is not None
            and not any(part in (".", "..") for part in path.split("/")))


def pack_digest(files) -> str:
    """The sha-256 of a pack: of weekrecord.canonical's bytes of [[path, sha256, size], ...] sorted by path, over the
    plain files (encrypted or not on the hub). ValueError on a path the rule refuses, a path given twice, a sha-256 that
    is not 64 lowercase hex, a size that is not a whole number from 0 to 2^40, or more than PACK_FILES_MAX files."""
    from invoera.weekrecord import canonical
    rows = []
    for item in files:
        if type(item) not in (tuple, list) or len(item) != 3:
            raise ValueError("pack_digest: each file is (path, sha256, size)")
        path, sha, size = item
        if not pack_path_ok(path):
            raise ValueError("pack_digest: a path the pack path rule refuses")
        if type(sha) is not str or _HEX64.fullmatch(sha) is None:
            raise ValueError("pack_digest: a sha-256 that is not 64 lowercase hex digits")
        if type(size) is not int or not 0 <= size <= PACK_FILE_BYTES_MAX:
            raise ValueError(f"pack_digest: a size that is not a whole number from 0 to {PACK_FILE_BYTES_MAX}")
        rows.append([path, sha, size])
        if len(rows) > PACK_FILES_MAX:
            raise ValueError(f"pack_digest: more than {PACK_FILES_MAX} files")
    if not rows:
        raise ValueError("pack_digest: a pack has at least one file")
    rows.sort(key=lambda r: r[0])
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError("pack_digest: a path given twice")
    return hashlib.sha256(canonical(rows)).hexdigest()


@dataclass(frozen=True)
class PackCommitment:
    """A cwm-pack-v1 commitment: "cwm-pack-v1:<hf_repo_id>@<revision>:<binding>", at most MAX_BYTES ASCII bytes, with
    binding = secure_hash(pack_digest, committing hotkey): commit-v1's hotkey binding over the pack's digest."""
    repo: str
    revision: str
    binding: str

    @classmethod
    def of(cls, repo: str, revision: str, digest: str, hotkey: str) -> PackCommitment:
        if type(digest) is not str or _HEX64.fullmatch(digest) is None:
            raise ValueError("a pack digest is 64 lowercase hex digits")
        if type(hotkey) is not str or not hotkey:
            raise ValueError("a hotkey address is needed")
        return cls(repo, revision, secure_hash(digest, hotkey))

    def encode(self) -> str:
        text = f"{PACK_FORMAT}:{self.repo}@{self.revision}:{self.binding}"
        if not PACK_PATTERN.fullmatch(text) or not valid_repo(self.repo):
            raise ValueError(f"not a valid {PACK_FORMAT} commitment; check the Hugging Face repo name and revision")
        if len(text.encode()) > MAX_BYTES:
            raise ValueError(f"the commitment is {len(text.encode())} bytes and the chain allows {MAX_BYTES}: "
                             "use a shorter Hugging Face repo name")
        return text

    @classmethod
    def parse(cls, text) -> PackCommitment | None:
        """The commitment in a string, or None if the string is not exactly a valid one (nothing is stripped)."""
        if type(text) is not str or not text.isascii() or len(text) > MAX_BYTES:
            return None
        match = PACK_PATTERN.fullmatch(text)
        if not match or not valid_repo(match["repo"]):
            return None
        return cls(match["repo"], match["revision"], match["binding"])

    def matches(self, digest: str, hotkey: str) -> bool:
        """True if the pack with this digest, committed by this hotkey, is what the commitment names."""
        return (type(digest) is str and _HEX64.fullmatch(digest) is not None and type(hotkey) is str
                and secure_hash(digest, hotkey) == self.binding)
