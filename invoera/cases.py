"""The case pool: one set folder of the validator's cases, read and checked before anything is scored.

A set folder holds exactly these, and nothing else:

    cases/<case>.json          each case (cwm-events/0 or /1), in any JSON layout
    score/manifest.jsonl       one line per case, sorted by case and each case once:
                               {"case", "case_sha256", "truth_sha256", "group", "cold"}, and in a manifest
                               of the second form also "panel_sha256" on every line
    score/truths/<case>.json   each case's cwm-truth/1 file, in canonical bytes (truth_hash of its content)
    score/panel/               the baseline panel's answers to the cases (invoera.panelfmt, format cwm-panel/1):
                               present exactly when the manifest is of the second form

It may also hold a folder named `private`, which this module never opens or lists. Any other entry, any missing
file, any symbolic link or any entry that is not a plain file or folder refuses the whole set with a SetError (one
line). Files are opened relative to their folder with O_NOFOLLOW, so no link is followed at any level below the set
folder, and the set folder itself must not be a link. A folder is refused at its first entry the set does not name,
without listing the rest; a file over MAX_FILE_BYTES is refused before it is read, and one that grows past it while
it is read is refused there. Every name or text from the folder that goes into a refusal is escaped and cut (shown()).

What is checked, and against what:
    the manifest's bytes        their sha-256 against the value the caller must give: the set's manifest_sha256
                                as the pool recorded it when the set was built (its row in the pool's record), read by the
                                caller from a place the folder's other writers, the model runner's user among
                                them, cannot write. Never a value read back from the folder: whoever writes the
                                folder writes its manifest. A week's record names that expected value
    each manifest line          its keys (every line the same ones: all with panel_sha256 or none), the case
                                id's pattern (which names no path), hash shapes, the group's pattern, cold a
                                boolean, group "cold" exactly when cold is true, the order
    the panel                   only when CaseSet.read_panel is called, with the set's week and the subnet tree
                                its record pins: invoera.panelfmt.read_panel on score/panel/, each index against
                                its line's case_sha256 and panel_sha256, then every member answer parsed once by
                                invoera.answers.parse_answer_file (a void one refuses the set: the panel is ours)
    each case file              schema.case_hash of its content against the line's case_sha256, first, so the
                                schema only ever checks content the manifest pins and a changed file is always
                                refused as changed; then schema.check_case; its own case id against the line's
    each truth file             the sha-256 of its bytes and schema.truth_hash of its content, both against the
                                line's truth_sha256 (so the file is canonical); schema.check_truth against the case
                                (its case id and case_sha256)
    each case's stratum         cold against schema.is_cold_start(record); with the line's rule above, the
                                group is then what scores.case_group(record, group) gives

Each file is read once into memory, and the bytes that were hashed are the bytes that are parsed, so a file
changed after open_set is refused when it is read, never half-used. What a model is shown is PoolCase.case_bytes:
the case's canonical JSON (sorted keys, no spaces, ASCII), the very bytes case_hash hashes, never the file's own
layout, so sha256(case_bytes) is the manifest's case_sha256. JSON with a repeated key or a NaN or infinite constant
is refused. A case file is parsed before its hash can be checked (the hash is of the canonical form): MAX_FILE_BYTES
bounds the file, not the parse, which for JSON made to be costly can take some 25 times the file's size in memory.
Only a writer of the set folder can do that, and such a writer can deny the set in simpler ways.

open_set checks the folder's layout and the manifest; iterating the CaseSet reads and checks one case at a time,
so a whole set need not fit in memory, and CaseSet.check() reads every case once before scoring starts. Scoring
consumes PoolCase objects: another source of cases would give the same objects from a reader of its own.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from invoera.schema import (CaseError, Record, TruthError, _CASE_ID, _HEX64, check_case, check_truth, is_cold_start,
                            truth_hash)
from invoera.scores import COLD

__all__ = ["SetError", "ManifestLine", "PoolCase", "CaseSet", "open_set", "parse_manifest", "shown",
           "MANIFEST_KEYS", "MANIFEST_KEYS_2", "MAX_FILE_BYTES"]

CASES, SCORE, PRIVATE = "cases", "score", "private"
MANIFEST, TRUTHS, PANEL = "manifest.jsonl", "truths", "panel"
MANIFEST_KEYS = frozenset({"case", "case_sha256", "truth_sha256", "group", "cold"})
MANIFEST_KEYS_2 = MANIFEST_KEYS | {"panel_sha256"}   # the second form: each line also pins its case's panel index
_GROUP = re.compile(r"[a-z0-9]{1,16}")
MAX_FILE_BYTES = 64 << 20   # the most one case, truth or manifest file may hold; a larger one is refused unread
SHOWN_CHARS = 80            # a name or text from the folder is cut to this many characters in a refusal
MESSAGE_CHARS = 400         # a refusal's whole message is cut to this many
_OPENED = object()          # passed by open_set only: no other caller makes a CaseSet

_NOFOLLOW = os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | _NOFOLLOW
_FILE_FLAGS = os.O_RDONLY | os.O_NONBLOCK | _NOFOLLOW   # O_NONBLOCK: a FIFO is refused, never waited on


def shown(text) -> str:
    """A name or text from the folder as it may appear in a refusal: printable ASCII only (anything else escaped, as
    ascii() does), cut to SHOWN_CHARS."""
    text = ascii(str(text))[1:-1]
    return text if len(text) <= SHOWN_CHARS else text[:SHOWN_CHARS - 3] + "..."


def _printable(text: str) -> str:
    """text with every character outside printable ASCII escaped as ascii() writes it, and nothing else changed: a
    value the message already shows with repr() or shown() is not escaped twice."""
    return "".join(c if " " <= c <= "~" else ascii(c)[1:-1] for c in text)


class SetError(ValueError):
    """A set folder that cannot be scored as it is. The message is one line of printable ASCII, at most
    MESSAGE_CHARS long, whatever the folder holds."""

    def __init__(self, message: str):
        text = _printable(str(message))
        super().__init__(text if len(text) <= MESSAGE_CHARS else text[:MESSAGE_CHARS - 3] + "...")


@dataclass(frozen=True)
class ManifestLine:
    case: str
    case_sha256: str
    truth_sha256: str
    group: str
    cold: bool
    panel_sha256: str | None = None   # the sha-256 of the case's panel index, in a manifest of the second form


@dataclass(frozen=True)
class PoolCase:
    """One checked case: what scoring needs, and the bytes a model is shown (canonical; their sha-256 is
    case_sha256)."""
    case: str
    group: str
    cold: bool
    record: Record
    truths: dict
    case_bytes: bytes
    case_sha256: str
    truth_sha256: str


def _one_line(e: Exception) -> str:
    text = str(e)
    return text.splitlines()[0] if text else type(e).__name__


def _strict_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"the key '{shown(key)}' appears twice")
        out[key] = value
    return out


def _canonical(obj) -> bytes:
    """The bytes schema.case_hash hashes: sorted keys, no spaces, ASCII."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _no_constant(name):
    raise ValueError(f"{name} is not a JSON number")


def _json(data: bytes, where: str, encoding: str = "utf-8"):
    try:
        return json.loads(data.decode(encoding), object_pairs_hook=_strict_object, parse_constant=_no_constant)
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise SetError(f"{where}: not valid JSON: {_one_line(e)}") from None


def _open_dir(name: str | Path, where: str, dir_fd: int | None = None) -> int:
    try:
        return os.open(name, _DIR_FLAGS, dir_fd=dir_fd)
    except FileNotFoundError:
        raise SetError(f"{where}: missing") from None
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK):
            raise SetError(f"{where}: is a link or not a folder") from None
        raise SetError(f"{where}: cannot open: {e.strerror}") from None


def _read_file(dir_fd: int, name: str, where: str) -> bytes:
    try:
        fd = os.open(name, _FILE_FLAGS, dir_fd=dir_fd)
    except FileNotFoundError:
        raise SetError(f"{where}: missing") from None
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.EMLINK):
            raise SetError(f"{where}: is a link") from None
        raise SetError(f"{where}: cannot open: {e.strerror}") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise SetError(f"{where}: not a plain file")
        if info.st_size > MAX_FILE_BYTES:
            raise SetError(f"{where}: {info.st_size} bytes, over the limit of {MAX_FILE_BYTES}")
        chunks, size = [], 0
        while size <= MAX_FILE_BYTES:          # the file may grow after fstat: never read past the limit
            chunk = os.read(fd, min(1 << 20, MAX_FILE_BYTES + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        if size > MAX_FILE_BYTES:
            raise SetError(f"{where}: grew over the limit of {MAX_FILE_BYTES} bytes while it was read")
        return b"".join(chunks)
    except OSError as e:
        raise SetError(f"{where}: cannot read: {e.strerror}") from None
    finally:
        os.close(fd)


def _scan(dir_fd: int, where: str, files: set[str], folders: set[str],
          optional_folders: frozenset = frozenset()) -> set[str]:
    """The folder holds exactly `files` (plain files) and `folders`, plus any of `optional_folders`; the names seen.
    Entries are checked as they are listed, so a folder is refused at its first entry the set does not name, without
    listing the rest: no more entries are looked at than the set names, plus one."""
    seen = set()
    try:
        with os.scandir(dir_fd) as entries:
            for entry in entries:
                name = entry.name
                mode = entry.stat(follow_symlinks=False).st_mode
                if stat.S_ISLNK(mode):
                    raise SetError(f"{where}/{shown(name)}: is a link")
                if name in files:
                    if not stat.S_ISREG(mode):
                        raise SetError(f"{where}/{shown(name)}: not a plain file")
                elif name in folders or name in optional_folders:
                    if not stat.S_ISDIR(mode):
                        raise SetError(f"{where}/{shown(name)}: not a folder")
                else:
                    raise SetError(f"{where}: holds '{shown(name)}', which this set does not name")
                seen.add(name)
    except OSError as e:
        raise SetError(f"{where}: cannot list: {e.strerror}") from None
    for name in sorted((files | folders) - seen):
        raise SetError(f"{where}/{name}: missing")
    return seen


def parse_manifest(data: bytes, where: str = MANIFEST) -> tuple[ManifestLine, ...]:
    """The manifest's lines, checked one by one and as a whole. Raises SetError (one line)."""
    if not data:
        raise SetError(f"{where}: empty")
    if not data.endswith(b"\n"):
        raise SetError(f"{where}: does not end with a newline")
    lines, last, keys = [], None, None
    for n, raw in enumerate(data[:-1].split(b"\n"), start=1):
        at = f"{where} line {n}"
        obj = _json(raw, at, encoding="ascii")
        if not isinstance(obj, dict) or set(obj) not in (MANIFEST_KEYS, MANIFEST_KEYS_2):
            raise SetError(f"{at}: must be an object with exactly the keys {sorted(MANIFEST_KEYS)}, "
                           "or those and panel_sha256")
        if keys is not None and set(obj) != keys:
            raise SetError(f"{at}: every line must have the same keys (panel_sha256 on every line or on none)")
        keys = set(obj)
        case, group, cold = obj["case"], obj["group"], obj["cold"]
        if not isinstance(case, str) or _CASE_ID.fullmatch(case) is None:
            raise SetError(f"{at}: case must be a case id like c_0123456789abcdef")
        for key in ("case_sha256", "truth_sha256", "panel_sha256"):
            if key in obj and (not isinstance(obj[key], str) or _HEX64.fullmatch(obj[key]) is None):
                raise SetError(f"{at}: {key} must be 64 lowercase hex digits")
        if not isinstance(group, str) or _GROUP.fullmatch(group) is None:
            raise SetError(f"{at}: group must be 1 to 16 lowercase letters or digits")
        if type(cold) is not bool:
            raise SetError(f"{at}: cold must be true or false")
        if (group == COLD) != cold:
            raise SetError(f"{at}: group is '{group}' but cold is {str(cold).lower()}")
        if last is not None and case <= last:
            raise SetError(f"{at}: {case} is not after {last} (sorted by case, each case once)")
        last = case
        lines.append(ManifestLine(case, obj["case_sha256"], obj["truth_sha256"], group, cold, obj.get("panel_sha256")))
    return tuple(lines)


class CaseSet:
    """A set folder whose layout and manifest are checked; its cases are read and checked as they are used. Only
    open_set makes one: the constructor takes the manifest's lines and hash on trust, so it refuses any other caller."""

    def __init__(self, folder: Path, lines: tuple[ManifestLine, ...], manifest_sha256: str, *, _opened=None):
        if _opened is not _OPENED:
            raise TypeError("a CaseSet comes only from open_set")
        self.folder = folder
        self.lines = lines
        self.manifest_sha256 = manifest_sha256   # the caller's expected value, which the manifest's bytes matched
        self._by_case = {line.case: line for line in lines}

    def __len__(self) -> int:
        return len(self.lines)

    def __iter__(self):
        for line in self.lines:
            yield self._load(line)

    def load(self, case: str) -> PoolCase:
        line = self._by_case.get(case)
        if line is None:
            raise SetError(f"{shown(self.folder.name)}: the manifest names no case '{shown(case)}'")
        return self._load(line)

    def check(self) -> int:
        """Read and check every case once; the number of cases."""
        for _ in self:
            pass
        return len(self.lines)

    def read_panel(self, *, week: int, tree: str, owner: int | None = None):
        """The set's panel (invoera.panelfmt.Panel), read whole and checked: every case read and checked once,
        score/panel/ read by invoera.panelfmt.read_panel against each manifest line's case_sha256 and panel_sha256,
        then every member answer parsed once by parse_answer_file and dropped. week: the week the set is scored in;
        tree: the subnet tree the set's record pins (never the reader's own). owner: the uid the panel's files must
        belong to, when the caller knows it. Raises SetError for a case and invoera.panelfmt.PanelError for the
        panel; a set whose manifest pins no panel is a SetError."""
        from invoera import panelfmt   # only a reader of the panel loads it
        if not self.lines or self.lines[0].panel_sha256 is None:
            raise SetError(f"{shown(self.folder.name)}: its manifest pins no panel")
        found = [panelfmt.panel_case(pc.record, line.case_sha256, line.panel_sha256)
                 for pc, line in zip(self, self.lines)]
        panel = panelfmt.read_panel(self.folder / SCORE / PANEL, found, week=week, tree=tree, owner=owner)
        panel.check_answers(pc.record for pc in self)
        return panel

    def _read(self, line: ManifestLine) -> tuple[bytes, bytes]:
        name, label = f"{line.case}.json", shown(self.folder.name)
        root = _open_dir(self.folder, label)
        try:
            cases = _open_dir(CASES, f"{label}/{CASES}", dir_fd=root)
            try:
                case_bytes = _read_file(cases, name, f"{label}/{CASES}/{name}")
            finally:
                os.close(cases)
            score = _open_dir(SCORE, f"{label}/{SCORE}", dir_fd=root)
            try:
                truths = _open_dir(TRUTHS, f"{label}/{SCORE}/{TRUTHS}", dir_fd=score)
                try:
                    truth_bytes = _read_file(truths, name, f"{label}/{SCORE}/{TRUTHS}/{name}")
                finally:
                    os.close(truths)
            finally:
                os.close(score)
        finally:
            os.close(root)
        return case_bytes, truth_bytes

    def _load(self, line: ManifestLine) -> PoolCase:
        label = shown(self.folder.name)
        file_bytes, truth_bytes = self._read(line)
        where = f"{label}/{CASES}/{line.case}.json"
        case = _json(file_bytes, where)
        try:
            case_bytes = _canonical(case)
        except RecursionError as e:   # json parses no deeper than it writes; kept so a limit change fails closed
            raise SetError(f"{where}: cannot be put in canonical form: {_one_line(e)}") from None
        if hashlib.sha256(case_bytes).hexdigest() != line.case_sha256:   # the bytes schema.case_hash hashes
            raise SetError(f"{where}: its case_hash is not the manifest's case_sha256")
        try:   # only content the manifest pins gets here
            record = check_case(case)
        except CaseError as e:
            raise SetError(f"{where}: {_one_line(e)}") from None
        if case["case"] != line.case:
            raise SetError(f"{where}: is case {shown(case['case'])}, not {line.case}")
        where = f"{label}/{SCORE}/{TRUTHS}/{line.case}.json"
        if hashlib.sha256(truth_bytes).hexdigest() != line.truth_sha256:
            raise SetError(f"{where}: its bytes do not hash to the manifest's truth_sha256")
        truth = _json(truth_bytes, where)
        if truth_hash(truth) != line.truth_sha256:
            raise SetError(f"{where}: not in canonical form (its truth_hash differs from the hash of its bytes)")
        try:
            truths = check_truth(record, truth)
        except TruthError as e:
            raise SetError(f"{where}: {_one_line(e)}") from None
        if is_cold_start(record) != line.cold:
            raise SetError(f"{label}: {line.case} has cold {str(line.cold).lower()} in the manifest, but its record "
                           f"says {str(is_cold_start(record)).lower()}")
        # With cold checked here and group "cold" exactly when cold (parse_manifest), case_group(record, group) is
        # the line's group: the case is scored in the stratum the manifest names.
        return PoolCase(line.case, line.group, line.cold, record, truths, case_bytes, line.case_sha256,
                        line.truth_sha256)


def open_set(folder: str | Path, *, manifest_sha256: str) -> CaseSet:
    """Check a set folder's layout and manifest and return its CaseSet. `manifest_sha256` (required): the sha-256
    the manifest's bytes must have, from the pool's record of the set and never from the folder (module docstring).
    Raises SetError (one line)."""
    folder = Path(folder)
    label = shown(folder.name or str(folder))
    if not isinstance(manifest_sha256, str) or _HEX64.fullmatch(manifest_sha256) is None:
        raise SetError("manifest_sha256 must be 64 lowercase hex digits")
    root = _open_dir(folder, label)
    try:
        _scan(root, label, set(), {CASES, SCORE}, frozenset({PRIVATE}))
        score = _open_dir(SCORE, f"{label}/{SCORE}", dir_fd=root)
        try:
            seen = _scan(score, f"{label}/{SCORE}", {MANIFEST}, {TRUTHS}, frozenset({PANEL}))
            data = _read_file(score, MANIFEST, f"{label}/{SCORE}/{MANIFEST}")
            digest = hashlib.sha256(data).hexdigest()
            if digest != manifest_sha256:
                raise SetError(f"{label}/{SCORE}/{MANIFEST}: its sha-256 is {digest}, not the expected "
                               f"{manifest_sha256}")
            lines = parse_manifest(data, f"{label}/{SCORE}/{MANIFEST}")
            with_panel = lines[0].panel_sha256 is not None
            if with_panel and PANEL not in seen:
                raise SetError(f"{label}/{SCORE}/{PANEL}: missing (the manifest pins a panel for every case)")
            if PANEL in seen and not with_panel:
                raise SetError(f"{label}/{SCORE}: holds '{PANEL}', which this set does not name (its manifest pins "
                               "no panel)")
            names = {f"{line.case}.json" for line in lines}
            truths = _open_dir(TRUTHS, f"{label}/{SCORE}/{TRUTHS}", dir_fd=score)
            try:
                _scan(truths, f"{label}/{SCORE}/{TRUTHS}", names, set())
            finally:
                os.close(truths)
        finally:
            os.close(score)
        cases = _open_dir(CASES, f"{label}/{CASES}", dir_fd=root)
        try:
            _scan(cases, f"{label}/{CASES}", names, set())
        finally:
            os.close(cases)
    finally:
        os.close(root)
    return CaseSet(folder, lines, digest, _opened=_OPENED)
