"""The baseline panel's answers to a set of cases, as files: the format cwm-panel/1, its writer and its one reader.

The panel (invoera.baselines) answers every case of a set once, when the set is made; validators score those stored
answers and never run a panel member. This module handles the files' layout, sizes and hashes only. It never reads
an answer's content itself: an answer file is written by invoera.answers.answer_bytes and read only through
invoera.answers.parse_answer_file, so there is one writer and one reader of answers. It imports nothing outside the
standard library and invoera's own modules, so a program that holds a week's truth can read a panel under python -I
-S without loading any third-party package.

Layout. A panel folder holds, for each case of the set, a folder named by the case id:

    <case>/index.json          the case's index (below)
    <case>/<member>.json       one answer file per panel member, exactly the bytes answer_bytes wrote

and nothing else, but for done.json at the top of a folder the panel command made (`done` below). In a set the
panel folder is score/panel/ (invoera.cases); the command writes the same layout into its output folder.

Members. cwm-panel/1 means exactly these twelve members, in this order; any change to the list is a new format:
    T1: C, B1, B2, B3        T2: T2-share, T2-choice        T3: T3-snaive, T3-ets, T3-gbt, T3-stock
    T4: T4-clim, T4-sim
A case's members (panel_members) are those of every track it has a query on, in that order: a case with queries on
every track has 12, a case with only no_stockout queries 4. LightGBM members are always included: a smaller panel
is a different bar.

The index (format cwm-panel/1) is one JSON object in canonical bytes: invoera.weekrecord.canonical's (sorted keys,
no spaces, ASCII, no float, one final newline), at most INDEX_MAX bytes, and exactly equal to the canonical bytes of
what it decodes to, which refuses any whitespace, key order, escape, repeated key, "-0", float or byte-order mark.
Its keys are exactly:
    format        "cwm-panel/1"
    case          the case id; equal to the manifest line's case
    case_sha256   64 lowercase hex; equal to the manifest line's case_sha256 (the case's case_hash)
    week          0 to 2**31 - 1; the week the set is scored in
    subnet_tree   40 lowercase hex; the tree of the subnet code that ran the panel, which is the tree the set's
                  record pins (the caller gives it: never the reader's own tree, so a later release still reads an
                  older set)
    members       [[member, sha256, size], ...], exactly panel_members(case) in order; size from 1 to the case's
                  answer_cap
    env           what the members ran under (below)
A manifest line's panel_sha256 is the sha-256 of the index's bytes. The index holds every member file's sha-256 and
size, so that one hash pins every byte of the case's panel, and the manifest's sha-256 pins every case's.

env is a record of what the panel ran under, the same for every case of a set: lock (the sha-256 of the panel's
pinned lock file), packages ([[name, version], ...], sorted by name: at most 24, a name at most 32 characters, a
version at most 24; the pins of that lock), python (3.11 to 3.13), machine (x86_64 or aarch64), cpu (16 hex: a hash
of the processor model, never its name), libc (e.g. glibc-2.39) and threads (the thread count the members ran with).
It is needed for a rebuild (running the members again, which gives the same bytes only under the same env), but it
is not enough for one, and nothing proves it: whoever runs the panel writes it. A validator's score from the stored
files needs no env at all: their meaning is fixed by their hashes. With the widest env and twelve members an index
stays under INDEX_MAX.

done.json (format cwm-panel-done/1), written last by the panel command, in canonical bytes: {env, files: [[path,
sha256, size], ...] sorted by path, format, subnet_tree, week}, listing every file of its folder but itself. It is a
check between the user that made the panel and the one that takes it, not part of what is scored: a set holds no
done.json, and its manifest pins its panel instead.

The reader (read_panel) returns a whole Panel or raises PanelError with one code of PANEL_CODES; it never returns
part of a panel. It opens every path component relative to a held folder descriptor with O_NOFOLLOW, so no link is
followed at any level; it refuses anything but plain files and folders; it checks every size from fstat before it
reads a byte, reads at most that size plus one byte, and refuses a file that grew or shrank. With several faults it
raises the same one whatever the order the folder lists them in: first the folder as a whole (codes panel-entry,
panel-owner, panel-extra, panel-missing, panel-total, then done, each over every entry before the next), then the
cases in case-id order, and in a case its index (index-size to panel-hash), then its members in panel order
(answer-size, answer-hash). A folder holding more entries than its layout allows is refused as panel-extra at once,
before its entries are looked at, so a folder of a million entries costs no more than one of the right size.

Caps, all from the cases' own members and answer caps, so the largest good set fits and nothing larger:
    an index            INDEX_MAX bytes
    a member file       answer_cap(case) bytes
    done.json           DONE_HEAD_MAX + DONE_ENTRY_MAX x (number of files it lists)
    the whole folder    the sum of the caps of every file it may hold
DONE_ENTRY_MAX bounds one listed file: ["<case>/<member>.json","<64 hex>",<size>] is at most 1 + 35 + 1 + 66 + 1 + 7
+ 1 + 1 = 113 bytes (the longest path, c_ + 16 hex + / + T3-snaive.json, is 33 characters; a size of at most
answer_max_bytes, 2 MiB, has at most 7 digits; one comma between entries); 128 leaves room.

What this format does not close: whoever runs the panel writes its answers and its env, so a compromised maker can
set any bar it likes with answers that parse; only a rebuild (running the members again on the same machine type
and env, by another user, and comparing hashes) can catch that. Two members' files swapped by their maker are
self-consistent for the same reason. Panel files are answers to private cases: they are never published.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass

from invoera.answers import answer_cap, parse_answer_file
from invoera.safetext import safe_text
from invoera.schema import _CASE_ID, _HEX64, case_hash
from invoera.scores import TRACK
from invoera.weekrecord import canonical

__all__ = ["FORMAT", "DONE_FORMAT", "MEMBERS", "PANEL_CODES", "INDEX_MAX", "DONE_HEAD_MAX", "DONE_ENTRY_MAX",
           "INDEX_NAME", "DONE_NAME", "PanelError", "PanelCase", "Panel", "panel_members", "panel_case",
           "check_env", "index_bytes", "parse_index", "done_bytes", "done_cap", "total_cap", "read_panel",
           "read_member",
           "tree_hash", "CheckoutError"]

FORMAT = "cwm-panel/1"
DONE_FORMAT = "cwm-panel-done/1"
INDEX_NAME = "index.json"
DONE_NAME = "done.json"
INDEX_MAX = 4096
DONE_HEAD_MAX = 4096
DONE_ENTRY_MAX = 128
WEEK_MAX = 2 ** 31 - 1
PACKAGES_MAX = 24
THREADS_MAX = 256
TRACKS = ("T1", "T2", "T3", "T4")
MEMBERS = (("T1", ("C", "B1", "B2", "B3")),
           ("T2", ("T2-share", "T2-choice")),
           ("T3", ("T3-snaive", "T3-ets", "T3-gbt", "T3-stock")),
           ("T4", ("T4-clim", "T4-sim")))
MEMBER_TRACK = {m: t for t, names in MEMBERS for m in names}
INDEX_KEYS = frozenset({"format", "case", "case_sha256", "week", "subnet_tree", "members", "env"})
ENV_KEYS = frozenset({"lock", "packages", "python", "machine", "cpu", "libc", "threads"})
DONE_KEYS = frozenset({"format", "env", "files", "subnet_tree", "week"})
MACHINES = ("x86_64", "aarch64")

# One code per check, in the order the reader applies them.
PANEL_CODES = (
    "panel-entry",     # a link, a FIFO, a device, a folder where a file belongs or the reverse, a name off the layout
    "panel-owner",     # an entry not owned by the user the caller names
    "panel-extra",     # a case folder for a case not in the set, a file the layout does not name, too many entries
    "panel-missing",   # a case without its folder, its index or one of its member files
    "panel-total",     # the sizes of all files over the folder's cap (from fstat, nothing read)
    "done",            # done.json missing, over its cap, not canonical, or not listing exactly the files present
    "index-size",      # an index over INDEX_MAX bytes
    "index-bytes",     # not ASCII, not one JSON object, a float, or not equal to its canonical re-encoding
    "index-keys",      # a key other than the seven, or one missing
    "index-format",    # format other than cwm-panel/1
    "index-case",      # case or case_sha256 not the manifest line's
    "index-week",      # week not the set's week
    "index-tree",      # subnet_tree not the set's pinned tree
    "index-members",   # members not exactly panel_members(case) in order, or a malformed sha-256 or size
    "index-env",       # env off its rules, or different from another case's (or from done.json's)
    "panel-hash",      # the index's sha-256 not the manifest line's panel_sha256
    "answer-size",     # a member file's size not its index size (checked before it is read), or changed while read
    "answer-hash",     # a member file's sha-256 not its index sha-256
    "answer-void",     # a member answer that parse_answer_file voids: the panel is ours, so this is never a miner's
)

_TREE = re.compile(r"[0-9a-f]{40}")
_CPU = re.compile(r"[0-9a-f]{16}")
_PACKAGE = re.compile(r"[a-z0-9][a-z0-9._-]{0,31}")
_VERSION = re.compile(r"[0-9][0-9A-Za-z._-]{0,23}")
_PYTHON = re.compile(r"3\.(11|12|13)\.[0-9]{1,2}")
_LIBC = re.compile(r"(glibc|musl)-[0-9]{1,3}\.[0-9]{1,3}(\.[0-9]{1,3})?")
_MEMBER_FILE = re.compile(r"([A-Za-z0-9][A-Za-z0-9-]{0,15})\.json")
_NOFOLLOW = os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | _NOFOLLOW
_FILE_FLAGS = os.O_RDONLY | os.O_NONBLOCK | _NOFOLLOW   # O_NONBLOCK: a FIFO is refused after fstat, never waited on
MESSAGE_MAX = 400


class PanelError(ValueError):
    """A panel that cannot be used as it is. `code` is one of PANEL_CODES; the message is one line of printable
    ASCII, at most MESSAGE_MAX characters, whatever the folder holds."""

    def __init__(self, code: str, message: str):
        if code not in PANEL_CODES:
            raise ValueError(f"unknown panel code {code!r}")
        self.code = code
        super().__init__(safe_text(f"{code}: {message}", MESSAGE_MAX))


def _shown(x) -> str:
    return safe_text(x, 80)


@dataclass(frozen=True)
class PanelCase:
    """What the reader needs of one case: its id, its case_sha256 and panel_sha256 from the set's manifest (None
    when the caller has no final manifest yet), its members and its answer cap. panel_case makes one from a record;
    the reader keeps no record, so a set of any size is read in bounded memory."""
    case: str
    case_sha256: str
    panel_sha256: str | None
    members: tuple
    cap: int


def panel_members(record) -> tuple:
    """The members that answer this case, in cwm-panel/1's order: those of every track it has a query on."""
    tracks = {TRACK[q["scenario"]] for q in record.queries}
    return tuple(m for track, names in MEMBERS if track in tracks for m in names)


def panel_case(record, case_sha256: str, panel_sha256: str | None = None) -> PanelCase:
    """The PanelCase of a checked record. case_sha256 is the manifest line's; it must be the record's case_hash
    (ValueError otherwise: the caller's wiring, never a file's)."""
    if case_hash(record.case) != case_sha256:
        raise ValueError("panel_case: case_sha256 is not this record's case_hash")
    if panel_sha256 is not None and (type(panel_sha256) is not str or _HEX64.fullmatch(panel_sha256) is None):
        raise ValueError("panel_case: panel_sha256 must be 64 lowercase hex digits or None")
    return PanelCase(record.case["case"], case_sha256, panel_sha256, panel_members(record), answer_cap(record))


def check_env(env) -> str | None:
    """None if env follows its rules, else why not (a fixed phrase)."""
    if type(env) is not dict or set(env) != ENV_KEYS:
        return f"env must have exactly the keys {sorted(ENV_KEYS)}"
    if type(env["lock"]) is not str or _HEX64.fullmatch(env["lock"]) is None:
        return "env lock must be 64 lowercase hex digits"
    packages = env["packages"]
    if (type(packages) is not list or len(packages) > PACKAGES_MAX
            or not all(type(p) is list and len(p) == 2 and all(type(s) is str for s in p) for p in packages)):
        return f"env packages must be at most {PACKAGES_MAX} [name, version] pairs"
    if not all(_PACKAGE.fullmatch(n) and _VERSION.fullmatch(v) for n, v in packages):
        return "env packages: a name or version off its grammar"
    names = [n for n, _ in packages]
    if names != sorted(names) or len(set(names)) != len(names):
        return "env packages must be sorted by name, each name once"
    if type(env["python"]) is not str or _PYTHON.fullmatch(env["python"]) is None:
        return "env python must be 3.11 to 3.13 as X.Y.Z"
    if type(env["machine"]) is not str or env["machine"] not in MACHINES:
        return f"env machine must be one of {list(MACHINES)}"
    if type(env["cpu"]) is not str or _CPU.fullmatch(env["cpu"]) is None:
        return "env cpu must be 16 lowercase hex digits"
    if type(env["libc"]) is not str or _LIBC.fullmatch(env["libc"]) is None:
        return "env libc must name glibc or musl and its version"
    if type(env["threads"]) is not int or not 1 <= env["threads"] <= THREADS_MAX:
        return f"env threads must be a whole number from 1 to {THREADS_MAX}"
    return None


def _strict_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("a key appears twice")
        out[key] = value
    return out


def _no_float(text):
    raise ValueError("a float")


def _decode(data: bytes):
    """The value of canonical bytes, or None if the bytes are not exactly the canonical bytes of a JSON value."""
    try:
        text = data.decode("ascii")
        obj = json.loads(text, object_pairs_hook=_strict_pairs, parse_float=_no_float, parse_constant=_no_float)
        return obj if canonical(obj) == data else None
    except (UnicodeDecodeError, ValueError, TypeError, RecursionError):
        return None


def _week_ok(week) -> bool:
    return type(week) is int and 0 <= week <= WEEK_MAX


def _check_call(week, tree) -> None:
    if not _week_ok(week):
        raise ValueError(f"week must be a whole number from 0 to {WEEK_MAX}")
    if type(tree) is not str or _TREE.fullmatch(tree) is None:
        raise ValueError("tree must be 40 lowercase hex digits")


def parse_index(data: bytes, case: PanelCase, *, week: int, tree: str) -> tuple[tuple, dict]:
    """(members as ((name, sha256, size), ...), env) of a case's index bytes, or PanelError (index-size to
    index-env, in that order)."""
    where = f"{case.case}/{INDEX_NAME}"
    if len(data) > INDEX_MAX:
        raise PanelError("index-size", f"{where}: {len(data)} bytes, over {INDEX_MAX}")
    obj = _decode(data)
    if type(obj) is not dict:
        raise PanelError("index-bytes", f"{where}: not one JSON object in canonical bytes")
    if set(obj) != INDEX_KEYS:
        raise PanelError("index-keys", f"{where}: keys must be exactly {sorted(INDEX_KEYS)}")
    if obj["format"] != FORMAT:
        raise PanelError("index-format", f"{where}: format is not {FORMAT}")
    if obj["case"] != case.case or obj["case_sha256"] != case.case_sha256:
        raise PanelError("index-case", f"{where}: case or case_sha256 is not the manifest's")
    if type(obj["week"]) is not int or obj["week"] != week:
        raise PanelError("index-week", f"{where}: week is not {week}")
    if obj["subnet_tree"] != tree:
        raise PanelError("index-tree", f"{where}: subnet_tree is not the set's {tree}")
    members = obj["members"]
    if (type(members) is not list or len(members) != len(case.members)
            or not all(type(m) is list and len(m) == 3 for m in members)
            or tuple(m[0] for m in members) != case.members):
        raise PanelError("index-members", f"{where}: members must be exactly {list(case.members)} in that order")
    for name, sha, size in members:
        if type(sha) is not str or _HEX64.fullmatch(sha) is None:
            raise PanelError("index-members", f"{where}: {name}'s sha-256 is not 64 lowercase hex digits")
        if type(size) is not int or not 1 <= size <= case.cap:
            raise PanelError("index-members", f"{where}: {name}'s size must be from 1 to {case.cap}")
    why = check_env(obj["env"])
    if why is not None:
        raise PanelError("index-env", f"{where}: {why}")
    return tuple(tuple(m) for m in members), obj["env"]


def index_bytes(case: PanelCase, *, week: int, tree: str, env: dict, members) -> bytes:
    """A case's index: members are ((name, sha256, size), ...) in panel order. The bytes are read back with
    parse_index before they are returned, so the writer never writes an index the reader refuses (ValueError: our
    own bug)."""
    _check_call(week, tree)
    obj = {"format": FORMAT, "case": case.case, "case_sha256": case.case_sha256, "week": week, "subnet_tree": tree,
           "members": [list(m) for m in members], "env": env}
    data = canonical(obj)
    try:
        parse_index(data, case, week=week, tree=tree)
    except PanelError as e:
        raise ValueError(f"index_bytes would write an index the reader refuses: {e}") from None
    return data


def _files(cases) -> int:
    return sum(1 + len(c.members) for c in cases)


def done_cap(cases) -> int:
    """The most bytes done.json may hold for these cases: DONE_HEAD_MAX + DONE_ENTRY_MAX per file it lists."""
    return DONE_HEAD_MAX + DONE_ENTRY_MAX * _files(cases)


def total_cap(cases, with_done: bool) -> int:
    """The most bytes a panel folder for these cases may hold in all: every file at its own cap."""
    return sum(INDEX_MAX + len(c.members) * c.cap for c in cases) + (done_cap(cases) if with_done else 0)


def done_bytes(*, week: int, tree: str, env: dict, files) -> bytes:
    """done.json's bytes: files are (path, sha256, size) for every file of the folder but done.json."""
    _check_call(week, tree)
    if check_env(env) is not None:
        raise ValueError(f"done_bytes: {check_env(env)}")
    return canonical({"format": DONE_FORMAT, "env": env, "files": sorted([list(f) for f in files]),
                      "subnet_tree": tree, "week": week})


def _parse_done(data: bytes, cap: int, *, week: int, tree: str) -> tuple[dict, dict]:
    if len(data) > cap:
        raise PanelError("done", f"{DONE_NAME}: {len(data)} bytes, over its cap of {cap}")
    obj = _decode(data)
    if type(obj) is not dict or set(obj) != DONE_KEYS:
        raise PanelError("done", f"{DONE_NAME}: not one canonical object with exactly the keys {sorted(DONE_KEYS)}")
    if obj["format"] != DONE_FORMAT or obj["week"] != week or obj["subnet_tree"] != tree:
        raise PanelError("done", f"{DONE_NAME}: not {DONE_FORMAT} of week {week} and tree {tree}")
    why = check_env(obj["env"])
    if why is not None:
        raise PanelError("done", f"{DONE_NAME}: {why}")
    files = obj["files"]
    if type(files) is not list or not all(type(f) is list and len(f) == 3 and type(f[0]) is str
                                          and type(f[1]) is str and _HEX64.fullmatch(f[1])
                                          and type(f[2]) is int and f[2] >= 0 for f in files):
        raise PanelError("done", f"{DONE_NAME}: files must be [path, sha256, size] entries")
    paths = [f[0] for f in files]
    if paths != sorted(paths) or len(set(paths)) != len(paths):
        raise PanelError("done", f"{DONE_NAME}: files must be sorted by path, each once")
    return obj["env"], {f[0]: (f[1], f[2]) for f in files}


# Reading: every component opened from a held descriptor, never a path string.

def _open_folder(path, code_missing: str = "panel-missing") -> int:
    """A descriptor of the folder at path, each component opened with O_NOFOLLOW | O_DIRECTORY from the one before."""
    path = os.fspath(path)
    parts = [p for p in path.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise ValueError("a panel folder path must not hold '..'")
    fd = os.open("/" if path.startswith("/") else ".", _DIR_FLAGS)
    try:
        for part in parts:
            try:
                nxt = os.open(part, _DIR_FLAGS, dir_fd=fd)
            except FileNotFoundError:
                raise PanelError(code_missing, f"{_shown(path)}: missing") from None
            except OSError as e:
                if e.errno in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK):
                    raise PanelError("panel-entry", f"{_shown(path)}: a link or not a folder on the way") from None
                raise PanelError("panel-missing", f"{_shown(path)}: cannot open: {e.strerror}") from None
            os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        os.close(fd)
        raise


def _list(dir_fd: int, cap: int, where: str) -> list:
    """[(name, lstat result)] of a folder, sorted by name; more than cap entries is panel-extra, decided before any
    entry is looked at."""
    names = []
    try:
        with os.scandir(dir_fd) as entries:
            for entry in entries:
                names.append(entry.name)
                if len(names) > cap:
                    raise PanelError("panel-extra", f"{where}: holds more than the {cap} entries its layout allows")
        out = []
        for name in sorted(names):
            out.append((name, os.stat(name, dir_fd=dir_fd, follow_symlinks=False)))
        return out
    except OSError as e:
        raise PanelError("panel-missing", f"{where}: cannot list: {e.strerror}") from None


def _read(dir_fd: int, name: str, limit: int, code: str, where: str, owner: int | None = None) -> bytes:
    """A plain file's bytes: its size from fstat at most limit (code otherwise), read to at most that size + 1, and
    refused (code) if it grew or shrank meanwhile."""
    try:
        fd = os.open(name, _FILE_FLAGS, dir_fd=dir_fd)
    except FileNotFoundError:
        raise PanelError("panel-missing", f"{where}: missing") from None
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.EMLINK):
            raise PanelError("panel-entry", f"{where}: a link") from None
        raise PanelError("panel-missing", f"{where}: cannot open: {e.strerror}") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise PanelError("panel-entry", f"{where}: not a plain file")
        if owner is not None and info.st_uid != owner:
            raise PanelError("panel-owner", f"{where}: not owned by uid {owner}")
        size = info.st_size
        if size > limit:
            raise PanelError(code, f"{where}: {size} bytes, over {limit}")
        chunks, got = [], 0
        while got <= size:
            chunk = os.read(fd, min(1 << 20, size + 1 - got))
            if not chunk:
                break
            chunks.append(chunk)
            got += len(chunk)
        if got != size:
            raise PanelError(code, f"{where}: changed size while it was read")
        return b"".join(chunks)
    except OSError as e:
        raise PanelError("panel-missing", f"{where}: cannot read: {e.strerror}") from None
    finally:
        os.close(fd)


@dataclass(frozen=True)
class _Index:
    sha256: str
    members: tuple      # ((name, sha256, size), ...)


class Panel:
    """A panel folder read whole by read_panel: per case, its index's sha-256 and its members' (name, sha-256, size).
    It holds no answer: member_bytes and parsed read a member file again, by the same rules, each time they are
    called, and check it against the index, so a file changed after read_panel is refused when it is used."""

    def __init__(self, folder, cases: dict, env: dict, owner: int | None, panel_cases: dict, *, _token=None):
        if _token is not _MADE:
            raise TypeError("a Panel comes only from read_panel")
        self.folder = os.fspath(folder)
        self.cases = cases
        self.env = env
        self.owner = owner
        self._panel_cases = panel_cases

    def members(self, case: str) -> tuple:
        """The case's member names, in panel order."""
        return tuple(m[0] for m in self.cases[case].members)

    def member_bytes(self, case: str, name: str) -> bytes:
        """A member file's bytes, checked against the index (answer-size, answer-hash) as read_panel checked it."""
        entry = dict((m[0], m) for m in self.cases[case].members).get(name)
        if entry is None:
            raise KeyError(f"{case} has no member {name}")
        _, sha, size = entry
        return read_member(self.folder, case, name, sha, size, self.owner)

    def parsed(self, case: str, name: str, record):
        """A member's answer, read by parse_answer_file with this record, which must be the case's (the manifest's
        case_sha256: ValueError otherwise, our wiring). A void answer is answer-void: the panel is ours, so a void
        member is our fault, never a member silently missing."""
        pc = self._panel_cases[case]
        if record.case.get("case") != case or case_hash(record.case) != pc.case_sha256:
            raise ValueError(f"parsed: the record given is not case {case} of the manifest")
        data = self.member_bytes(case, name)
        answer = parse_answer_file(data, record)
        if answer.sha256 != dict((m[0], m[1]) for m in self.cases[case].members)[name] \
                or answer.case_sha256 != pc.case_sha256:
            raise PanelError("answer-hash", f"{case}/{name}.json: the parsed answer is not bound to the index")
        if answer.void is not None:
            raise PanelError("answer-void", f"{case}/{name}.json: the panel's answer is void: {answer.void}")
        return answer

    def check_answers(self, records) -> int:
        """Parse every member answer once, records in the panel's case order (one record per case), and drop each;
        answer-void on the first void one. Returns the number of answers read."""
        order = sorted(self.cases)
        n = seen = 0
        for record in records:
            if seen >= len(order) or record.case.get("case") != order[seen]:
                raise ValueError("check_answers: give one record per case, in case-id order")
            for name in self.members(order[seen]):
                self.parsed(order[seen], name, record)
                n += 1
            seen += 1
        if seen != len(order):
            raise ValueError("check_answers: give one record per case, in case-id order")
        return n


_MADE = object()


def read_member(folder, case: str, name: str, sha256: str, size: int, owner: int | None = None) -> bytes:
    """One member file's bytes, read by the reader's rules (no link followed at any level, a plain file, at most size
    bytes plus one) and checked against the entry read_panel took from the case's index: its size (answer-size) and
    sha-256 (answer-hash). The entry must come from a Panel (Panel.cases[case].members): a process that was handed
    the entry, and not the Panel, reads the file with the same checks."""
    if _CASE_ID.fullmatch(case) is None or MEMBER_TRACK.get(name) is None or type(size) is not int \
            or type(sha256) is not str or _HEX64.fullmatch(sha256) is None:
        raise ValueError("read_member: a case id, a member name, a sha-256 and a size")
    where = f"{case}/{name}.json"
    root = _open_folder(folder)
    try:
        sub = _open_case(root, case)
        try:
            data = _read(sub, f"{name}.json", size, "answer-size", where, owner)
        finally:
            os.close(sub)
    finally:
        os.close(root)
    if len(data) != size:
        raise PanelError("answer-size", f"{where}: {len(data)} bytes, not the index's {size}")
    if hashlib.sha256(data).hexdigest() != sha256:
        raise PanelError("answer-hash", f"{where}: its sha-256 is not the index's")
    return data


def _open_case(root: int, case: str) -> int:
    try:
        return os.open(case, _DIR_FLAGS, dir_fd=root)
    except FileNotFoundError:
        raise PanelError("panel-missing", f"{case}: missing") from None
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK):
            raise PanelError("panel-entry", f"{case}: a link or not a folder") from None
        raise PanelError("panel-missing", f"{case}: cannot open: {e.strerror}") from None


def read_panel(folder, cases, *, week: int, tree: str, done=None, owner: int | None = None,
               done_owner: int | None = None) -> Panel:
    """Read and check a whole panel folder for these cases (PanelCase items, each case once) and return its Panel,
    or raise PanelError (module docstring: the codes and their order). It never returns part of a panel.

    week and tree: the set's week and the subnet tree the set's record pins. done: None for a set's panel folder
    (which holds no done.json), "here" for a folder the panel command made (done.json at its top, listing every
    other file), or the path of the folder of the panel command's done.json when the files were copied from it (the
    set's score/panel/ checked against its maker's own done.json, never against a copy). owner: the uid every entry
    must belong to; it must be given with done="here", whose writer is another user. done_owner: the uid that must
    own the maker's done.json; it must be given with a done path. A case's panel_sha256, when given, must be the
    sha-256 of its index; with done, every listed sha-256 and size must be the file's."""
    _check_call(week, tree)
    cases = list(cases)
    if not all(type(c) is PanelCase for c in cases) or len({c.case for c in cases}) != len(cases):
        raise ValueError("read_panel: cases must be PanelCase items, each case once")
    if done == "here" and owner is None:
        raise ValueError("read_panel: done='here' needs owner, the uid of the panel's maker")
    external = done is not None and done != "here"
    if external and done_owner is None:
        raise ValueError("read_panel: a done path needs done_owner, the uid of the panel's maker")
    by_case = {c.case: c for c in sorted(cases, key=lambda c: c.case)}
    root = _open_folder(folder)
    opened: dict = {}
    try:
        # The folder as a whole: list every entry the layout allows, then each check over all of them in turn.
        top = _list(root, len(by_case) + (1 if done == "here" else 0), "the panel folder")
        inner: dict = {}
        for name, info in top:
            if _CASE_ID.fullmatch(name) and stat.S_ISDIR(info.st_mode) and name in by_case:
                opened[name] = _open_case(root, name)
                inner[name] = _list(opened[name], 1 + len(by_case[name].members), name)
        entries = [(name, info) for name, info in top] + \
                  [(f"{case}/{name}", info) for case, items in sorted(inner.items()) for name, info in items]
        for path, info in entries:                                                    # panel-entry
            if "/" in path:
                name = path.split("/")[1]
                ok = (name == INDEX_NAME or _MEMBER_FILE.fullmatch(name) is not None) and stat.S_ISREG(info.st_mode)
                what = "a plain file named index.json or <member>.json"
            elif path == DONE_NAME and done == "here":
                ok, what = stat.S_ISREG(info.st_mode), "a plain file"
            else:
                ok = _CASE_ID.fullmatch(path) is not None and stat.S_ISDIR(info.st_mode)
                what = "a folder named by a case id"
            if not ok:
                raise PanelError("panel-entry", f"{_shown(path)}: must be {what}, not a link or anything else")
        external_fd = None
        if external:
            external_fd = _open_folder(done, "done")
            opened["\0done"] = external_fd
        if owner is not None:                                                         # panel-owner
            if os.fstat(root).st_uid != owner:
                raise PanelError("panel-owner", f"the panel folder is not owned by uid {owner}")
            for path, info in entries:
                if info.st_uid != owner:
                    raise PanelError("panel-owner", f"{_shown(path)}: not owned by uid {owner}")
        if external:
            try:
                info = os.stat(DONE_NAME, dir_fd=external_fd, follow_symlinks=False)
            except FileNotFoundError:
                raise PanelError("done", f"the maker's {DONE_NAME}: missing") from None
            if stat.S_ISREG(info.st_mode) and info.st_uid != done_owner:
                raise PanelError("panel-owner", f"the maker's {DONE_NAME}: not owned by uid {done_owner}")
        for path, _ in entries:                                                       # panel-extra
            if "/" in path:
                case, name = path.split("/")
                if name != INDEX_NAME and name[:-5] not in by_case[case].members:
                    raise PanelError("panel-extra", f"{_shown(path)}: not a member of {case}")
            elif path != DONE_NAME and path not in by_case:
                raise PanelError("panel-extra", f"{_shown(path)}: not a case of the set")
        for case, pc in by_case.items():                                              # panel-missing
            present = {name for name, _ in inner.get(case, [])}
            if case not in inner:
                raise PanelError("panel-missing", f"{case}: missing")
            for name in (INDEX_NAME, *(f"{m}.json" for m in pc.members)):
                if name not in present:
                    raise PanelError("panel-missing", f"{case}/{name}: missing")
        sizes = {path: info.st_size for path, info in entries if "/" in path}     # the case files
        cap = total_cap(cases, with_done=done == "here")                              # panel-total
        if sum(info.st_size for path, info in entries if "/" in path or path == DONE_NAME) > cap:
            raise PanelError("panel-total", f"the panel folder holds more than its cap of {cap} bytes")
        listed = None
        done_env = None
        if done is not None:                                                          # done
            fd = external_fd if external else root
            where = f"the maker's {DONE_NAME}" if external else DONE_NAME
            if not external and DONE_NAME not in {name for name, _ in top}:
                raise PanelError("done", f"{DONE_NAME}: missing")
            data = _read(fd, DONE_NAME, done_cap(cases), "done", where, done_owner if external else owner)
            done_env, listed = _parse_done(data, done_cap(cases), week=week, tree=tree)
            if set(listed) != set(sizes):
                odd = sorted(set(listed) ^ set(sizes))[0]
                raise PanelError("done", f"{where}: lists not exactly the files present ({_shown(odd)})")
            for path, (_, size) in sorted(listed.items()):
                if size != sizes[path]:
                    raise PanelError("done", f"{where}: {_shown(path)}'s size is not the file's")
        # The cases, in case-id order.
        out: dict = {}
        env = done_env
        for case, pc in by_case.items():
            sub = opened[case]
            data = _read(sub, INDEX_NAME, INDEX_MAX, "index-size", f"{case}/{INDEX_NAME}", owner)
            members, case_env = parse_index(data, pc, week=week, tree=tree)
            if env is None:
                env = case_env
            elif case_env != env:
                raise PanelError("index-env", f"{case}/{INDEX_NAME}: env differs from "
                                 f"{'done.json' if done_env is not None else 'another case'}'s")
            sha = hashlib.sha256(data).hexdigest()
            if pc.panel_sha256 is not None and sha != pc.panel_sha256:
                raise PanelError("panel-hash", f"{case}/{INDEX_NAME}: its sha-256 is not the manifest's panel_sha256")
            if listed is not None and listed[f"{case}/{INDEX_NAME}"][0] != sha:
                raise PanelError("done", f"{case}/{INDEX_NAME}: its sha-256 is not the one done.json lists")
            for name, msha, size in members:
                where = f"{case}/{name}.json"
                if sizes[where] != size:
                    raise PanelError("answer-size", f"{where}: {sizes[where]} bytes, not the index's {size}")
                body = _read(sub, f"{name}.json", size, "answer-size", where, owner)
                got = hashlib.sha256(body).hexdigest()
                if got != msha:
                    raise PanelError("answer-hash", f"{where}: its sha-256 is not the index's")
                if listed is not None and listed[where][0] != got:
                    raise PanelError("done", f"{where}: its sha-256 is not the one done.json lists")
            out[case] = _Index(sha, members)
        return Panel(folder, out, env, owner, by_case, _token=_MADE)
    finally:
        for fd in opened.values():
            os.close(fd)
        os.close(root)


# The checkout's tree, computed as git computes it, over every file present.

class CheckoutError(ValueError):
    """A checkout that is not exactly a tree's files: a link, a special file, an empty folder, a name git cannot
    hold, or a file it cannot read."""


def _tree_of(dir_fd: int, where: str) -> bytes:
    rows = []
    with os.scandir(dir_fd) as it:
        names = sorted(e.name for e in it)
    if not names:
        raise CheckoutError(f"{_shown(where)}: an empty folder, which no tree holds")
    for name in names:
        info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        raw = os.fsencode(name)
        if b"\0" in raw or b"/" in raw:
            raise CheckoutError(f"{_shown(where)}/{_shown(name)}: a name no tree holds")
        if stat.S_ISDIR(info.st_mode):
            sub = os.open(name, _DIR_FLAGS, dir_fd=dir_fd)
            try:
                rows.append((raw + b"/", b"40000 " + raw + b"\0" + _tree_of(sub, f"{where}/{name}")))
            finally:
                os.close(sub)
        elif stat.S_ISREG(info.st_mode):
            fd = os.open(name, _FILE_FLAGS, dir_fd=dir_fd)
            try:
                h = hashlib.sha1(b"blob %d\0" % info.st_size)
                got = 0
                while chunk := os.read(fd, 1 << 20):
                    h.update(chunk)
                    got += len(chunk)
                if got != info.st_size:
                    raise CheckoutError(f"{_shown(where)}/{_shown(name)}: changed while it was read")
            finally:
                os.close(fd)
            mode = b"100755" if info.st_mode & stat.S_IXUSR else b"100644"
            rows.append((raw, mode + b" " + raw + b"\0" + h.digest()))
        else:
            raise CheckoutError(f"{_shown(where)}/{_shown(name)}: a link or special file, which this checkout "
                                "must not hold")
    body = b"".join(row for _, row in sorted(rows))
    return hashlib.sha1(b"tree %d\0" % len(body) + body).digest()


def tree_hash(root) -> str:
    """The git tree hash of every file under root, computed in Python as git computes it, from the files themselves:
    no git command and no .git folder is used, so it works on a plain extract and no GIT_* variable changes it.
    Every entry counts: a file the tree does not hold (a stray module, a __pycache__ folder, a .git folder) gives
    another hash. Links, special files and empty folders are refused (CheckoutError). It checks what is on disk; it
    cannot vouch for what the interpreter already loaded."""
    try:
        fd = _open_folder(root)
    except PanelError as e:
        raise CheckoutError(str(e)) from None
    try:
        return _tree_of(fd, str(root)).hex()
    finally:
        os.close(fd)

