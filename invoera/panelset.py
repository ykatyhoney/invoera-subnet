"""The panel command: every baseline panel member answers every case of a set once, into a cwm-panel/1 folder.

    python -I -B -X pycache_prefix=<a fresh empty folder> -c "import sys; sys.path.insert(0, '<checkout>'); \\
        import runpy; runpy.run_module('invoera.panelset', run_name='__main__')" \\
        make --cases <folder of case files> --out <new folder> --week W --tree <40 hex>

<checkout> is the absolute path of the subnet code the set's record pins (a plain extract: no .git is needed or
used). The command reads only the case files in --cases (each c_<16 hex>.json, a plain file, nothing else in the
folder) and the code; it is never given a truth. It writes --out in the layout of invoera.panelfmt: per case its
folder with one answer file per member (exactly invoera.answers.answer_bytes's bytes) and index.json, then done.json
last (written to a temporary name, synced, renamed). Each member answers each case with the case's panel seed
(invoera.scorecheck.panel_seed), the cases in case-id order, nothing carried from one case to the next, so a re-run
under the same env gives the same bytes. Every answer it writes is read back by invoera.answers.parse_answer_file
first: one the reader would void is our own fault, and the command stops.

Re-runs: if --out holds a done.json that checks (invoera.panelfmt.read_panel), it writes nothing and exits 0; if
--out exists without one, it is removed and made again only if it is this command's own unfinished folder: nothing
in it but case-id folders holding index.json or <member>.json files, and .done.json.tmp, every entry a plain file or
folder owned by this uid (no link is followed). Anything else in it is refused, and nothing is removed; a folder
that changes while it is removed stops the run. A done.json
that does not check is refused, and nothing is removed. Files are written 0640 and folders 0750 whatever the umask, so
the panel group reads them and nobody else does.

Before anything it refuses to start (exit 2, one line) unless: Python runs isolated (-I), writes no bytecode (-B),
with a pycache prefix outside the checkout; the code it imported lies under <checkout>; the tree hash of <checkout>,
computed over every file in it (invoera.panelfmt.tree_hash), is --tree; requirements/panel.lock is in the checkout
and every package it pins is installed at its pinned version; LightGBM imports. These checks catch an honest
mistake (a wrong folder, a stray file, an unpinned install). They are not a barrier: by the time they run, Python's
start-up and site-packages have already run. The barrier is how the checkout and its environment are installed and
started, which is outside this command.

Exit status: 0 done, 2 refused (one line on stderr says why).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import stat
import sys
from pathlib import Path

from invoera import panelfmt
from invoera.answers import answer_bytes, parse_answer_file
from invoera.safetext import safe_text
from invoera.schema import CaseError, case_hash, check_case

LOCK = Path("requirements") / "panel.lock"
THREADS = 1              # every member runs on one thread: what env records, and what a rebuild must use
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s\\;]+)", re.M)
_CASE_FILE = re.compile(r"(c_[0-9a-f]{16})\.json")
_NOFOLLOW = os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
CASE_MAX_BYTES = 64 << 20


class Refused(Exception):
    """The command will not run, or stops: one line, for the operator."""


def pins(lock: bytes) -> list[list[str]]:
    """[[name, version], ...] of a hash-pinned lock (name==version lines), names normalised, sorted."""
    out = {}
    for name, version in _PIN.findall(lock.decode("utf-8")):
        out[re.sub(r"[-_.]+", "-", name).lower()] = version
    return sorted([name, version] for name, version in out.items())


def _cpu() -> str:
    model = platform.processor() or ""
    try:
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return hashlib.sha256(model.encode("utf-8", "replace")).hexdigest()[:16]


def current_env(lock: bytes) -> dict:
    """The env this process runs under, as cwm-panel/1 records it."""
    libc, version = platform.libc_ver()
    return {"lock": hashlib.sha256(lock).hexdigest(), "packages": pins(lock),
            "python": platform.python_version(), "machine": platform.machine(), "cpu": _cpu(),
            "libc": f"{libc or 'unknown'}-{version or '0.0'}", "threads": THREADS}


def start_checks(checkout: Path, tree: str) -> bytes:
    """Refused unless the start is as the module docstring says; the lock's bytes."""
    if not sys.flags.isolated:
        raise Refused("Python must run isolated (-I)")
    if not sys.dont_write_bytecode:
        raise Refused("Python must write no bytecode (-B)")
    prefix = sys.pycache_prefix
    if not prefix or Path(prefix).resolve().is_relative_to(checkout):
        raise Refused("Python must run with -X pycache_prefix=<a folder outside the checkout>")
    here = Path(__file__).resolve()
    if not here.is_relative_to(checkout) or not Path(panelfmt.__file__).resolve().is_relative_to(checkout):
        raise Refused(f"the code imported is not under {safe_text(str(checkout))}")
    try:
        got = panelfmt.tree_hash(checkout)
    except panelfmt.CheckoutError as e:
        raise Refused(f"the checkout is not a plain tree: {e}") from None
    if got != tree:
        raise Refused(f"the checkout's tree is {got}, not --tree {tree}")
    try:
        lock = (checkout / LOCK).read_bytes()
    except OSError:
        raise Refused(f"no {LOCK} in the checkout") from None
    for name, version in pins(lock):
        try:
            have = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            raise Refused(f"{name} is pinned at {version} but not installed") from None
        if have != version:
            raise Refused(f"{name} is installed at {safe_text(have)}, pinned at {version}")
    if importlib.util.find_spec("lightgbm") is None:
        raise Refused("LightGBM is not installed: the panel is never run without its tree members")
    return lock


def read_cases(folder) -> list:
    """[(record, case_sha256)] of the case files in folder, in case-id order. Every entry must be a plain file
    named c_<16 hex>.json, opened without following a link; anything else in the folder refuses the run."""
    try:
        root = panelfmt._open_folder(folder)
    except panelfmt.PanelError as e:
        raise Refused(f"--cases: {e}") from None
    out = []
    try:
        with os.scandir(root) as it:
            names = sorted(e.name for e in it)
        for name in names:
            m = _CASE_FILE.fullmatch(name)
            if m is None:
                raise Refused(f"--cases holds {safe_text(name, 80)}, which is not a case file")
            try:
                fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | _NOFOLLOW, dir_fd=root)
            except OSError as e:
                raise Refused(f"--cases/{name}: cannot open ({e.strerror})") from None
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size > CASE_MAX_BYTES:
                    raise Refused(f"--cases/{name}: not a plain file of at most {CASE_MAX_BYTES} bytes")
                with os.fdopen(os.dup(fd), "rb") as f:
                    data = f.read(CASE_MAX_BYTES + 1)
            finally:
                os.close(fd)
            try:
                record = check_case(json.loads(data.decode("utf-8")))
            except (UnicodeDecodeError, ValueError, RecursionError, CaseError) as e:
                raise Refused(f"--cases/{name}: {safe_text(str(e).splitlines()[0] if str(e) else e)}") from None
            if record.case["case"] != m.group(1):
                raise Refused(f"--cases/{name}: holds case {safe_text(record.case['case'], 40)}")
            out.append((record, case_hash(record.case)))
    finally:
        os.close(root)
    return out


FILE_MODE, FOLDER_MODE = 0o640, 0o750


def _write(dir_fd: int, name: str, data: bytes) -> None:
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, FILE_MODE, dir_fd=dir_fd)
    try:
        os.fchmod(fd, FILE_MODE)            # whatever the umask
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)


_TMP_DONE = f".{panelfmt.DONE_NAME}.tmp"
_OUR_FILES = {panelfmt.INDEX_NAME, *(f"{m}.json" for _, names in panelfmt.MEMBERS for m in names)}


def _remove_unfinished(out: Path) -> None:
    """Remove out, an unfinished folder of this command, after checking every entry: case-id folders holding only
    index.json and <member>.json, and .done.json.tmp, each a plain file or folder owned by this uid, found without
    following a link. Anything else refuses the run before anything is removed. Every step goes through descriptors
    held from the check on, the last removal of out included (through its parent's); a folder changed while it is
    removed stops the run with Refused."""
    me = os.getuid()
    if out.name in ("", ".", ".."):
        raise Refused("--out must name a folder: not '.', '..' or a root")
    try:
        parent = panelfmt._open_folder(out.parent)
    except panelfmt.PanelError as e:
        raise Refused(f"--out: {e}") from None
    held = [parent]
    try:
        try:
            root = panelfmt._open_folder(out)
        except panelfmt.PanelError as e:
            raise Refused(f"--out: {e}") from None
        held.append(root)

        def foreign(what: str):
            return Refused(f"--out holds {safe_text(what, 120)}, which this command did not write: nothing removed")
        plan = []                           # (dir_fd, name, is_folder), checked whole before anything is removed
        try:
            mine = os.fstat(root)
            seen = os.stat(out.name, dir_fd=parent, follow_symlinks=False)
            if (seen.st_dev, seen.st_ino) != (mine.st_dev, mine.st_ino):
                raise Refused("--out changed while it was checked: nothing removed")
            if mine.st_uid != me:
                raise foreign("a folder owned by another user")
            for name in sorted(os.listdir(root)):
                info = os.stat(name, dir_fd=root, follow_symlinks=False)
                if info.st_uid != me:
                    raise foreign(name)
                if name == _TMP_DONE and stat.S_ISREG(info.st_mode):
                    plan.append((root, name, False))
                    continue
                if panelfmt._CASE_ID.fullmatch(name) is None or not stat.S_ISDIR(info.st_mode):
                    raise foreign(name)
                try:
                    sub = os.open(name, os.O_RDONLY | os.O_DIRECTORY | _NOFOLLOW, dir_fd=root)
                except OSError:
                    raise foreign(name) from None
                held.append(sub)
                if os.fstat(sub).st_ino != info.st_ino:
                    raise foreign(name)
                for inner in sorted(os.listdir(sub)):
                    got = os.stat(inner, dir_fd=sub, follow_symlinks=False)
                    if inner not in _OUR_FILES or not stat.S_ISREG(got.st_mode) or got.st_uid != me:
                        raise foreign(f"{name}/{inner}")
                    plan.append((sub, inner, False))
                plan.append((root, name, True))
        except OSError:
            raise Refused("--out changed while it was checked: nothing removed") from None
        try:
            for dir_fd, name, folder in plan:
                if folder:
                    os.rmdir(name, dir_fd=dir_fd)
                else:
                    os.unlink(name, dir_fd=dir_fd)
            seen = os.stat(out.name, dir_fd=parent, follow_symlinks=False)
            if (seen.st_dev, seen.st_ino) != (mine.st_dev, mine.st_ino):
                raise Refused("--out changed while it was removed: stopped")
            os.rmdir(out.name, dir_fd=parent)
        except OSError:
            raise Refused("--out changed while it was removed: stopped") from None
    finally:
        for fd in held:
            os.close(fd)


def make(cases_folder, out, *, week: int, tree: str, env: dict, answer=None) -> str:
    """Write the panel of every case in cases_folder into out (module docstring); the sha-256 of done.json.
    answer(name, record, seed) gives a member's answer object (invoera.scorecheck.panel_answer when None)."""
    from invoera.scorecheck import panel_seed
    if answer is None:
        from invoera.scorecheck import panel_answer as answer
    found = read_cases(cases_folder)
    pcs = [panelfmt.panel_case(record, sha) for record, sha in found]
    out = Path(out)
    if out.is_symlink():
        raise Refused("--out is a link")
    if out.exists():
        if (out / panelfmt.DONE_NAME).exists():
            try:
                panelfmt.read_panel(out, pcs, week=week, tree=tree, done="here", owner=os.getuid())
            except panelfmt.PanelError as e:
                raise Refused(f"--out holds a done.json that does not check: {e}") from None
            return hashlib.sha256((out / panelfmt.DONE_NAME).read_bytes()).hexdigest()
        _remove_unfinished(out)             # only our own unfinished folder: made again from the start
    os.mkdir(out, FOLDER_MODE)
    root = panelfmt._open_folder(out)
    os.fchmod(root, FOLDER_MODE)
    files = []
    try:
        for (record, _), pc in zip(found, pcs):
            os.mkdir(pc.case, FOLDER_MODE, dir_fd=root)
            sub = os.open(pc.case, os.O_RDONLY | os.O_DIRECTORY | _NOFOLLOW, dir_fd=root)
            try:
                os.fchmod(sub, FOLDER_MODE)
                members = []
                seed = panel_seed(record)
                for name in pc.members:
                    data = answer_bytes(answer(name, record, seed))
                    parsed = parse_answer_file(data, record)
                    if parsed.void is not None:
                        raise Refused(f"{pc.case}: member {name}'s answer would be void ({parsed.void}): our fault")
                    _write(sub, f"{name}.json", data)
                    sha = hashlib.sha256(data).hexdigest()
                    members.append((name, sha, len(data)))
                    files.append((f"{pc.case}/{name}.json", sha, len(data)))
                index = panelfmt.index_bytes(pc, week=week, tree=tree, env=env, members=members)
                _write(sub, panelfmt.INDEX_NAME, index)
                files.append((f"{pc.case}/{panelfmt.INDEX_NAME}", hashlib.sha256(index).hexdigest(), len(index)))
                os.fsync(sub)
            finally:
                os.close(sub)
        done = panelfmt.done_bytes(week=week, tree=tree, env=env, files=files)
        tmp = _TMP_DONE
        _write(root, tmp, done)
        os.rename(tmp, panelfmt.DONE_NAME, src_dir_fd=root, dst_dir_fd=root)
        os.fsync(root)
    finally:
        os.close(root)
    return hashlib.sha256(done).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="invoera.panelset", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    mk = sub.add_parser("make", help="answer every case with every panel member")
    mk.add_argument("--cases", required=True, type=Path)
    mk.add_argument("--out", required=True, type=Path)
    mk.add_argument("--week", required=True, type=int)
    mk.add_argument("--tree", required=True)
    a = ap.parse_args(argv)
    for name in THREAD_VARIABLES:      # before numpy is imported, which happens only in make
        os.environ[name] = str(THREADS)
    try:
        if not 0 <= a.week <= panelfmt.WEEK_MAX or not re.fullmatch(r"[0-9a-f]{40}", a.tree):
            raise Refused("--week must be a week number and --tree 40 lowercase hex digits")
        checkout = Path(panelfmt.__file__).resolve().parent.parent
        lock = start_checks(checkout, a.tree)
        env = current_env(lock)
        why = panelfmt.check_env(env)
        if why is not None:
            raise Refused(f"this machine's env cannot be recorded: {why}")
        make(a.cases, a.out, week=a.week, tree=a.tree, env=env)
    except Refused as e:
        print(safe_text(f"refused: {e}", 400), file=sys.stderr)
        return 2
    except OSError as e:
        print(safe_text(f"refused: {e.strerror or e}", 400), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
