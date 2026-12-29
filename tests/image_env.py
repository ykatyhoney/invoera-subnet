"""The validator image, for tests: whether this machine is it, and a process started in its environment.

The barrier (invoera.arch.image) holds only in a process that runs the image's files in the machine class's exact
environment, so the tests that need it run their check in a child started that way (child), and are marked
image_only: on any other machine they skip with one reason, the barrier's own refusal. The public CI runs inside the
image, where they run.

Only the barrier's own refusal (invoera.arch.image.Refusal) counts as another machine. Any other failure of the
machine check (a bug in the barrier, say) fails each of these tests everywhere. A refusal on the image itself (a wrong
pin in the manifest or the known answer) would look the same as another machine, so a run inside the image declares
it with INVOERA_IMAGE=1: there the refusal fails each of these tests instead.
"""
import functools
import os
import subprocess
import sys
from pathlib import Path

import pytest

from invoera.arch import image

ROOT = Path(__file__).resolve().parents[1]
# A child of the checkout under test: its own code first on the path (python -I ignores PYTHONPATH).
START = "import sys; sys.path[:0] = [sys.argv.pop(1)]; "


def child(code: str, *args: str, env: dict | None = None, timeout: float = 120) -> subprocess.CompletedProcess:
    """Run code in a python -I child in the machine class's environment (or env)."""
    return subprocess.run([sys.executable, "-I", "-c", START + code, str(ROOT), *args], cwd=ROOT,
                          env=dict(image.ENVIRONMENT) if env is None else env, capture_output=True, text=True,
                          timeout=timeout)


PASSED, REFUSED, BROKEN = "passed", "refused", "broken"
_PROBE = ("from invoera.arch import image, pack\n"
          "try:\n    pack.machine_check()\n"
          "except image.Refusal as e:\n    print('REFUSED', e)\n"
          "else:\n    print('PASSED')\n")


def outcome(out: subprocess.CompletedProcess) -> tuple[str, str | None]:
    """(PASSED, None), (REFUSED, the refusal) or (BROKEN, what failed) from the machine-check child's run."""
    text = out.stdout.strip()
    if out.returncode == 0 and text == "PASSED":
        return PASSED, None
    if out.returncode == 0 and text.startswith("REFUSED ") and "\n" not in text:
        return REFUSED, text[len("REFUSED "):]
    lines = (out.stderr or out.stdout or "no output").strip().splitlines()
    return BROKEN, f"exit {out.returncode}: {lines[-1] if lines else 'no output'}"


@functools.lru_cache(maxsize=1)
def refusal() -> tuple[str, str | None]:
    """The machine check in a clean child: (PASSED, None) on the validator image, (REFUSED, the barrier's refusal)
    on another machine, (BROKEN, the error) when it fails in any other way."""
    return outcome(child(_PROBE))


def declared() -> bool:
    """Whether this run says it is inside the validator image (INVOERA_IMAGE=1)."""
    return os.environ.get("INVOERA_IMAGE") == "1"


def image_mark(f, state: tuple[str, str | None], inside: bool):
    """f as it runs: unchanged on the image; skipped with the refusal as the one reason on another machine, unless
    the run says it is inside the image, where it fails; failing everywhere when the check broke."""
    kind, why = state
    if kind == PASSED:
        return f
    if kind == REFUSED and not inside:
        return pytest.mark.skipif(True, reason=f"NOT THE VALIDATOR IMAGE, so its tests skip: {why}")(f)
    said = (f"INVOERA_IMAGE=1 says this is the validator image, and the barrier refuses: {why}" if kind == REFUSED
            else f"the machine check failed, not with the barrier's refusal: {why}")

    @functools.wraps(f)
    def failed(*args, **kwargs):
        pytest.fail(said)
    return failed


def image_only(f):
    """Run f only on the validator image (see image_mark)."""
    return image_mark(f, refusal(), declared())
