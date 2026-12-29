"""invoera.network: a network's name in a module that reaches no network."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NETWORK_MODULES = ("ssl", "_ssl", "socket", "_socket", "http", "http.client", "urllib.request", "urllib.error",
                   "invoera.status")


def test_the_week_record_loads_nothing_that_reaches_the_network():
    """The week record and the commitment (which the pack digest uses, and so the runner) check a network's name
    without loading ssl, socket, http or urllib.request, whose libraries a runner would map."""
    code = ("import sys\nsys.path[:0] = [sys.argv[1]]\n"
            "import invoera.network, invoera.weekrecord, invoera.commitment\n"
            f"print(sorted(set(sys.modules) & set({NETWORK_MODULES!r})))")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "[]", (out.stdout, out.stderr[-400:])


def test_a_networks_name_has_one_home_and_status_re_exports_it():
    from invoera import contract, network, status, weekfiles, weekrecord
    assert status.is_network is network.is_network and status.NETWORK_RULE is network.NETWORK_RULE
    assert contract.is_network is network.is_network and contract.NETWORK_RULE is network.NETWORK_RULE
    assert weekrecord.is_network is network.is_network and weekfiles.is_network is network.is_network
    assert [network.is_network(x) for x in ("finney", "test", "a" * 32, "a" * 33, "", "Finney", "ws://x", "a_b", 1)] == \
        [True, True, True, False, False, False, False, False, False]
