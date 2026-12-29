"""A network's name, as the contract, the command line's --network, a heartbeat and every week file take it.

This module imports nothing that reaches the network, so the runner and the week files can use it without loading
urllib, http or ssl (invoera.status re-exports both names for its callers).
"""
from __future__ import annotations

import re

__all__ = ["NETWORK_RULE", "is_network"]

_NETWORK = re.compile(r"[a-z0-9-]{1,32}")
NETWORK_RULE = "a network's name: 1 to 32 of a-z, 0-9 and -, such as finney or test"


def is_network(x) -> bool:
    """x is a network's name as the contract, the command line's --network, a heartbeat and every week file take it
    (NETWORK_RULE). A node's address is not a name: it goes to --chain-endpoint, and into no file."""
    return isinstance(x, str) and _NETWORK.fullmatch(x) is not None
