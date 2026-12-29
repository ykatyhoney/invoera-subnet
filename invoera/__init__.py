"""The Invoera library shared by the miner, the validator and their tools."""

__version__ = "0.3.0"


def _version_key(version: str) -> int:
    """major.minor.patch as one integer, two decimal digits each for minor and patch: 0.3.0 is 300."""
    major, minor, patch = (int(part) for part in version.split("."))
    return (major * 100 + minor) * 100 + patch


# Every weight update carries this key. Raising the chain's weights_version to it makes the release mandatory.
VERSION_KEY = _version_key(__version__)
