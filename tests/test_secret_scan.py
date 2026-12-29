"""Guard against committed secrets: every file under version control is checked for credentials.

Two kinds of rule. Path rules refuse files that should never be versioned at all (env files, key stores, wallet
folders, weight files). Content rules look for the shape of real credentials (cloud, code-hosting, model-hub,
payment and chat tokens, API keys, private keys, a database URL that spells out its password, a mnemonic written
into code). A report gives the file, the line and the kind of secret, and never echoes what matched. To keep a
deliberately fake value on a line, end the line with the marker `secret-scan: allow`.
"""
from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
IN_GIT = (REPO / ".git").exists()
Problem = tuple  # (path, line number or 0 for the name itself, kind)
MARKER = "secret-scan: allow"
LARGEST_FILE = 2 << 20  # bytes; anything bigger is checked by name only

# Path rules: (what the file would be, the pattern, a pattern of names that are fine after all).
PATH_RULES = (
    ("an env file", r"(^|/)\.env(\.[^/]*)?$", r"\.(example|sample|template)$"),
    ("a key or weights file", r"(?i)\.(pem|key|p12|pfx|jks|safetensors|gguf|ckpt|pt|pth)$", None),
    ("a local-secrets or wallet folder", r"(^|/)(\.local|wallets|\.bittensor)/", None),
    ("a wallet key file", r"(?i)(^|/)(coldkey|hotkey)[^/]*$", None),
    ("an ssh private key", r"(^|/)id_(rsa|ed25519|ecdsa)$", None),
)
PATH_RULES = tuple((what, re.compile(bad), re.compile(fine) if fine else None) for what, bad, fine in PATH_RULES)

# Content rules, by the kind of secret they find.
SHAPES = {
    "AWS access key id": r"\b(AKIA|ASIA)[0-9A-Z]{16}\b",
    "GitHub token": r"\b(gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})\b",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}\b",
    "Stripe or webhook secret": r"\b(sk|rk)_live_[A-Za-z0-9]{16,}|\bwhsec_[A-Za-z0-9]{20,}",
    "Slack token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "sk- API key": r"\bsk-ant-[A-Za-z0-9_-]{20,}|\bsk-(proj-)?[A-Za-z0-9_-]{40,}",
    "Google API key": r"\bAIza[0-9A-Za-z_-]{35}\b",
    "private key block": r"-----BEGIN ((RSA|EC|DSA|OPENSSH|ENCRYPTED|PGP) )?PRIVATE KEY( BLOCK)?-----",
    "wallet mnemonic assignment":
        r"""(?i)\b(mnemonic|seed_phrase|secret_phrase)\b["']?\s*[:=]\s*["'](\w+\s+){11,}\w+["']""",
}
SHAPES = {kind: re.compile(pattern) for kind, pattern in SHAPES.items()}

# scheme://user:password@ with a password written out. Both groups have an upper length, which keeps the match
# linear on a hostile line such as `mysql://a:` repeated thousands of times.
CREDENTIAL_URL = re.compile(
    r"""(?i)\b(mysql|mariadb|postgres(?:ql)?|mongodb(?:\+srv)?|redis|amqp)s?://([^:/\s@'"`]{1,64}):([^@\s'"`]{1,128})@""")
URL_KIND = "database URL with a password"
# A password that is a variable, a placeholder or a word like "password" is not a leak; neither is one under 4 characters.
NOT_A_PASSWORD = re.compile(
    r"(?i)^(\$|\{|<|%|\*|x{3,}|\.{3}|…)|pass(word)?|secret|changeme|example|placeholder|your|redacted|dummy|fake|test"
    r"|user|token|key|\[|\(|\\|#")

# Fixtures that carry a fake database URL on purpose: path -> kinds to ignore there. Best left empty.
EXPECTED_FAKES: dict[str, list[str]] = {}

# A long line is read in slices of SLICE characters that start every SLICE - OVERLAP characters. OVERLAP has to exceed
# the longest text any rule can match, so that a match cut at one slice's end lies whole inside the next slice:
#   - the credential URL is at most 12 + 3 + 64 + 1 + 128 + 1 = 209 characters (`mongodb+srvs`, `://`, user, `:`,
#     password, `@`), so a longer password or user name is never reported; the bound is what keeps the scan linear;
#   - a mnemonic assignment has no fixed bound, but 24 words of at most 8 letters, their spaces and the longest key
#     name come to about 235;
#   - the token rules end in an open `{n,}`, so they match as soon as their minimum (61 at most) is in one slice.
SLICE, OVERLAP = 2000, 256
STRIDE = SLICE - OVERLAP


def kinds_in(line: str) -> list[str]:
    """The kinds of secret found on one line (empty when the line carries the marker)."""
    if MARKER in line:
        return []
    if len(line) > SLICE:
        found = set()
        for start in range(0, len(line), STRIDE):
            found.update(kinds_in(line[start:start + SLICE]))
        return sorted(found)
    kinds = [kind for kind, rule in SHAPES.items() if rule.search(line)]
    kinds.extend(URL_KIND for match in CREDENTIAL_URL.finditer(line) if _written_out(match.group(3)))
    return kinds


def _written_out(password: str) -> bool:
    return len(password) >= 4 and NOT_A_PASSWORD.search(password) is None


def problems_in(path, text=None):
    """Every Problem that the file name `path` and its `text` (None: the name only) give."""
    problems = []
    for what, bad, fine in PATH_RULES:
        if bad.search(path) and not (fine is not None and fine.search(path)):
            problems.append((path, 0, f"tracked {what}"))
    if text is not None:
        ignored = EXPECTED_FAKES.get(path, [])
        for number, line in enumerate(text.split("\n"), start=1):
            problems.extend((path, number, kind) for kind in kinds_in(line) if kind not in ignored)
    return problems


def versioned_files():
    listing = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO).decode()
    return list(filter(None, listing.split("\0")))


def text_of(path: Path) -> str | None:
    """The file as text, or None when it is too big, binary or missing from the checkout."""
    try:
        small = path.stat().st_size <= LARGEST_FILE
        raw = path.read_bytes() if small else b"\0"
    except OSError:
        raw = b"\0"
    return None if b"\0" in raw else raw.decode("utf-8", errors="replace")


# Each sample is glued together at run time, so the text of this file never matches its own rules.
CAUGHT = {
    "AWS access key id": "AKIA" + "ABCDEFGHIJKLMNOP",
    "GitHub token": "ghp_" + "a" * 36,
    "Hugging Face token": "hf_" + "b" * 34,
    "Stripe or webhook secret": "sk_live_" + "c" * 24,
    "Slack token": "xoxb-" + "1234567890-abcdef",
    "sk- API key": "sk-ant-" + "d" * 30,
    "Google API key": "AIza" + "e" * 35,
    "private key block": "-----BEGIN OPENSSH " + "PRIVATE KEY-----",
    URL_KIND: "mysql://app:" + "Hunter2Hunter2" + "@127.0.0.1/db",
}
HARMLESS = ("DATABASE_URL=mysql://invoera:${PASSWORD}@127.0.0.1/invoera", "mysql://user:password@localhost/db",
            'token = os.environ["HF_TOKEN"]')
GITHUB_SAMPLE = CAUGHT["GitHub token"]


@pytest.mark.parametrize("kind", list(CAUGHT))
def test_each_rule_finds_its_own_sample(kind: str) -> None:
    assert kind in kinds_in(f'x = "{CAUGHT[kind]}"')


@pytest.mark.parametrize("line", HARMLESS)
def test_variables_and_placeholders_are_not_reported(line: str) -> None:
    assert not kinds_in(line)


def test_a_huge_hostile_line_is_scanned_quickly_to_its_end() -> None:
    line = "mysql://a:" * 20_000 + f'x = "{GITHUB_SAMPLE}"'  # about 200 KB
    began = time.monotonic()
    found = kinds_in(line)
    took = time.monotonic() - began
    assert took < 1.0 and "GitHub token" in found


LONGEST = {
    # 24 eight-letter words: 233 characters in all.
    "wallet mnemonic assignment": "secret_phrase = \"" + " ".join(["elephant"] * 24) + "\"",
    # The longest URL the rule can match, 209 characters.
    URL_KIND: "mongodb+srvs://" + "u" * 64 + ":" + ("Zq7" * 43)[:128] + "@h",
}


@pytest.mark.parametrize("kind", list(LONGEST))
def test_the_longest_matches_survive_every_slice_boundary(kind: str) -> None:
    sample = LONGEST[kind]
    lost = []
    for shift in range(2 * STRIDE + 1):
        if kind not in kinds_in(" " * shift + sample + " " * SLICE):
            lost.append(shift)
    assert not lost


def test_the_marker_silences_a_line_and_path_rules_apply() -> None:
    assert kinds_in(f'x = "{GITHUB_SAMPLE}"  # {MARKER}') == []
    assert problems_in("a/.env", "A=1")
    assert problems_in("a/.env.example", "A=1") == []
    assert problems_in("keys/server.pem")


@pytest.mark.skipif(not IN_GIT, reason="no git metadata here (an image or an unpacked archive), so nothing to list")
def test_nothing_under_version_control_looks_like_a_secret() -> None:
    lock = re.compile(r"(^|/)[^/]*\.lock$")
    found = [problem for name in versioned_files()
             for problem in problems_in(name, None if lock.search(name) else text_of(REPO / name))]
    report = "\n".join(f"  {path}{f':{line}' if line else ''}  {kind}" for path, line, kind in found)
    assert not found, "these versioned files hold something shaped like a secret (values withheld):\n" + report
