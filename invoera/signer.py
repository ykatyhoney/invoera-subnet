"""Keeping the validator's hotkey out of the process that reads miners' files.

A validator downloads and parses files strangers send it, and hands them to a large inference engine. A flaw
anywhere in that path would give an attacker what the process can reach; if that includes the hotkey, the
attacker can set the subnet's weights for as long as the key is valid, from anywhere. So the key can live in a
separate, small process, the signer, run as another user. The validator reaches it over a Unix socket and can
ask for six things only:

  {"op": "hotkey"}                                 the hotkey's ss58 address
  {"op": "can_set_weights"}                        whether the chain's rate limit allows weights now
  {"op": "set_weights", "weights": {uid: weight}}  non-negative finite weights, at most MAX_UIDS of them
  {"op": "status", "body": {...}}                  the signature of a status heartbeat of this hotkey: only a
                                                   body that invoera/status.py's signable() accepts (a version 2
                                                   one names the key that signs it and the chain's own subnet),
                                                   signed after its prefix
  {"op": "weights_gate", "uids": [uid, ...]}       the chain's values read before a settled week's row is sent,
                                                   with which of those uids hold no hotkey (invoera/chain.py Gate)
  {"op": "send_row", "row": {uid: value}}          a settled week's row: 1 to MAX_UIDS uids, each value a whole
                                                   number from 1 to 65535 and the largest exactly 65535. The signer
                                                   reads the chain itself and sends the row by the weight
                                                   delegate, with this release's VERSION_KEY (the request carries
                                                   no key), only when nothing it reads refuses it; it answers
                                                   what became of it

One JSON object per connection, one JSON reply: {"ok": true, "result": ...} or {"ok": false, "error": "..."}.
A compromised validator can still ask for wrong weights while it is compromised, but it cannot take the key with
it, or sign anything but a heartbeat.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import socket
import socketserver
from pathlib import Path

from . import status
from .chain import Gate, Sent

log = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 1 << 20
MAX_UIDS = 4096
TIMEOUT = 30          # seconds a client may take to send its request
REPLY_SECONDS = 600   # how long a client waits for a reply: setting weights waits for inclusion in a block
STATUS_SECONDS = 5    # but not for a heartbeat's signature: while weights are set, the next heartbeat tries again


class SignerError(RuntimeError):
    """The signer refused a request, or could not be reached."""


def checked_weights(weights) -> dict[int, float]:
    """uid -> weight from a request, or SignerError."""
    if not isinstance(weights, dict) or not 0 < len(weights) <= MAX_UIDS:
        raise SignerError(f"weights must map 1 to {MAX_UIDS} uids to weights")
    found = {}
    for uid, weight in weights.items():
        uid = int(uid) if isinstance(uid, str) and uid.isdigit() else uid
        if type(uid) is not int or not 0 <= uid < 65536:
            raise SignerError("a uid is not an integer from 0 to 65535")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
            raise SignerError("a weight is not a finite number of at least 0")
        found[uid] = float(weight)
    if sum(found.values()) <= 0:
        raise SignerError("the weights sum to 0")
    return found


def checked_uids(uids) -> tuple[int, ...]:
    """The uids of a weights_gate request ([] when none), or SignerError."""
    if uids is None:
        return ()
    if not isinstance(uids, list) or len(uids) > MAX_UIDS or not all(
            type(uid) is int and 0 <= uid < 65536 for uid in uids):
        raise SignerError(f"uids must be a list of at most {MAX_UIDS} integers from 0 to 65535")
    return tuple(sorted(set(uids)))


def checked_row(row) -> dict[int, int]:
    """uid -> value from a request, or SignerError."""
    if not isinstance(row, dict) or not 0 < len(row) <= MAX_UIDS:
        raise SignerError(f"a row must map 1 to {MAX_UIDS} uids to values")
    found = {}
    for uid, value in row.items():
        uid = int(uid) if isinstance(uid, str) and uid.isdigit() and len(uid) <= 5 and str(int(uid)) == uid else uid
        if type(uid) is not int or not 0 <= uid < 65536 or uid in found:
            raise SignerError("a uid is not an integer from 0 to 65535, or is given twice")
        if type(value) is not int or not 0 < value <= 65535:
            raise SignerError("a value is not a whole number from 1 to 65535")
        found[uid] = value
    if max(found.values()) != 65535:
        raise SignerError("a row's largest value must be exactly 65535")
    return dict(sorted(found.items()))


def handle(chain, request) -> dict:
    """The reply to one request, performed on `chain` (which holds the key)."""
    try:
        if not isinstance(request, dict):
            raise SignerError("a request is a JSON object")
        op = request.get("op")
        if op == "hotkey":
            return {"ok": True, "result": chain.hotkey}
        if op == "can_set_weights":
            return {"ok": True, "result": bool(chain.can_set_weights())}
        if op == "set_weights":
            weights = checked_weights(request.get("weights"))
            chain.set_weights(weights)
            log.info("weights set for %d uids", len(weights))
            return {"ok": True, "result": None}
        if op == "weights_gate":
            if set(request) - {"op", "uids"}:
                raise SignerError("a weights_gate request carries only its uids")
            return {"ok": True, "result": dataclasses.asdict(chain.weights_gate(checked_uids(request.get("uids"))))}
        if op == "send_row":
            if set(request) != {"op", "row"}:
                raise SignerError("a send_row request carries only the row: the signer reads the chain itself")
            row = checked_row(request.get("row"))
            sent = chain.send_row(row)
            log.info("a row of %d uids given: %s %s", len(row), sent.kind, sent.error or "")
            return {"ok": True, "result": dataclasses.asdict(sent)}
        if op == "status":  # every 30 seconds: not logged
            body = request.get("body")
            if not status.signable(body, chain.hotkey, getattr(chain, "status_signer", chain.hotkey),
                                   getattr(chain, "netuid", None), getattr(chain, "network_name", None)):
                raise SignerError("only a status heartbeat of this hotkey may be signed")
            return {"ok": True, "result": chain.sign_status(body)}
        raise SignerError(f"unknown request {str(op)[:40]!r}")
    except SignerError as exc:
        log.warning("refused a request: %s", exc)
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # the chain refused: tell the validator, which tries again later
        log.warning("a request failed: %s", str(exc)[:300])
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        self.connection.settimeout(TIMEOUT)
        try:
            line = self.rfile.readline(MAX_REQUEST_BYTES + 1)
            if len(line) > MAX_REQUEST_BYTES:
                reply = {"ok": False, "error": "request too long"}
            else:
                reply = handle(self.server.chain, json.loads(line))
        except (ValueError, OSError) as exc:
            reply = {"ok": False, "error": f"unreadable request: {str(exc)[:100]}"}
        try:
            self.wfile.write(json.dumps(reply).encode() + b"\n")
        except OSError:
            pass


class Server(socketserver.UnixStreamServer):
    """The signer: serves requests on a Unix socket, one at a time, so weights and commitments never interleave.
    The socket is made readable and writable by its owner and group only: put the validator's user in that group."""

    def __init__(self, path: Path, chain, mode: int = 0o660):
        path = Path(path)
        if path.exists() or path.is_symlink():
            path.unlink()
        self.chain = chain
        super().__init__(str(path), _Handler)
        os.chmod(path, mode)


class Client:
    """The validator's side: a connection per request."""

    def __init__(self, path: Path):
        self.path = str(path)

    def call(self, op: str, timeout: float = REPLY_SECONDS, **fields):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(timeout)
                connection.connect(self.path)
                connection.sendall(json.dumps({"op": op, **fields}).encode() + b"\n")
                data = b""
                while not data.endswith(b"\n") and len(data) <= MAX_REQUEST_BYTES:
                    chunk = connection.recv(65536)
                    if not chunk:
                        break
                    data += chunk
        except OSError as exc:
            raise SignerError(f"the signer at {self.path} cannot be reached: {exc}") from None
        try:
            reply = json.loads(data)
        except ValueError:
            raise SignerError("the signer's reply is unreadable") from None
        if not isinstance(reply, dict):
            raise SignerError("the signer's reply is not a JSON object")
        if not reply.get("ok"):
            raise SignerError(f"the signer refused: {reply.get('error')}")
        return reply.get("result")


class SignedChain:
    """A chain whose reads go to `chain` (which holds no key) and whose writes go to the signer."""

    def __init__(self, chain, client: Client):
        self.chain, self.client = chain, client
        self.hotkey = chain.hotkey

    def __getattr__(self, name):
        return getattr(self.chain, name)

    def can_set_weights(self) -> bool:
        return bool(self.client.call("can_set_weights"))

    def set_weights(self, weights: dict[int, float]) -> None:
        self.client.call("set_weights", weights={str(uid): w for uid, w in weights.items()})

    def weights_gate(self, uids: tuple = ()) -> Gate:
        found = self.client.call("weights_gate", uids=sorted(set(uids)))
        return Gate(**{**found, "unregistered": tuple(found["unregistered"])})

    def send_row(self, row: dict[int, int]) -> Sent:
        return Sent(**self.client.call("send_row", row={str(uid): v for uid, v in row.items()}))

    def sign_status(self, body: dict) -> str:
        return self.client.call("status", timeout=STATUS_SECONDS, body=body)
