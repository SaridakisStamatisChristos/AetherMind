"""Versioned JSON integrity envelopes and atomic local publication.

SHA-256 detects corruption against the stored digest, not a malicious author
who can replace both digest and contents. Never treat it as a signature.
"""
from hashlib import sha256
from hmac import compare_digest
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

KINDS = ("checkpoint", "discovery", "benchmark")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def clone_json(value):
    return json.loads(canonical(value))


def runtime_identity():
    root = Path(__file__).parent
    return {"python": sys.version, "implementation": sys.implementation.name,
            "platform": platform.system(), "machine": platform.machine(),
            "libc": list(platform.libc_ver()),
            "sources": {name: sha256((root / name).read_bytes()).hexdigest()
                        for name in ("genome.py", "tasks.py", "evolution.py", "persistence.py", "advanced.py", "benchmark.py")}}


def seal(kind, payload):
    if kind not in KINDS:
        raise ValueError("unknown bundle kind")
    body = {"version": 1, "kind": kind, "payload": payload}
    return {**body, "sha256": sha256(canonical(body)).hexdigest()}


def unseal(envelope, expected_kind=None):
    if not isinstance(envelope, dict) or set(envelope) != {"version", "kind", "payload", "sha256"}:
        raise ValueError("invalid bundle shape")
    body = {k: envelope[k] for k in ("version", "kind", "payload")}
    if type(body["version"]) is not int or body["version"] != 1 or body["kind"] not in KINDS:
        raise ValueError("unsupported bundle format")
    if expected_kind is not None and body["kind"] != expected_kind:
        raise ValueError("unexpected bundle kind")
    digest = envelope["sha256"]
    if not isinstance(digest, str) or not digest.isascii() or not compare_digest(
            digest, sha256(canonical(body)).hexdigest()):
        raise ValueError("bundle checksum mismatch")
    return body["payload"]


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read_bundle(path, expected_kind=None):
    with Path(path).open(encoding="utf-8") as handle:
        envelope = json.load(handle, object_pairs_hook=_unique_pairs)
    payload = unseal(envelope, expected_kind)
    return envelope["kind"], payload


def publish(path, kind, payload):
    """Atomic replacement on the same filesystem; no full power-loss guarantee."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as handle:
            name = handle.name
            handle.write(canonical(seal(kind, payload)) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if name is not None and os.path.exists(name):
            os.unlink(name)
