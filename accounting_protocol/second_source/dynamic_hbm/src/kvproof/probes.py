"""Versioned readback keys for the serving experiment.

The manifest contains the commitment only. Private replay needs the opening.
Legacy transcripts have neither field and use the public selector key directly.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from blake3 import blake3

FORMAT = "readback-v2"


def commitment(blind):
    if type(blind) is not bytes or len(blind) != 32:
        raise ValueError("expected a 32-byte reply blind")
    return blake3(blind, derive_key_context="kvproof v2 reply blind").hexdigest()


def versioned(probe):
    if "protocol" not in probe and "reply_commitment" not in probe:
        return False
    tag = probe.get("reply_commitment")
    if (
        probe.get("protocol") != FORMAT
        or type(tag) is not str
        or len(tag) != 64
        or any(c not in "0123456789abcdef" for c in tag)
    ):
        raise ValueError("invalid readback profile or missing reply commitment")
    return True


def _directory():
    return Path(
        os.environ.get("KVPROOF_PRIVATE_DIR", Path(__file__).resolve().parents[2] / "private")
    )


def bind_replies(probe, *, retain=True):
    """Call before start(manifest). Never persist the blind in the public evidence."""
    if versioned(probe):
        raise ValueError("readback already bound")
    blind = secrets.token_bytes(32)
    tag = commitment(blind)
    if retain:
        directory = _directory()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(directory / tag, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(blind)
    probe.update(protocol=FORMAT, reply_commitment=tag)
    return blind


def check_blind(probe, blind):
    if not versioned(probe) or not secrets.compare_digest(
        commitment(blind), probe["reply_commitment"]
    ):
        raise ValueError("reply blind does not open the precommitted value")


def load_blind(probe):
    if not versioned(probe):
        return None
    try:
        with (_directory() / probe["reply_commitment"]).open("rb") as stream:
            blind = stream.read(33)
    except FileNotFoundError as e:
        raise ValueError("missing private reply blind for this recording") from e
    check_blind(probe, blind)
    return blind


def reply_key(public, blind):
    """The public input already separates sparse, block, sweep and bulk domains."""
    if type(public) is not bytes or len(public) != 32:
        raise ValueError("invalid response key material")
    if blind is None:
        return public
    return blake3(b"kvproof v2 readback key\0" + public, key=blind).digest()
