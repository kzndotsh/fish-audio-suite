"""The wire contract: the protocol version, the limits and the closed sets the API names.

Every other module imports from here, and nothing here imports another module of the package.
"""

from __future__ import annotations

from typing import Final, Literal

__all__ = [
    "KEEPALIVE_S",
    "LISTEN_MODES",
    "MAX_BODY_BYTES",
    "PROTOCOL",
    "DaemonState",
    "ListenMode",
]

PROTOCOL: Final = 1
"""The protocol version. It changes when a route or a field changes in a way a client can see."""

MAX_BODY_BYTES: Final = 1_048_576
"""The largest request body the daemon reads, in bytes. A bigger one gets a 413."""

KEEPALIVE_S: Final = 15.0
"""How often ``/v1/events`` sends a comment line when nothing happened, in seconds."""

type DaemonState = Literal["idle", "listening", "speaking", "muted"]
"""What the daemon is doing. ``muted`` shows only while the engine is idle."""

type ListenMode = Literal["toggle", "always-on"]
"""How ``arm`` listens: once per call (``toggle``) or continuously until ``disarm`` (``always-on``)."""

LISTEN_MODES: Final[tuple[ListenMode, ...]] = ("toggle", "always-on")
