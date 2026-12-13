"""Server-less Steam P2P Anti-Cheat & Host-Disconnect Failover SDK (`bakkai_arena.p2p`).

.. note::
   **Experimental / Post-Kyoku Audited Protocol**: Stage B per-slot re-encryption is verified
   via non-interactive Chaum-Pedersen DLEQ proofs (`StageBDleqProof`), and full-deck integrity
   is verified at round end by reconstructing all 136/108 slots and checking an exact tile
   bijection (`Post-Kyoku Audit`). Stage A permutation proofs are not yet implemented; do not
   treat the live shuffle as a full Bayer-Groth zero-knowledge shuffle proof.

Implements **Option 1 (Pure Zero-Server Architecture)**:
- **>= 2 Online Humans (`4 -> 3 -> 2`, including Host crash)**:
  FIPS 204 ``ML-DSA-87`` post-quantum signatures over canonical domain-separated action/epoch/slash
  payloads and quorum votes binding ``SHA-384`` public board state digests +
  FIPS 203 ``ML-KEM-1024 + AES-256-GCM`` post-quantum sealed envelopes for private escrow shares
  and proactive reshare bundles + interim ``NIST P-384`` (cofactor ``h = 1``) commutative
  Mental-Mahjong shuffle, Stage B Chaum-Pedersen DLEQ, per-slot ``(t, K)`` Shamir + Feldman VSS,
  Desmedt-Jajodia ``(3, 4) -> (2, 3)`` zero-decryption proactive resharing, and Post-Kyoku
  full-deck bijection audit. Zero peer RAM holds plaintext wall tiles; exported ``.bkr`` carries
  ``p2pIntegrity = "cryptographic_quorum_verified"``.
- **`2 -> 1` Single-Survivor Island Fallback**:
  When only 1 human remains online after disconnect grace timeout, preserves all public board state
  and the survivor's exact concealed hand while reshuffling only unrevealed tiles locally for 3 AI
  bots, stamping `.bkr` with ``p2pIntegrity = "single_survivor_unrated"``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import json
from typing import Any

from . import _native
from .bkr import BkrReplay
from .rules import GameRule, preset_rule


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    return value


def _require_u8(value: Any, name: str) -> int:
    v = _require_int(value, name)
    if v < 0 or v > 255:
        raise ValueError(f"{name} must be in range 0..=255, got {v}")
    return v


def _require_u64(value: Any, name: str) -> int:
    v = _require_int(value, name)
    if v < 0 or v > (1 << 64) - 1:
        raise ValueError(f"{name} must be in range 0..=18446744073709551615, got {v}")
    return v


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be bool, got {type(value).__name__}")
    return value


def _require_u8_list(values: Any, name: str) -> list[int]:
    if isinstance(values, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(
        values, Iterable
    ):
        raise TypeError(f"{name} must be a sequence of ints, got {type(values).__name__}")
    return [_require_u8(v, f"{name} element") for v in values]


class P2pSession:
    """Transport-agnostic local multi-node cryptographic P2P match harness.

    Each online human seat runs inside an isolated native ``P2pPeerNode`` endpoint with
    strictly segregated private keys and hand slots, communicating via authenticated
    wire messages. Production multi-host deployments should instantiate one Rust
    ``P2pPeerNode`` per host process.
    """

    def __init__(
        self,
        match_id: str = "steam-p2p-room",
        *,
        num_players: int = 4,
        round_mode: str = "single",
        rule: GameRule | str | None = None,
        human_seats: list[int] | None = None,
        seed: int | None = None,
    ) -> None:
        """Create a new local P2P match harness.

        Args:
            match_id: Non-coerced string room identifier bound into cryptographic transcripts.
            num_players: Table size (``3`` or ``4``).
            round_mode: ``"single"``, ``"east"``, or ``"south"``.
            rule: Optional :class:`GameRule` instance or preset name.
            human_seats: Distinct seat indices controlled by online humans.
            seed: **Deterministic test-only** 64-bit RNG seed (insufficient entropy for
                production secrecy). Leave ``None`` to seed from the OS CSPRNG.
        """
        if not isinstance(match_id, str):
            raise TypeError(f"match_id must be str, got {type(match_id).__name__}")
        if not isinstance(round_mode, str):
            raise TypeError(f"round_mode must be str, got {type(round_mode).__name__}")
        num_players = _require_u8(num_players, "num_players")
        if seed is not None:
            seed = _require_u64(seed, "seed")
        validated_humans = (
            None if human_seats is None else _require_u8_list(human_seats, "human_seats")
        )
        resolved = preset_rule(rule) if isinstance(rule, str) else rule
        self._native = _native.NativeP2pSession(
            match_id=match_id,
            num_players=num_players,
            round_mode=round_mode,
            rule=resolved,
            human_seats=validated_humans,
            seed=seed,
        )

    @property
    def match_id(self) -> str:
        return str(self._native.match_id())

    @property
    def epoch(self) -> int:
        return int(self._native.epoch())

    @property
    def revision(self) -> int:
        return int(self._native.revision())

    @property
    def quorum_threshold(self) -> int:
        return int(self._native.quorum_threshold())

    @property
    def online_human_seats(self) -> list[int]:
        return [int(s) for s in self._native.online_human_seats()]

    @property
    def integrity_mode(self) -> str:
        return str(self._native.integrity_mode())

    @property
    def crypto_suite(self) -> str:
        return str(self._native.crypto_suite())

    @property
    def has_zero_plaintext_wall(self) -> bool:
        return bool(self._native.has_zero_plaintext_wall())

    @property
    def current_seat(self) -> int:
        return int(self._native.current_seat())

    @property
    def scores(self) -> list[int]:
        return [int(x) for x in self._native.scores()]

    def done(self) -> bool:
        return bool(self._native.is_done())

    def peer_private_slot_count(self, seat: int) -> int | None:
        return self._native.peer_private_slot_count(_require_u8(seat, "seat"))

    def slash_log(self) -> list[dict[str, Any]]:
        return json.loads(self._native.slash_log_json())

    def current_hand_slots(self, seat: int) -> list[dict[str, Any]]:
        return json.loads(self._native.current_hand_slots_json(_require_u8(seat, "seat")))

    def step_default(self) -> dict[str, Any]:
        return json.loads(self._native.step_default_json())

    def submit_discard(
        self,
        seat: int,
        slot: int,
        claimed_tid: int,
        unlock_scalar: bytes | bytearray | memoryview | Sequence[int],
        *,
        tsumogiri: bool = True,
        declare_riichi: bool = False,
    ) -> dict[str, Any]:
        seat = _require_u8(seat, "seat")
        slot = _require_u8(slot, "slot")
        claimed_tid = _require_u8(claimed_tid, "claimed_tid")
        tsumogiri = _require_bool(tsumogiri, "tsumogiri")
        declare_riichi = _require_bool(declare_riichi, "declare_riichi")
        if isinstance(unlock_scalar, (bool, int, str)):
            raise TypeError(
                "unlock_scalar must be bytes, bytearray, memoryview, or a sequence of ints, "
                f"got {type(unlock_scalar).__name__}"
            )
        if isinstance(unlock_scalar, (bytes, bytearray)):
            if len(unlock_scalar) != 48:
                raise ValueError(f"unlock_scalar must be 48 bytes, got {len(unlock_scalar)}")
            sb = bytes(unlock_scalar)
        elif isinstance(unlock_scalar, memoryview):
            if unlock_scalar.format != "B" or unlock_scalar.ndim != 1:
                raise TypeError(
                    "unlock_scalar memoryview must be 1-D unsigned bytes (format 'B')"
                )
            if len(unlock_scalar) != 48:
                raise ValueError(f"unlock_scalar must be 48 bytes, got {len(unlock_scalar)}")
            sb = unlock_scalar.tobytes()
        elif isinstance(unlock_scalar, Sequence):
            if len(unlock_scalar) > 48:
                raise ValueError(f"unlock_scalar must be 48 bytes, got {len(unlock_scalar)}")
            validated_scalar = [_require_u8(x, "unlock_scalar element") for x in unlock_scalar]
            if len(validated_scalar) != 48:
                raise ValueError(f"unlock_scalar must be 48 bytes, got {len(validated_scalar)}")
            sb = bytes(validated_scalar)
        else:
            raise TypeError(
                "unlock_scalar must be bytes, bytearray, memoryview, or a sequence of ints, "
                f"got {type(unlock_scalar).__name__}"
            )
        return json.loads(
            self._native.submit_discard_json(
                seat,
                slot,
                claimed_tid,
                sb,
                tsumogiri=tsumogiri,
                declare_riichi=declare_riichi,
            )
        )

    def disconnect_peer(self, crashed_seat: int, voter_seats: list[int]) -> dict[str, Any]:
        return json.loads(
            self._native.disconnect_peer_json(
                _require_u8(crashed_seat, "crashed_seat"),
                _require_u8_list(voter_seats, "voter_seats"),
            )
        )

    def export_bkr(self) -> BkrReplay:
        return BkrReplay(self._native.export_bkr_bytes())


__all__ = ["P2pSession"]
