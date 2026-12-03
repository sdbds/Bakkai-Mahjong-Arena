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

import json
from typing import Any

from . import _native
from .bkr import BkrReplay
from .rules import GameRule, preset_rule


class P2pSession:
    """Transport-agnostic cryptographic P2P match cluster engine."""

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
        resolved = preset_rule(rule) if isinstance(rule, str) else rule
        self._native = _native.NativeP2pSession(
            match_id=str(match_id),
            num_players=int(num_players),
            round_mode=str(round_mode),
            rule=resolved,
            human_seats=None if human_seats is None else [int(s) for s in human_seats],
            seed=None if seed is None else int(seed),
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
        return self._native.peer_private_slot_count(int(seat))

    def slash_log(self) -> list[dict[str, Any]]:
        return json.loads(self._native.slash_log_json())

    def current_hand_slots(self, seat: int) -> list[dict[str, Any]]:
        return json.loads(self._native.current_hand_slots_json(int(seat)))

    def step_default(self) -> dict[str, Any]:
        return json.loads(self._native.step_default_json())

    def submit_discard(
        self,
        seat: int,
        slot: int,
        claimed_tid: int,
        unlock_scalar: bytes | list[int],
        *,
        tsumogiri: bool = True,
        declare_riichi: bool = False,
    ) -> dict[str, Any]:
        sb = bytes(unlock_scalar)
        return json.loads(
            self._native.submit_discard_json(
                int(seat),
                int(slot),
                int(claimed_tid),
                sb,
                tsumogiri=bool(tsumogiri),
                declare_riichi=bool(declare_riichi),
            )
        )

    def disconnect_peer(self, crashed_seat: int, voter_seats: list[int]) -> dict[str, Any]:
        return json.loads(
            self._native.disconnect_peer_json(
                int(crashed_seat),
                [int(s) for s in voter_seats],
            )
        )

    def export_bkr(self) -> BkrReplay:
        return BkrReplay(self._native.export_bkr_bytes())


__all__ = ["P2pSession"]
