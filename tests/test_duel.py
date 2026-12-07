"""Tests for local two-player duel Python API and strict legacy protocol rejection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import bakkai_arena as ba


def _first_legal_bot(view: dict[str, Any], req: dict[str, Any]) -> dict[str, Any]:
    prompt = req["prompt"]
    assert "Discrete" in prompt
    actions = prompt["Discrete"]["actions"]
    for pref in ("Tsumo", "Ron", "Pass"):
        if pref in actions:
            return pref  # type: ignore[return-value]
    return actions[0]


class _TsumogiriBot:
    def select_action(self, view: dict[str, Any], req: dict[str, Any]) -> Any:
        prompt = req["prompt"]
        actions = prompt["Discrete"]["actions"]
        for pref in ("Tsumo", "Ron", "Pass"):
            if pref in actions:
                return pref
        priv = view["private"].get("Riichi", {})
        jd = priv.get("just_drawn")
        if jd is not None:
            cand = {"Discard": {"tile": jd, "riichi": False}}
            if cand in actions:
                return cand
        return actions[-1]


def test_frozen_riichi_duel_local_bots_seat_swap_masking_and_replay() -> None:
    from bakkai_arena import duel

    assert "bakkai.riichi-duel.r1" in duel.FROZEN_PRESETS
    assert "bakkai.minefield.casual-duo.v1" in duel.ALL_PRESETS
    assert "bakkai.ten.east-west-2025-03.v1" in duel.ALL_PRESETS
    assert "bakkai.minefield.casual-duo.v1" not in duel.FROZEN_PRESETS
    assert "bakkai.ten.east-west-2025-03.v1" not in duel.FROZEN_PRESETS

    res1 = duel.play_local("bakkai.riichi-duel.r1", [_first_legal_bot, _TsumogiriBot()], seed=20261203)
    res2 = duel.play_local("bakkai.riichi-duel.r1", [_first_legal_bot, _TsumogiriBot()], seed=20261203)
    assert res1.preset_id == "bakkai.riichi-duel.r1"
    assert sum(res1.final_scores) == 50_000
    assert res1.final_scores == res2.final_scores
    assert res1.end_reason == res2.end_reason
    assert res1.public_replay == res2.public_replay
    assert res1.public_replay["header"]["format"] == "bakkai.duel.public.v1"
    pub_json = json.dumps(res1.public_replay)
    assert '"walls"' not in pub_json
    assert '"request_id"' not in pub_json

    # Seat swap terminates cleanly and preserves score conservation.
    swapped = duel.play_local("bakkai.riichi-duel.r1", [_TsumogiriBot(), _first_legal_bot], seed=20261203)
    assert sum(swapped.final_scores) == 50_000

    # Python-boundary hidden-tile masking check on fixed walls:
    # Swap Seat1's concealed hand tile (idx 13) with sealed wall tile (idx 90).
    base_wall = list(range(136))
    wall_a = list(base_wall)
    wall_b = list(base_wall)
    wall_b[13], wall_b[90] = wall_b[90], wall_b[13]
    walls_a = [wall_a] + [list(base_wall) for _ in range(5)]
    walls_b = [wall_b] + [list(base_wall) for _ in range(5)]

    seen_a: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_b: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def recorder_bot(bucket: list[tuple[dict[str, Any], dict[str, Any]]]):
        def _fn(view: dict[str, Any], req: dict[str, Any]) -> Any:
            if not bucket:
                bucket.append((view, req))
            return _first_legal_bot(view, req)
        return _fn

    ra = duel._play_local_with_walls("bakkai.riichi-duel.r1", [recorder_bot(seen_a), _TsumogiriBot()], walls_a)
    rb = duel._play_local_with_walls("bakkai.riichi-duel.r1", [recorder_bot(seen_b), _TsumogiriBot()], walls_b)
    assert seen_a[0] == seen_b[0], "Seat0 initial view & request leaked hidden tiles"
    assert duel.public_prefix_canonical_bytes(ra.public_replay, 2) == duel.public_prefix_canonical_bytes(
        rb.public_replay, 2
    ), "Public replay prefix differed before any new public fact"


@pytest.mark.parametrize(
    "preset,bots",
    [
        ("bakkai.riichi-duel.r1", [_first_legal_bot]),
        ("bakkai.riichi-duel.r1", [_first_legal_bot, _TsumogiriBot(), _first_legal_bot]),
        ("unknown.duel.v1", [_first_legal_bot, _TsumogiriBot()]),
        ("bakkai.minefield.casual-duo.v1", [_first_legal_bot, _TsumogiriBot()]),
        ("bakkai.ten.east-west-2025-03.v1", [_first_legal_bot, _TsumogiriBot()]),
    ],
)
def test_play_local_rejects_bad_bot_counts_unknown_and_unfrozen_presets(
    preset: str, bots: list[Any]
) -> None:
    from bakkai_arena import duel

    with pytest.raises(ValueError):
        duel.play_local(preset, bots, seed=1)


@pytest.mark.parametrize(
    "bad_mode,exc_type",
    [
        ("bakkai.riichi-duel.r1", ValueError),
        ("bakkai.minefield.casual-duo.v1", ValueError),
        ("bakkai.ten.east-west-2025-03.v1", ValueError),
        ("2p-east", ValueError),
        ("unknown-mode", ValueError),
        (6, ValueError),
        (255, ValueError),
        (-1, ValueError),
        (True, TypeError),
        (False, TypeError),
        (1.5, TypeError),
        ({"mode": 0}, TypeError),
    ],
)
def test_riichi_env_rejects_duel_ids_out_of_range_and_invalid_types(
    bad_mode: Any, exc_type: type[Exception]
) -> None:
    with pytest.raises(exc_type):
        ba.RiichiEnv(bad_mode)


def test_riichi_env_preserves_legacy_0_to_5_aliases_and_gametype() -> None:
    assert len(ba.RiichiEnv(None).scores()) == 4
    for mode in (0, 1, 2, ba.GameType.YON_IKKYOKU, ba.GameType.YON_HANCHAN, "4p-red-single", "4p-hanchan"):
        assert len(ba.RiichiEnv(mode).scores()) == 4
    for mode in (3, 4, 5, ba.GameType.SAN_IKKYOKU, ba.GameType.SAN_HANCHAN, "3p-red-single", "3p-hanchan"):
        assert len(ba.RiichiEnv(mode).scores()) == 3


def test_legacy_protocols_replays_and_scoring_reject_two_player_inputs(tmp_path: Path) -> None:
    # 1. ArenaGame (BAP1 / protocol entry) rejects duel preset IDs
    with pytest.raises(ValueError):
        ba.ArenaGame(mode="bakkai.riichi-duel.r1")

    # 2. VecEnv rejects duel preset IDs and numeric 6/255
    with pytest.raises(ValueError):
        ba.VecEnv(1, game_mode="bakkai.riichi-duel.r1")
    with pytest.raises((ValueError, TypeError)):
        ba.VecEnv(1, game_mode=6)  # type: ignore[arg-type]

    # 3. Legacy scoring helpers reject num_players == 2
    with pytest.raises(ValueError):
        ba.calculate_score(4, 30, False, False, 0, num_players=2)
    rule = ba.preset_rule("tenhou")
    with pytest.raises(ValueError):
        rule.effective_starting_score(2)
    with pytest.raises(ValueError):
        rule.effective_min_win_score(2)
    with pytest.raises(ValueError):
        rule.effective_tenpai_pool(2)

    # 4. Legacy MJAI / BKR1 / Tenhou / MjSoul reject 2-player streams
    mjai_2p = "\n".join(
        [
            json.dumps({"type": "start_game"}),
            json.dumps(
                {
                    "type": "start_kyoku",
                    "bakaze": "E",
                    "kyoku": 1,
                    "honba": 0,
                    "kyotaku": 0,
                    "oya": 0,
                    "dora_marker": "1m",
                    "scores": [25000, 25000],
                    "tehais": [["1m"] * 13, ["2m"] * 13],
                }
            ),
            json.dumps({"type": "end_game"}),
        ]
    )
    mjai_file = tmp_path / "two_player.mjai.jsonl"
    mjai_file.write_text(mjai_2p, encoding="utf-8")
    with pytest.raises(ValueError):
        ba.MjaiReplay.from_jsonl(str(mjai_file))
    with pytest.raises(ValueError):
        ba.BkrReplay.from_mjai(mjai_2p)

    # MJAI missing tehais must not default to 4P in BkrReplay.from_mjai
    mjai_missing_tehais = json.dumps(
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "dora_marker": "1m",
            "scores": [25000, 25000],
        }
    )
    with pytest.raises(ValueError):
        ba.BkrReplay.from_mjai(mjai_missing_tehais)

    # Tenhou 3-player XML with trailing 0 placeholder in `ten` ("350,350,350,0") converts cleanly!
    tenhou_3p_xml = (
        '<mjloggm ver="2.3">'
        '<GO type="184" lobby="0"/>'
        '<INIT seed="0,0,0,1,2,2" ten="350,350,350,0" oya="0" '
        'hai0="0,1,32,33,36,37,40,44,52,56,60,72,120" '
        'hai1="41,45,48,53,57,61,76,80,84,88,92,96,108" '
        'hai2="38,39,68,69,73,74,104,105,112,113,116,117,124"/>'
        "<T109/><D109/>"
        '<U110/><REACH who="1" step="1"/><E110/><REACH who="1" step="2"/>'
        '<V121/><N who="2" m="31008"/><V125/><F125/>'
        "<T3/><D0/>"
        "<U111/>"
        '<AGARI ba="0,1" hai="41,45,48,53,57,61,76,80,84,88,92,96,108,111" machi="111" '
        'ten="30,8000,1" yaku="1,1,0,1,52,1,54,1" doraHai="2" doraHaiUra="118" '
        'who="1" fromWho="1" sc="350,-40,340,70,350,-20,0,0" '
        'owari="310,-19.0,410,31.0,330,-12.0"/>'
        "</mjloggm>"
    )
    sanma_events = ba.replay.convert_tenhou_xml(tenhou_3p_xml)
    assert len(sanma_events) == 18
    assert sanma_events[1]["type"] == "start_kyoku"
    assert sanma_events[1]["scores"] == [35000, 35000, 35000]
    # Corrupt non-zero 4th score with 3 hands must still be rejected
    with pytest.raises(ValueError):
        ba.replay.convert_tenhou_xml(tenhou_3p_xml.replace('ten="350,350,350,0"', 'ten="350,350,350,100"'))

    # Tenhou 2-player XML rejected in tenhou_xml_to_mjai, BKR1, DTB4, and DTB5 exports
    tenhou_2p_xml = (
        '<mjloggm ver="2.3">'
        '<INIT seed="0,0,0,1,1,0" ten="250,250" oya="0" '
        'hai0="0,4,8,12,16,20,24,28,32,36,40,44,48" '
        'hai1="1,5,9,13,17,21,25,29,33,37,41,45,49"/>'
        "</mjloggm>"
    )
    with pytest.raises(ValueError):
        ba.replay.convert_tenhou_xml(tenhou_2p_xml)
    with pytest.raises(ValueError):
        ba.BkrReplay.from_tenhou_xml(tenhou_2p_xml)
    with pytest.raises(ValueError):
        ba._native.export_mjai_game_dtb4("g2p", mjai_2p)
    with pytest.raises(ValueError):
        ba._native.export_xml_sanma_dtb5("g2p", tenhou_2p_xml)

    # BKR1 & BAP1 binary decoders reject duel audit/public JSON bytes cleanly
    duel_public_bytes = b'{"format":"bakkai.duel.public.v1"}'
    with pytest.raises(ValueError):
        ba.BkrReplay(duel_public_bytes)
    with pytest.raises(ValueError):
        ba._native.bkr_decode_json(duel_public_bytes)
    with pytest.raises(ValueError):
        ba.decode_binary_receipt(duel_public_bytes)

    # MjSoul 2-player JSON rejected
    mjsoul_2p = json.dumps(
        {
            "data": [
                [
                    {
                        "name": ".lq.RecordNewRound",
                        "data": {
                            "chang": 0,
                            "ju": 0,
                            "ben": 0,
                            "liqibang": 0,
                            "scores": [25000, 25000],
                            "doras": ["1m"],
                            "tiles0": ["1m"] * 13,
                            "tiles1": ["2m"] * 13,
                        },
                    }
                ]
            ]
        }
    )
    with pytest.raises(ValueError):
        ba.MjSoulReplay.from_json(mjsoul_2p)


def test_python_runner_handles_inter_hand_settlement_pause_without_stalling():
    """Verify `_run_native_match` advances inter-hand settlement pauses (Mode T) instead of stalling."""
    # Confirm native frozen R1 exposes is_in_settlement() == False and rejects premature advance_settlement().
    native_r1 = ba._native.NativeDuelMatch("bakkai.riichi-duel.r1", seed=1)
    assert native_r1.is_in_settlement() is False
    with pytest.raises(ValueError):
        native_r1.advance_settlement()

    class _FakeTenSettlementMatch:
        def __init__(self) -> None:
            self.step = 0
            self.in_settlement = False
            self.finished = False
            self.active_ms = 0
            self.settlement_calls = 0

        def is_finished(self) -> bool:
            return self.finished

        def is_in_settlement(self) -> bool:
            return self.in_settlement and not self.finished

        def request_json(self, seat: int) -> str | None:
            if self.finished or self.in_settlement:
                return None
            if seat == 0:
                return json.dumps(
                    {
                        "id": {"seat": "Seat0", "seq": self.step + 1},
                        "prompt": {"Discrete": {"actions": ["Pass"]}},
                    }
                )
            return None

        def seat_view_json(self, seat: int) -> str:
            return json.dumps({"seat": seat, "public": {"hand_index": self.step}})

        def advance_active_ms(self, delta_ms: int) -> None:
            if not self.in_settlement and not self.finished:
                self.active_ms += delta_ms

        def submit_json(self, seat: int, req_id_json: str, action_json: str) -> None:
            assert seat == 0 and json.loads(action_json) == "Pass"
            if self.step == 0:
                self.in_settlement = True
            else:
                self.finished = True

        def advance_settlement(self) -> None:
            assert self.in_settlement
            self.in_settlement = False
            self.settlement_calls += 1
            self.step += 1

        def finish_public_replay_json(self) -> tuple[str, str]:
            settlement = {
                "preset_id": "bakkai.ten.east-west-2025-03.v1",
                "end_reason": "TimeLimitReached",
                "final_scores": [11000, 10000],
                "winner": "Seat0",
                "hands_played": 2,
            }
            pub = {"header": {"format": "bakkai.duel.public.v1"}, "events": [], "settlement": settlement}
            return json.dumps(settlement), json.dumps(pub)

    class _ScriptedClock:
        def __init__(self) -> None:
            self.settlement_ticks = 0

        def __call__(self, seat: int, req: dict) -> int:
            return 500

        def on_settlement(self) -> int:
            self.settlement_ticks += 1
            return 10_000  # must be ignored by referee while in settlement!

    fake = _FakeTenSettlementMatch()
    clk = _ScriptedClock()
    res = ba.duel._run_native_match(fake, [ba.duel.FirstLegalDuelBot(), ba.duel.FirstLegalDuelBot()], clock=clk)
    assert res.hands_played == 2
    assert res.winner == 0
    assert fake.settlement_calls == 1
    assert clk.settlement_ticks == 1
    assert fake.active_ms == 1_000  # only the two 500ms active moves counted; 10s settlement ignored!
