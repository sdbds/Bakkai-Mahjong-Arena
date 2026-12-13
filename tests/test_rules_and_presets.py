"""Unit tests for built-in common Mahjong rule presets and custom rule overrides."""

from __future__ import annotations

import pytest

import bakkai_arena as ba


def test_all_presets_load_and_roundtrip_json() -> None:
    expected = {"tenhou", "mleague", "majsoul", "wrc", "ema", "sanma_tenhou", "sanma_majsoul"}
    assert expected.issubset(set(ba.PRESETS))
    for name in ba.PRESETS:
        r = ba.preset_rule(name)
        d = ba.rule_to_dict(r)
        r2 = ba.rule_from_dict(d)
        assert r == r2


@pytest.mark.parametrize("preset", ba.PRESETS)
def test_double_wind_override_roundtrips_without_mutating_preset(preset: str) -> None:
    original = ba.preset_rule(preset)
    before = original.to_json()
    changed = ba.custom_rule(preset, double_wind_4fu=not original.double_wind_4fu)
    assert changed.double_wind_4fu is not original.double_wind_4fu
    assert ba.custom_rule(original, double_wind_4fu=changed.double_wind_4fu) == changed
    assert original.to_json() == before
    assert ba.custom_rule(changed, double_wind_4fu=original.double_wind_4fu).to_json() == before
    assert ("double_wind_4fu" in ba.rule_to_dict(changed)) == (not changed.double_wind_4fu)


def test_custom_double_wind_pair_changes_the_scored_fu() -> None:
    # South pair on the South seat in the South round: 28 + 2 vs 28 + 4 before rounding.
    hand, _ = ba.parse_hand("13m444p234678s22z")
    cond = ba.Conditions(tsumo=True, player_wind=ba.SOUTH, round_wind=ba.SOUTH)
    for enabled, expected_fu in [(False, 30), (True, 40)]:
        rule = ba.custom_rule("tenhou", double_wind_4fu=enabled)
        win = ba.HandEvaluator(hand, [], rule=rule).calc(ba.parse_tile("2m"), conditions=cond)
        assert win.is_win and win.fu == expected_fu


def test_custom_rule_rejects_misspelled_field() -> None:
    with pytest.raises(ValueError, match="unknown GameRule fields.*double_wind_4uf"):
        ba.custom_rule("tenhou", double_wind_4uf=False)


def test_kiriage_mangan_tenhou_vs_mleague() -> None:
    # 4 han 30 fu non-dealer Ron: 7700 in Tenhou, 8000 in M-League / WRC!
    s_tenhou = ba.calculate_score(4, 30, False, False, 0, 4, kiriage_mangan=False)
    s_mleague = ba.calculate_score(4, 30, False, False, 0, 4, kiriage_mangan=True)
    assert s_tenhou.pay_ron == 7700
    assert s_mleague.pay_ron == 8000

    # Open 3m Pon + 5pr 6p 7p + 2s 3s 4s + 6s 7s + 4m 4m pair, Ron on 8s with indicator 3m (2x 4m dora):
    # Open Tanyao (1) + Aka 5p (1) + Dora x2 (2) = 4 han, 20 base + 2 open pon = 22 -> 30 fu!
    t = ba.parse_tile
    pon = ba.Meld(ba.MeldType.Pon, [8, 9, 10], True, 1, 8)
    tiles = [t("0p"), t("6p"), t("7p"), t("2s"), t("3s"), t("4s"), t("6s"), t("7s"), 12, 13]
    cond = ba.Conditions(tsumo=False, player_wind=ba.SOUTH, round_wind=ba.EAST)
    ev_tenhou = ba.HandEvaluator(tiles, [pon], rule=ba.preset_rule("tenhou"))
    ev_mleague = ba.HandEvaluator(tiles, [pon], rule=ba.preset_rule("mleague"))
    res_t = ev_tenhou.calc(t("8s"), dora_indicators=[11], conditions=cond)
    res_m = ev_mleague.calc(t("8s"), dora_indicators=[11], conditions=cond)
    assert res_t.is_win and res_t.han == 4 and res_t.fu == 30
    assert res_t.ron_agari == 7700
    assert res_m.ron_agari == 8000


def test_custom_aka_dora_and_kuitan_toggles() -> None:
    t = ba.parse_tile
    pon = ba.Meld(ba.MeldType.Pon, [8, 9, 10], True, 1, 8)
    # Pair of 5p using physical copies 0 (52 = red 5p) and 1 (53 = second 5p)
    tiles_pair5p = [52, 53, t("2p"), t("3p"), t("4p"), t("2s"), t("3s"), t("4s"), t("6s"), t("7s")]
    win_8s = t("8s")
    cond = ba.Conditions(tsumo=False, player_wind=ba.SOUTH, round_wind=ba.EAST)

    # 1. WRC has 0 red fives: Tanyao only = 1 han
    res_wrc = ba.HandEvaluator(tiles_pair5p, [pon], rule=ba.preset_rule("wrc")).calc(win_8s, conditions=cond)
    assert res_wrc.is_win and res_wrc.han == 1

    # 2. Tenhou has 1 red 5p (tid 52): Tanyao + 1 aka = 2 han
    res_tenhou = ba.HandEvaluator(tiles_pair5p, [pon], rule=ba.preset_rule("tenhou")).calc(win_8s, conditions=cond)
    assert res_tenhou.is_win and res_tenhou.han == 2

    # 3. Custom rule with 2 red 5p (tids 52 & 53): Tanyao + 2 aka = 3 han
    rule_2red5p = ba.custom_rule("tenhou", aka_pin=2)
    res_2red = ba.HandEvaluator(tiles_pair5p, [pon], rule=rule_2red5p).calc(win_8s, conditions=cond)
    assert res_2red.is_win and res_2red.han == 3

    # 4. Custom rule with kuitan_allowed=False: open tanyao-only hand has NO yaku!
    rule_no_kuitan = ba.custom_rule("tenhou", kuitan_allowed=False)
    res_nokuitan = ba.HandEvaluator(tiles_pair5p, [pon], rule=rule_no_kuitan).calc(win_8s, conditions=cond)
    assert not res_nokuitan.is_win


def test_kazoe_yakuman_vs_sanbaiman_cap() -> None:
    # Closed Chinitsu (6) + Ryanpeikou (3) + Tanyao (1) + Pinfu (1) + Riichi (1) + Tsumo (1) = 13 han!
    # 223344556677p + 8p, win on 8p? Wait: 223344667788p + 5p, tsumo 5p -> Chinitsu(6)+Ryanpeikou(3)+Tanyao(1)+Riichi(1)+Ippatsu(1)+Tsumo(1) = 13+ han!
    tiles, _ = ba.parse_hand("2233446677885p")
    win_5p = ba.parse_tile("5p")
    cond = ba.Conditions(tsumo=True, riichi=True, ippatsu=True, player_wind=ba.SOUTH, round_wind=ba.EAST)

    res_tenhou = ba.HandEvaluator(tiles, [], rule=ba.preset_rule("tenhou")).calc(win_5p, conditions=cond)
    res_mleague = ba.HandEvaluator(tiles, [], rule=ba.preset_rule("mleague")).calc(win_5p, conditions=cond)
    assert res_tenhou.han >= 13
    # Non-dealer tsumo yakuman = 16000 oya / 8000 ko; sanbaiman = 12000 oya / 6000 ko
    assert (res_tenhou.tsumo_agari_oya, res_tenhou.tsumo_agari_ko) == (16000, 8000)
    assert (res_mleague.tsumo_agari_oya, res_mleague.tsumo_agari_ko) == (12000, 6000)


def test_custom_starting_score_and_payoffs_in_riichi_env() -> None:
    rule = ba.custom_rule("mleague", starting_score=30_000, min_win_score=30_000, uma=[50_000, 10_000, -10_000, -30_000])
    env = ba.RiichiEnv("4p-red-half", seed=42, rule=rule)
    assert env.scores() == [30_000, 30_000, 30_000, 30_000]
    assert sum(env.payoffs()) == 20_000  # 50k + 10k - 10k - 30k = +20k? Wait: 50+10-10-30 = +20k? No: M-League uma is +50/+10/-10/-30 (+20k oka baked in when 25k->30k) — let's check zero-sum `[30k, 10k, -10k, -30k]`!
    rule_zs = ba.custom_rule("wrc", starting_score=30_000, min_win_score=30_000, uma=[30_000, 10_000, -10_000, -30_000])
    env_zs = ba.RiichiEnv("4p-red-half", seed=42, rule=rule_zs)
    assert sum(env_zs.payoffs()) == 0


def test_mleague_preset_settlement_matches_official_plus50_without_double_oka() -> None:
    ml = ba.preset_rule("mleague")
    assert ml.starting_score == 25_000
    assert ml.min_win_score == 30_000
    assert list(ml.uma) == [30_000, 10_000, -10_000, -30_000]

    # Official M-League rule: 1st with 61,000 => (61000 - 30000)/1000 + 50 = +81.0 pt (+81,000 raw pts)
    env = ba.RiichiEnv("4p-red-half", seed=42, rule="mleague")
    env.set_scores([61_000, 20_000, 15_000, 4_000])
    assert env.ranks() == [1, 2, 3, 4]
    assert env.payoffs() == [81_000, 0, -25_000, -56_000]
    assert sum(env.payoffs()) == 0

    # Official M-League tie-split: four-way 25,000 tie => ranks [1,1,1,1] and payoffs [0,0,0,0]!
    env_tie = ba.RiichiEnv("4p-red-half", seed=42, rule="mleague")
    assert env_tie.scores() == [25_000, 25_000, 25_000, 25_000]
    assert env_tie.ranks() == [1, 1, 1, 1]
    assert env_tie.payoffs() == [0, 0, 0, 0]

    # Tenhou still breaks ties by starting seat order
    env_tenhou = ba.RiichiEnv("4p-red-half", seed=42, rule="tenhou")
    assert env_tenhou.ranks() == [1, 2, 3, 4]
    assert env_tenhou.payoffs() == [35_000, 5_000, -15_000, -25_000]

    # Play an actual single-kyoku M-League ArenaGame to all-noten exhaustive draw (all 4 at 25,000)
    # using a fixed wall where nobody starts tenpai and everyone tsumogiri-discards via timeout.
    game = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="0000000000000042", rule="mleague")
    while not game.done():
        for s in list(game.active_seats):
            game.apply_timeout(s)
    res = game.snapshot()["matchResult"]
    scores = res["scores"]
    ranks = res["ranks"]
    payoffs = res["payoffsPt"]
    assert sum(payoffs) == 0
    bonuses = [50_000, 10_000, -10_000, -30_000]
    if len(set(scores)) == 1:
        assert ranks == [1, 1, 1, 1]
        assert payoffs == [0, 0, 0, 0]
    else:
        # Verify tie-group averaged bonuses match official M-League tie-splitting
        order = sorted(range(4), key=lambda s: (-scores[s], s))
        g = 0
        while g < 4:
            e = g + 1
            while e < 4 and scores[order[e]] == scores[order[g]]:
                e += 1
            pool = sum(bonuses[g:e])
            k = e - g
            for idx, seat in enumerate(order[g:e]):
                assert ranks[seat] == g + 1
                if pool % k == 0:
                    assert payoffs[seat] == (scores[seat] - 30_000) + pool // k
            g = e
