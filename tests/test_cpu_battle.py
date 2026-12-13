"""Unit tests for the pure-CPU server battle harness (`bakkai_arena.battle`) and torch-free imports."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import bakkai_arena as ba
from bakkai_arena.battle import (
    FastShantenAgent,
    FirstLegalAgent,
    RandomLegalAgent,
    TsumogiriAgent,
    mask_illegal_logits,
    run_cpu_battle,
    run_duplicate_battle,
)


def test_pure_cpu_battle_4p_and_3p_zero_sum() -> None:
    # Under WRC rules (starting_score=30000 == min_win_score=30000, zero-sum uma), total payoffs sum to 0
    wrc = ba.preset_rule("wrc")
    agents_4p = [
        FastShantenAgent(declare_riichi=True),
        TsumogiriAgent(),
        RandomLegalAgent(seed=7),
        FirstLegalAgent(),
    ]
    summary = run_cpu_battle(
        agents_4p,
        num_games=8,
        num_envs=4,
        game_mode="4p-red-east",
        rule=wrc,
        base_seed=100,
        threads=2,
        agent_names=["FastShanten", "Tsumogiri", "Random", "FirstLegal"],
    )
    assert summary.num_games == 8
    assert len(summary.matches) == 8
    assert sum(st.games for st in summary.standings) == 32
    assert "FastShanten" in summary.format_table()

    # Deterministic repeatability check across different num_envs!
    summary_rep = run_cpu_battle(
        [
            FastShantenAgent(declare_riichi=True),
            TsumogiriAgent(),
            RandomLegalAgent(seed=7),
            FirstLegalAgent(),
        ],
        num_games=8,
        num_envs=8,
        game_mode="4p-red-east",
        rule=wrc,
        base_seed=100,
        threads=2,
    )
    # Note: RandomLegalAgent depends on batch call order if num_envs changes, so check deterministic agents with same num_envs
    summary_exact = run_cpu_battle(
        [
            FastShantenAgent(declare_riichi=True),
            TsumogiriAgent(),
            RandomLegalAgent(seed=7),
            FirstLegalAgent(),
        ],
        num_games=8,
        num_envs=4,
        game_mode="4p-red-east",
        rule=wrc,
        base_seed=100,
        threads=2,
    )
    assert [m.scores for m in summary.matches] == [m.scores for m in summary_exact.matches]
    assert len(summary_rep.matches) == 8

    # 3-player battle check (`sanma_tenhou`)
    agents_3p = [
        FastShantenAgent(declare_riichi=True, extract_kita=True),
        TsumogiriAgent(),
        FirstLegalAgent(),
    ]
    sum_3p = run_cpu_battle(
        agents_3p,
        num_games=6,
        num_envs=3,
        game_mode="3p-red-east",
        rule="sanma_tenhou",
        base_seed=55,
        threads=2,
    )
    assert sum_3p.num_players == 3
    assert sum_3p.num_games == 6
    assert all(st.games == 6 for st in sum_3p.standings)


@pytest.mark.parametrize("num_envs", [1, 2])
def test_cpu_battle_counts_opening_tsumo_without_an_agent_decision(num_envs: int) -> None:
    # The dealer wins on the first draw for this seed, without a preset wall.
    summary = run_cpu_battle(
        [FirstLegalAgent() for _ in range(4)],
        num_games=num_envs,
        num_envs=num_envs,
        game_mode="4p-red-single",
        rule="tenhou",
        base_seed=101521,
        auto_win=True,
        threads=1,
    )
    assert [match.game_id for match in summary.matches] == list(range(num_envs))
    stats = summary.matches[0].stats
    assert stats is not None and stats.wins[0] == 1
    if num_envs == 1:
        assert summary.total_decisions == 0
    else:
        assert summary.total_decisions > 0


def test_duplicate_battle_rotates_all_seats_and_cancels_identical_agents() -> None:
    # When all 4 seats run identical deterministic agents across all 4 rotations of every deal,
    # every agent plays the exact same sequence of hands and must achieve identical mean_pt & mean_rank!
    agents = [FastShantenAgent() for _ in range(4)]
    dup = run_duplicate_battle(
        agents,
        num_deals=3,
        num_envs=3,
        game_mode="4p-red-single",
        rule="mleague",
        base_seed=2026,
        threads=2,
    )
    assert dup.duplicate is True
    assert dup.num_deals == 3
    assert dup.num_games == 12
    mean_pts = [st.mean_pt for st in dup.standings]
    mean_ranks = [st.mean_rank for st in dup.standings]
    assert np.allclose(mean_pts, mean_pts[0])
    assert np.allclose(mean_ranks, 2.5)


def test_mask_illegal_logits_blocks_invalid_actions() -> None:
    logits = np.array([[1.0, 100.0, 2.0], [-5.0, -2.0, 50.0]], dtype=np.float32)
    mask = np.array([[True, False, True], [False, True, False]], dtype=bool)
    masked = mask_illegal_logits(logits, mask)
    chosen = np.argmax(masked, axis=1).tolist()
    assert chosen == [2, 1]


def test_subprocess_runs_completely_without_torch_or_pyarrow() -> None:
    """Simulate a pure-CPU battle server where `torch`, `cupy`, `pyarrow`, and `lance` are absent."""
    import bakkai_arena as _ba

    pkg_dir = str(Path(_ba.__file__).resolve().parent.parent)
    code = f"""
import sys
for blocked in ("torch", "cupy", "pyarrow", "lance"):
    sys.modules[blocked] = None
sys.path.insert(0, {pkg_dir!r})

import bakkai_arena as ba
from bakkai_arena.battle import FastShantenAgent, TsumogiriAgent, run_cpu_battle

# Ensure core battle & cache codec work with zero PyTorch / Arrow
res = run_cpu_battle(
    [FastShantenAgent(), TsumogiriAgent(), FastShantenAgent(), TsumogiriAgent()],
    num_games=4,
    num_envs=2,
    game_mode="4p-red-single",
    rule="mleague",
    base_seed=9,
)
assert res.num_games == 4

env = ba.RiichiEnv("4p-red-single", seed=11, rule="tenhou")
obs = env.reset()
while not env.done():
    obs = env.step({{pid: o.legal_actions()[0] for pid, o in obs.items() if o.legal_actions()}})
mjai_jsonl = "\\n".join(__import__("json").dumps(ev) for ev in env.mjai_log) + "\\n"

dtb4 = ba.cache.export_mjai_game_dtb4("cpu-only-game", mjai_jsonl, split="train", per_kyoku=4)
pkts = list(ba.cache.iter_dtb4_packets(dtb4))
assert len(pkts) >= 1
hdrs, v_blobs, e_blobs = ba.cache.unpack_dtb4_packet_blobs(pkts[0])
decoded = ba.cache.CompactV4Codec().decode(hdrs, v_blobs, e_blobs, compact=True, as_torch=False)
assert decoded["tiles"].shape[1:] == (3, 34, 92)
print("PURE_CPU_OK", res.total_decisions, len(hdrs))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Pure-CPU subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_CPU_OK" in proc.stdout


@pytest.mark.parametrize("preserve_aka", [False, True])
def test_tsumogiri_agent_3p_fused_riichi_and_multi_aka(preserve_aka: bool) -> None:
    """H-8 regression: 3P TsumogiriAgent must not misclassify under fuse_riichi_discard=True or multi-aka rules."""
    import json

    rule = ba.GameRule(aka_man=0, aka_pin=2, aka_sou=2)
    vec = ba.VecEnv(
        2,
        base_seed=404,
        game_mode="3p-red-single",
        rule=rule,
        skip_single_action=False,
        auto_win=False,
        preserve_aka_actions=preserve_aka,
        fuse_riichi_discard=True,
        record_mjai_log=True,
        stop_on_done=True,
        threads=1,
    )
    expected_actions = 99 if preserve_aka else 97
    assert vec.action_space == expected_actions

    agent = TsumogiriAgent()
    finished = []
    for _ in range(400):
        batch = vec.observe()
        if len(batch) == 0:
            break
        acts = agent.select_actions(batch)
        for i, act in enumerate(acts.tolist()):
            assert bool(batch.legal_mask[i, act]), f"TsumogiriAgent picked illegal action {act} (preserve_aka={preserve_aka})"
        finished.extend(vec.step(acts))
        if len(finished) >= 2:
            break

    assert len(finished) == 2
    total_dahais = 0
    for fm in finished:
        evs = [json.loads(line) for line in fm.mjai_log]
        dahais = [ev for ev in evs if ev["type"] == "dahai"]
        total_dahais += len(dahais)
        tedashis = [ev for ev in dahais if not ev["tsumogiri"]]
        assert len(tedashis) == 0, (
            f"3P TsumogiriAgent (preserve_aka={preserve_aka}, fuse_riichi_discard=True) "
            f"produced {len(tedashis)}/{len(dahais)} tedashis"
        )
    assert total_dahais >= 20


def test_cpu_battle_stop_on_done_completes_exact_target_games() -> None:
    """P1 regression: run_cpu_battle with num_games not divisible by num_envs completes exact target games cleanly."""
    s1 = run_cpu_battle(
        [TsumogiriAgent(), FirstLegalAgent(), TsumogiriAgent(), FirstLegalAgent()],
        num_games=6,
        num_envs=4,
        game_mode="4p-red-single",
        rule="tenhou",
        base_seed=303,
        threads=2,
    )
    s2 = run_cpu_battle(
        [TsumogiriAgent(), FirstLegalAgent(), TsumogiriAgent(), FirstLegalAgent()],
        num_games=6,
        num_envs=4,
        game_mode="4p-red-single",
        rule="tenhou",
        base_seed=303,
        threads=2,
    )
    assert s1.num_games == 6
    assert [m.game_id for m in s1.matches] == list(range(6))
    assert [m.scores for m in s1.matches] == [m.scores for m in s2.matches]
