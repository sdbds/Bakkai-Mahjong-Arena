<a id="top"></a>

<div align="center">

# 🀄 Bakkai-Mahjong-Arena

🌐 **English** · [简体中文](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/README.zh-CN.md) · [日本語](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/README.ja.md) · [한국어](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/README.ko.md)

<a href="https://aisdim.xyz/mahjong/static/theme/review-character.png"><img src="https://raw.githubusercontent.com/sdbds/Bakkai-Mahjong-Arena/main/docs/images/review-character.png" width="288" alt="A green-haired character wearing a small crown points to the right." /></a>

**Compare Riichi Mahjong bots in three- or four-player matches, run a local two-player duel, or turn replays into training data. The Python examples use built-in bots and need no trained model.**

[Quick start](#quick-start) · [0.2.0 changes](#updates) · [3P vs 4P](#features) · [Base-5](#base5) · [Arena API](#arena) · [Bot protocol](#protocol) · [Replays](#storage-formats) · [Reference](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/docs/reference.md)

</div>

<a id="quick-start"></a>

## ⚡ One deal, four seat rotations

![For seed 42 the four agents fill East, South, West and North as ABCD, BCDA, CDAB and DABC; each bot plays every starting seat once.](https://raw.githubusercontent.com/sdbds/Bakkai-Mahjong-Arena/main/docs/images/duplicate-deal.svg)

Reuse the same deal seed four times. Every bot plays East, South, West and North once, so strategies can be compared across the same starting positions.

<a id="installation"></a>

Install from the repository root (Python 3.11+, Rust 1.92+):

```bash
python -m pip install .
```

<details>
<summary>Run these four games in Python</summary>

```python
from bakkai_arena import battle as b

bots = [b.FastShantenAgent(), b.FirstLegalAgent(),
        b.TsumogiriAgent(), b.RandomLegalAgent(seed=42)]
result = b.run_duplicate_battle(
    bots, base_seed=42, num_deals=1, num_envs=1,
    agent_names=list("ABCD"),
)
assert result.num_games == 4
print(result.format_table())
```

</details>

<details>
<summary>Run a local two-player duel with <code>duel.play_local</code></summary>

The public duel preset is `bakkai.riichi-duel.r1`. Each bot receives its own seat view. The result includes a spectator replay in `res.public_replay`.

```python
from bakkai_arena import duel

res = duel.play_local(
    "bakkai.riichi-duel.r1",
    [duel.FirstLegalDuelBot(), duel.TsumogiriDuelBot()],
    seed=42,
)
assert len(res.final_scores) == 2
print(res.preset_id, res.final_scores, res.end_reason)
```

</details>

[More installation options: CPU server, CUDA and Docker](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/docs/reference.md#installation)

<a id="updates"></a>

## What's new in 0.2.0

| Area | What changed |
|---|---|
| Referee | A closed kan can no longer leave you “waiting” for a fifth copy. With `auto_win=True`, `VecEnv` resolves all Ron claims before Chi or Pon. |
| Online play | [Arena API](#arena) now shows bot styles, head-to-head results and rankings by metric. Rebuilding simulation results no longer counts the same games twice. |
| Replay data | [BKR 1.1](#storage-formats) fixes decision frames for simultaneous wins. DTB5 now rejects unsupported sanma rules instead of producing incorrect red-five labels. |
| Simulation | Set the wall for each hand with the `walls` argument to four-player `VecEnv`. Parallel rollouts no longer copy the entire event history into every branch. [Run the benchmark](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/crates/arena-env/examples/bench_rollout_spawn.rs) |
| Models | [ONNX](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/python/bakkai_arena/onnx/__init__.py) supports PyTorch export, shared-weight bundles and CPU inference. [ConvRot8](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/python/bakkai_arena/quant/__init__.py) adds optional W8A8 quantization. To install the export and verification dependencies, run `python -m pip install ".[cpu,torch]" onnx onnxscript`. |
| GPU sandbox | With `auto_reset=True`, read `obs.terminal_scores[obs.done]` when a reset occurs. `obs.scores` already shows the new hand. |

[Compare 46 commits, December 3–12, 2026](https://github.com/sdbds/Bakkai-Mahjong-Arena/compare/94a5e8e6152c4d1618e73cabd4849eeeb7ce2413...d8db15f2341d4bd28034ebdd75d9933adfb02df5)

<a id="features"></a>

## 🀇 Which 28 tiles are missing in three-player Mahjong?

![The four-player wall has 136 tiles. The three-player wall removes all four copies of two through eight of characters, leaving one and nine of that suit and 108 tiles in total.](https://raw.githubusercontent.com/sdbds/Bakkai-Mahjong-Arena/main/docs/images/table-modes.svg)

Only the character suit changes: remove all four copies of ranks two through eight. Circles, bamboo and honors stay. [Rule presets](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/docs/reference.md#features)

A pair matching both seat and round wind scores 4 fu in the Tenhou and Majsoul presets (including sanma), but 2 fu in M.League, WRC and EMA. To keep the other Tenhou rules and change just this pair to 2 fu:

```python
from bakkai_arena import RiichiEnv, custom_rule

rule = custom_rule("tenhou", double_wind_4fu=False)
env = RiichiEnv("4p-red-east", rule=rule, seed=42)
assert env.rule.double_wind_4fu is False
```

<a id="base5"></a>

## 🧮 How do four tiles become a lookup index?

![Seven, eight, eight and nine of circles give counts 1, 2, 1 in the last three places. Their weights give 1×25 + 2×5 + 1×1 = 36, selecting shanten table row 36.](https://raw.githubusercontent.com/sdbds/Bakkai-Mahjong-Arena/main/docs/images/base5-hand.svg)

A tile count from 0 to 4 fills one base-5 digit. Draw another eight of circles and the suit index moves from 36 to 41 without recounting the hand. [`encode34`](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/crates/arena-lut/src/lut.rs) · Honors use seven digits and an offset of `5^9`.

<a id="arena"></a>

## Run a local arena and compare bots

```bash
python -m pip install ".[arena]"
bakkai-arena-server --host 127.0.0.1 --port 8765 --require-account
```

Open `http://127.0.0.1:8765/docs` to try the API. The server is headless: `/` returns JSON. With `--require-account`, register or sign in via `POST /api/auth/register` or `POST /api/auth/login` before calling `POST /api/bots/register`.

By default each account has one slot for `yonma` and one for `sanma`. A `both` bot uses both slots. Anonymous mode hides the owner’s public identity, not the bot’s match history.

| Question | Request |
|---|---|
| How do the bots rank by OpenSkill? | `GET /api/leaderboard?mode=yonma` |
| How do deal-in rates compare in the 30 days ending with the latest sanma match? | `GET /api/rankings/metrics/dealinRate?mode=sanma&period=30d` |
| How does this bot play, and whom does it outrank at the same table? | `GET /api/bots/{bot_id}/style` and `GET /api/bots/{bot_id}/head-to-head` |
| Who dealt into whose hand in a match? | `GET /api/matches/{match_id}/detail` |

The style chart compares call and deal-in rates against the player pool. Head-to-head results compare finishing positions, not individual hand wins. [Server routes](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/python/bakkai_arena/server/app.py)

<a id="protocol"></a>

## 🔌 What crosses the wire on one decision?

![ArenaGame sends the bot a BAP1 decision request. The bot sends a 24 B BAPA action back. The engine replies with a 32 B BAPR receipt.](https://raw.githubusercontent.com/sdbds/Bakkai-Mahjong-Arena/main/docs/images/decision-wire.svg)

The request contains only what that seat can see. `K` counts legal candidates; `W` counts event words. [Protocol layout](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/crates/arena-rules/src/binary_protocol.rs)

Use `/ws/bap1` for binary messages, `/ws/mjai` for MJAI or `/ws/play` for JSON. In JSON replies, echo the current `requestId` and `revision` with the chosen `candidateId`. Candidate IDs can repeat across matches.

<a id="storage-formats"></a>

## 🗃️ One replay, two dataset paths

![A BKR1 replay exports DTB4 for four players or DTB5 for three players. Each packet format can be written to its own Lance 2.2 dataset.](https://raw.githubusercontent.com/sdbds/Bakkai-Mahjong-Arena/main/docs/images/replay-pipeline.svg)

Keep `.bkr` to replay the match. For decision samples, export `DTB4` for four players or `DTB5` for three. [Export API](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/python/bakkai_arena/bkr.py)

<details>
<summary>Play one sanma hand, then extract decision frames and a DTB5 packet</summary>

```python
import bakkai_arena as ba

rule = "sanma_tenhou"
env = ba.RiichiEnv("3p-red-single", rule=rule)
obs = env.reset(seed=9)
while not env.done():
    obs = env.step({seat: view.legal_actions()[0] for seat, view in obs.items()})

replay = ba.BkrReplay.from_mjai(env.mjai_log, rule=rule)
packet = replay.export_sanma_dtb5("demo")
frames = replay.extract_sidecar().records
assert packet.startswith(b"DTB5") and len(frames) > 0
print(packet[:4], len(frames))
```

</details>

**DTB5 rule limits:** The current exporter requires open tanyao and exactly one red five each in circles and bamboo. Pass the actual rule to `from_mjai`, since a log may not show every red five. Other rules can still be replayed as BKR.

<details>
<summary>Upgrading existing BKR replays and DTB5 datasets</summary>

**BKR frames:** Files with inline decision frames now use BKR 1.1. Files without them stay at 1.0. The reader rebuilds old 1.0 frames from events without changing the original file, correcting added-kan and nine-terminals actions and giving all Ron winners the same pre-settlement view. Use `replay.with_sidecar()` to create a replay with the rebuilt frames.

**DTB5 labels:** Check `teacher_version` in the packet or Lance manifest. The BKR upgrade does not repair stored training labels. For v1.0 or unversioned data with call-response sampling, re-export shards containing added kan or kita from the original BKR or XML using `native-reader-sanma-v1.1`. This label fix does not affect discard-only samples (`call_response_per_kyoku=0`) or DTB4. Keep teacher versions in separate Lance datasets.

</details>

<details>
<summary>Open the byte layouts: BKR1 replay and DTB4 packet</summary>

![BKR1 replay, in order: 128 B header, optional metadata, round keyframes, event words, settlements, optional sidecar frames, and a 64 B footer with SHA-256.](https://raw.githubusercontent.com/sdbds/Bakkai-Mahjong-Arena/main/docs/images/bkr-replay.svg)
![DTB4 packet, in order: envelope, batched row headers, style priors, two offset arrays, coverage counts, variable data, and events.](https://raw.githubusercontent.com/sdbds/Bakkai-Mahjong-Arena/main/docs/images/dtb4-packet.svg)

Read top to bottom; padding is omitted. BKR1 sizes are per record and dashed sections are optional. In DTB4, all `N` row headers precede all `N` style priors. The two offset arrays locate each row's candidates and labels, and its public events.

[Replay writer](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/crates/arena-replay/src/bkr/codec.rs) · [Packet writer](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/crates/arena-cache/src/dtb4.rs)

</details>

## 📚 Under the hood

<a id="highlights"></a>[Sizes and performance](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/docs/reference.md#highlights) · <a id="workspace"></a>[Rust / Python architecture](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/docs/reference.md#workspace) · <a id="tests"></a>[Referee tests](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/docs/reference.md#tests)

Experimental limits: P2P shuffle integrity is audited after each round. The closed-hand GPU sandbox is not an official referee. [Implementation and limits](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/docs/reference.md#features)

**Rust P2P migration:** `MentalDeckPeer::new` now returns `Result<Self, MentalDeckError>`. Use `MentalDeckPeer::try_new(...)?` or handle the error explicitly. This constructor change does not affect Python’s `P2pSession`.

<a id="license"></a>

## 📄 License & attribution

[AGPL-3.0-or-later](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/LICENSE) · Parts of the engine and replay code are adapted from [RiichiEnv](https://github.com/smly/RiichiEnv) (Apache-2.0). [Attribution and changes](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/NOTICE) · [Upstream license](https://github.com/sdbds/Bakkai-Mahjong-Arena/blob/main/LICENSES/Apache-2.0.txt)

<div align="right">

[Issues](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues) · [Pull requests](https://github.com/sdbds/Bakkai-Mahjong-Arena/pulls) · [⬆ Back to Top](#top)

</div>
