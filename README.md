<a id="top"></a>

<div align="center">

# 🀄 Bakkai-Mahjong-Arena

🌐 **English** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

<a href="https://aisdim.xyz/mahjong/static/theme/review-character.png"><img src="docs/images/review-character.png" width="288" alt="A green-haired character wearing a small crown points to the right." /></a>

**A Riichi Mahjong referee for three or four players. Pit bots against each other and turn replays into decision datasets from Python. No model required.**

[Quick start](#quick-start) · [3P vs 4P](#features) · [Base-5](#base5) · [Bot protocol](#protocol) · [Storage](#storage-formats) · [Reference](docs/reference.md)

</div>

<a id="quick-start"></a>

## ⚡ One deal, four seat rotations

![For seed 42 the four agents fill East, South, West and North as ABCD, BCDA, CDAB and DABC; each bot plays every starting seat once.](docs/images/duplicate-deal.svg)

Reuse the same deal seed four times. Every bot plays East, South, West and North once, so strategies can be compared across the same starting positions.

<a id="installation"></a>

Install from the repository root (Python 3.11+, Rust 1.92+):

```bash
pip install .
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
print(result.format_table())
```

</details>

[More installation options: CPU server, CUDA and Docker](docs/reference.md#installation)

<a id="features"></a>

## 🀇 Which 28 tiles are missing in three-player Mahjong?

![The four-player wall has 136 tiles. The three-player wall removes all four copies of two through eight of characters, leaving one and nine of that suit and 108 tiles in total.](docs/images/table-modes.svg)

Only the character suit changes: remove all four copies of ranks two through eight. Circles, bamboo and honors stay. [Rule presets](docs/reference.md#features)

<a id="base5"></a>

## 🧮 How do four tiles become a lookup index?

![Seven, eight, eight and nine of circles give counts 1, 2, 1 in the last three places. Their weights give 1×25 + 2×5 + 1×1 = 36, selecting shanten table row 36.](docs/images/base5-hand.svg)

A tile count from 0 to 4 fills one base-5 digit. Draw another eight of circles and the suit index moves from 36 to 41 without recounting the hand. [`encode34`](crates/arena-lut/src/lut.rs) · Honors use seven digits and an offset of `5^9`.

<a id="protocol"></a>

## 🔌 What crosses the wire on one decision?

![ArenaGame sends the bot a BAP1 decision request. The bot sends a 24 B BAPA action back. The engine replies with a 32 B BAPR receipt.](docs/images/decision-wire.svg)

The request contains only what that seat can see. `K` counts legal candidates; `W` counts event words. [Protocol layout](crates/arena-rules/src/binary_protocol.rs)

<a id="storage-formats"></a>

## 🗃️ One replay, two dataset paths

![A BKR1 replay exports DTB4 for four players or DTB5 for three players. Each packet format can be written to its own Lance 2.2 dataset.](docs/images/replay-pipeline.svg)

Keep `.bkr` to replay the match. For decision samples, export `DTB4` for four players or `DTB5` for three. [Export API](python/bakkai_arena/bkr.py)

**Sanma cache compatibility:** Check `teacher_version` in DTB5 packet metadata or the Lance manifest. `native-reader-sanma-v1.1` corrects labels during pending declarations. Old packets remain readable, but decoding cannot repair stored labels. For v1.0 or unversioned exports with call-response sampling enabled, re-export shards whose source replays contain added kan or kita from the original BKR or Tenhou logs. Discard-only exports (`call_response_per_kyoku=0`) and four-player caches are unaffected. Keep different teacher versions in separate Lance datasets.

<details>
<summary>Open the byte layouts: BKR1 replay and DTB4 packet</summary>

![BKR1 replay, in order: 128 B header, optional metadata, round keyframes, event words, settlements, optional sidecar frames, and a 64 B footer with SHA-256.](docs/images/bkr-replay.svg)
![DTB4 packet, in order: envelope, batched row headers, style priors, two offset arrays, coverage counts, variable data, and events.](docs/images/dtb4-packet.svg)

Read top to bottom; padding is omitted. BKR1 sizes are per record and dashed sections are optional. In DTB4, all `N` row headers precede all `N` style priors. The two offset arrays locate each row's candidates and labels, and its public events.

[Replay writer](crates/arena-replay/src/bkr/codec.rs) · [Packet writer](crates/arena-cache/src/dtb4.rs)

</details>

## 📚 Under the hood

<a id="highlights"></a>[Sizes and performance](docs/reference.md#highlights) · <a id="workspace"></a>[Rust / Python architecture](docs/reference.md#workspace) · <a id="tests"></a>[Referee tests](docs/reference.md#tests)

Experimental limits: P2P shuffle integrity is audited after each round. The closed-hand GPU sandbox is not an official referee. [Implementation and limits](docs/reference.md#features)

<a id="license"></a>

## 📄 License & attribution

[AGPL-3.0-or-later](LICENSE) · Parts of the engine and replay code are adapted from [RiichiEnv](https://github.com/smly/RiichiEnv) (Apache-2.0). [Attribution and changes](NOTICE) · [Upstream license](LICENSES/Apache-2.0.txt)

<div align="right">

[Issues](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues) · [Pull requests](https://github.com/sdbds/Bakkai-Mahjong-Arena/pulls) · [⬆ Back to Top](#top)

</div>
