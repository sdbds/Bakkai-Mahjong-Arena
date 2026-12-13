<a id="top"></a>

# Bakkai-Mahjong-Arena · Technical Reference

Python SDK: `bakkai_arena`. No neural network definitions, loss functions, or training loops.

[← Back to the visual guide](../README.md)

🌐 **English** · [简体中文](reference.zh-CN.md) · [日本語](reference.ja.md) · [한국어](reference.ko.md)

[Metrics](#highlights) · [Installation & Docker](#installation) · [Features & rules](#features) · [Full examples](#quick-start) · [Referee tests](#tests) · [Architecture](#workspace) · [License](#license)

[![GitHub Stars](https://img.shields.io/github/stars/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=github&color=f59e0b)](https://github.com/sdbds/Bakkai-Mahjong-Arena/stargazers)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-2563eb?style=flat-square&logo=gnu&logoColor=white)](../LICENSE)
![Rust](https://img.shields.io/badge/Rust-1.92%2B%20%28Edition%202024%29-DEA584?style=flat-square&logo=rust&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)

---

<a id="highlights"></a>

## ✨ At a Glance

| Subsystem | Key Format / Metric | Engineering Advantage |
| :--- | :--- | :--- |
| **⚡ `BAP1` Binary Wire** | `~645 B` / step (`256 B` aligned header) | **15.8× smaller** than `10.2 KB` JSON payloads; zero-JSON native inference |
| **🎞️ `.bkr` (`BKR1`) Replay** | `~5.6 KB` raw / `~2.4 KB` gzipped per 4P hanchan | **~5,500× smaller** than full-frame JSONL, **~9× smaller** than MJAI JSONL |
| **📦 `CompactV4` (`DTB4`) Cache** | `214 B` row header + `126 B` style prior; variable actions and events | **~45× smaller** than uncompressed tensors; Lance 2.2 & CUDA fused decode |
| **🧮 MahJax Base-5 LUTs** | `17.43 MiB` Shanten · `1.86 MiB` Cap · `238 KiB` Hand | Bit-exact **O(1)** 4P/3P shanten, ukeire, wait masks & GPU batch evaluation |
| **🖥️ Pure-CPU Battle Harness** | Zero PyTorch / CUDA / Arrow required | Parallel Rayon `VecEnv`, duplicate-deal evaluation & ONNX Runtime CPU |

---

<a id="installation"></a>

## 🛠️ Installation Profiles

Choose the lightweight dependency profile matching your environment:

| Profile | Command | Added Dependencies | Ideal Use Case |
| :--- | :--- | :--- | :--- |
| **Core (Pure CPU)** | `pip install .` | `numpy` only | Core rules engine, LUTs, `VecEnv`, `.bkr` replays (zero PyTorch / CUDA / Arrow) |
| **CPU Server / Battle** | `pip install ".[cpu]"` *(alias: `.[server-cpu]`)* | `onnxruntime`, `orjson` | Pure-CPU server deployment & match-testing without training dependencies |
| **Dataset Cache** | `pip install ".[cache]"` | `pyarrow`, `pylance`, `orjson` | Reading `CompactV4` caches & building Lance 2.2 datasets (no PyTorch needed) |
| **CUDA GPU** | `pip install ".[gpu]"` | `torch`, `cupy-cuda12x` | CUDA MahJax LUT kernels & fused GPU `CompactV4` decoding |
| **Online AI Arena** | `pip install ".[arena]"` | `fastapi`, `uvicorn`, `websockets`, `httpx` | Headless AI Arena server (`BAP1`/JSON/MJAI + SQLite WAL + OpenSkill ladder) |

Start the arena server locally, or use Docker Compose:

```bash
pip install ".[arena]"
bakkai-arena-server --data-dir ./arena_data --port 8765

# Or use Docker Compose
docker compose up -d --build
```

---

<a id="features"></a>

## 🚀 Features

### 1. 🎲 Common Rule Presets & Full Custom Rules (`GameRule` / `custom_rule`)

Built-in presets for **4-Player (`yonma`)** and **3-Player (`sanma`)**:

| Preset | Mode | Start / Target | Red Fives | Notable Rules |
| :--- | :---: | :---: | :---: | :--- |
| `"tenhou"` | 4P | 25k / 30k | 3 | Kuitan, kazoe yakuman, double ron, sanchahou draw, tobi, agari-yame, West sudden death |
| `"mleague"` | 4P | 25k / 30k | 3 | `+30/+10/-10/-30` uma + `+20` oka (`+50/+10/-10/-30`), **kiriage mangan**, **sanbaiman cap**, **atamahane / head-bump**, no tobi, no agari-yame, no West extension, no abortive draws |
| `"majsoul"` | 4P | 25k / 30k | 3 | Double yakumans, kokushi ankan ron, liability-only pao |
| `"wrc"` / `"ema"` | 4P | 30k / 30k | **0** | Kiriage mangan, head-bump, no tobi, no abortive draws |
| `"sanma_tenhou"` / `"sanma_majsoul"` | 3P | 35k / 40k | 2 (`5p`, `5s`) | 108-tile wall, Kita nukidora |

- Every rule knob (`starting_score`, `min_win_score`, `uma`, `honba_unit`, `tenpai_pool`, `aka_man/pin/sou` `0..=4`, `kuitan_allowed`, `kiriage_mangan`, `kazoe_yakuman`, `ura_dora_enabled`, `kan_dora_enabled`, `double_ron_allowed`, `tobi_ends_game`, `agari_yame`, `sudden_death`, abortive draws) is individually customizable via `ba.custom_rule(...)`.

---

### 2. ⚡ Pure-CPU Server Deployment, De-MJAI'd Native Protocol & `BAP1` Binary Wire (`bakkai_arena.protocol`)

- **Stateless Match Protocol (`ArenaGame` & `bakkai_arena.protocol`)**: `ArenaGame.snapshot()` is strictly public (zero concealed hands or wall tiles), `ArenaGame.seat_view(seat)` defaults to MJAI-free native bit-packed observations (`EventWord32` + `Base-5 [u32; 4]` + `TileSet64` bitmasks), and `MjaiBotAdapter` bridges legacy Mortal/MJAI bots at the edge (`include_mjai=True`).
- **Zero-JSON Binary Inference Wire (`BAP1`)**: `ArenaGame.binary_decision_request(seat)` / `submit_binary(...)` and zero-copy `BinaryDecisionView` (`256 B` cache-line aligned header + `K × 16 B` lossless red-five-aware candidates + `W × 4 B` masked `EventWord32`, `24 B` `BAPA` action, `32 B` `BAPR` receipt) shrink per-step payloads **15.8×** (`~645 B` vs `10.2 KB`).
- **Parallel CPU Match & Duplicate Evaluation (`bakkai_arena.battle`)**: Runs `run_cpu_battle` and variance-reduced **duplicate-deal** series (`run_duplicate_battle`) with **zero** PyTorch or GPU dependencies. `VecEnv` defaults to upstream-compatible `82`/`60`-dim RL action encoding while offering `preserve_aka_actions=True` (`34..36` in 4P, `60..61` in 3P) when discrete policies need independent red-five discard slots.
- **Built-in Pure-CPU Agents**: Includes baseline agents (`FastShantenAgent`, `TsumogiriAgent`, `RandomLegalAgent`, `FirstLegalAgent`) alongside `OnnxPolicyAgent` / `create_cpu_onnx_session`.

---

### 3. 🔐 Server-less P2P Protocol & Host-Disconnect Failover (`crates/arena-p2p` & `bakkai_arena.p2p`)

East and South matches use the local referee's match-end rules. With `sudden_death=True`, a dealer rotation below the target score can extend play by up to one wind. The `agari_yame` setting controls early termination when the dealer leads.

Rust migration: `MentalDeckPeer::new` now returns `Result<Self, MentalDeckError>`, just like `try_new`. Use `MentalDeckPeer::try_new(...)?` or handle the error explicitly instead of relying on a panic for invalid seats. Python's `P2pSession` API is unchanged.

> [!NOTE]
> **Experimental / Post-Kyoku Audited**: Stage A permutation proofs are not yet implemented; deck integrity against Stage A substitution is verified post-kyoku rather than via a live Bayer-Groth ZK shuffle proof.

- **Mental Mahjong Shuffle + Stage B DLEQ + Post-Kyoku Bijection Audit**: Commutative prime-order **NIST P-384** (`secp384r1`, cofactor `h = 1`, interim classical stopgap replacing 256-bit Curve25519) shuffle (`136`/`108` tiles) with RFC 9380 `P384_XMD:SHA-384_SSWU_RO_` tile generators, Chaum-Pedersen DLEQ proofs on Stage B per-slot re-encryption, and full-deck bijection verification at round end.
- **Host Crash Continuation (`4 -> 3 -> 2`), Post-Quantum Transport Envelopes & Split-Brain Guard**: Per-slot `(t, K)` Shamir secret sharing with Feldman commitments + Desmedt-Jajodia zero-decryption proactive resharing (`(3, 4) -> (2, 3)`), with all private share and reshare packages sealed end-to-end via FIPS 203 **`ML-KEM-1024 + AES-256-GCM`**, unlocks strictly one needed slot per draw when the Host or a peer crashes; majority FIPS 204 **`ML-DSA-87`** `QuorumCertificate`s binding `SHA-384` board-state digests block `2 vs 2` split-brain forks; `2 -> 1` single-survivor island falls back seamlessly to local AI practice (`p2pIntegrity = "single_survivor_unrated"`).
- **Cryptographic Anti-Cheat**: Verifies `TileSlotProof` on every discard/meld/win (blocking tile-swap cheats), masks unrevealed draw tiles in live `EventWord32` streams, and runs Post-Kyoku concealed-hand & full-deck audits with witness-signed `SlashEvidence`.

---

### 4. 📦 `CompactV4` (`DTB4` + Lance 2.2) Dataset Cache Architecture (`crates/arena-cache` & `bakkai_arena.cache`)

- **Export samples from replays**: Use `arena-cache-export` or `ba.cache.export_mjai_game_dtb4` / `export_records_dtb4` to convert MJAI or M-League logs to `DTB4`. A public draw takes `1 B`, a discard takes `2 B`, and a meld also carries its tile list.
- **Pure-NumPy & Zero-Copy PyTorch Codec (`CompactV4Codec`)**: Losslessly encodes/decodes `CompactV4` rows in pure NumPy (`as_torch=False`) or zero-copy PyTorch views (`as_torch=True`).
- **Memory-Capped Lance 2.2 Store (`CompactLanceV4Storage`, `write_dtb4_stream_to_lance`)**: Compatible with existing `defense-compact-lance-v4` datasets; supports `"live"`, `"prior"`, and `"zero"` opponent style modes plus raw byte fetching (`raw_batch`) for GPU decoding.
- **CUDA Fused Decoder (`decode_compact_v4_cuda`)**: Reconstructs all feature and label tensors directly in GPU VRAM via CuPy `RawKernel` + DLPack.

---

### 5. 🧮 MahJax Base-5 Lookup Algorithms & Experimental GPU Sandbox (`bakkai_arena.gpu`)

- **Exact O(1) Lookup Tables**: `SHANTEN_LUT` (`17.43 MiB`), `SUIT_CAP_LUT` (`1.86 MiB`), and `HAND_LUT` (`238 KiB`).
- **`GpuHandEvaluator`**: Bit-exact GPU batched shanten, 34-way discard shanten, wait masks, and ukeire.
- **`GpuMahjaxEnv`**: **Experimental closed-hand (`menzen`) throughput sandbox** (38 actions, no Chi/Pon/Kan open melds, simplified closed-hand scoring — `IS_OFFICIAL_REFEREE = False`; use `RiichiEnv` / `VecEnv` / `ArenaGame` for official full-rule adjudication).
- With `auto_reset=True`, `step()` flags ended tables in `obs.done`. After a reset, read `obs.terminal_scores[obs.done]` for final scores. The regular scores and legal actions already describe the next hand. Without a reset, `terminal_scores` is `None`.

---

### 6. 🎞️ Proprietary Binary `.bkr` (`BKR1`) Replay & Zero-Copy Training Sidecar (`bakkai_arena.bkr` & `bakkai_arena.replay`)

- **`BKR1` Binary Container (`~5.6 KB` raw / `~2.4 KB` gzipped per 4P hanchan)**: Losslessly preserves the full physical wall (`u8[136]` / `u8[108]`), dice & stack cut parameters, hand-discard slot indices, think-time deltas, custom `GameRule` binary block, per-kyoku `CRC32`, and whole-file `SHA-256` seal — **~5,500× smaller** than legacy full-frame JSONL logs and **~9× smaller** than MJAI JSONL.
- **MahJax-Inspired Bit-Packed Primitives**: Precomputes Base-5 `[u32; 4]` haipai keyframes (`KyokuKeyframe`, `256 B`), fixed `u32` `EventWord32` instructions, lossless physical `MeldPack32` (`u32`), `DecompPack32[4]` suit decompositions, `YakuMask64` (`u64`), and `TileSet64` (`u64` wait / furiten-safe / pon / chi / kan / exhausted bitmasks).
- **Recorder Switches & Optional `384 B` Aligned `SidecarFrame`**: `ArenaGame(..., record_bkr=True, record_pass_meta=False, include_sidecar=False)` supports configurable `CallPassMeta` recording (`record_pass_meta`) and an optional 64-byte aligned `SidecarFrame` tail section (`384 B/frame`) mapped zero-copy into NumPy (`SIDECAR_DTYPE`) / PyTorch / CUDA via `BkrReplay.extract_sidecar()` or Rayon-parallel `batch_extract_bkr_sidecars(...)`, plus direct `BkrReplay.export_dtb4(...)`.
- **External Format Bridges**: Optional import/export adapters for **MJAI** `.jsonl`/`.jsonl.gz`, **Tenhou** `<mjloggm>` XML, and **Majsoul** (`MjSoulReplay`).
- **Training frame compatibility**: New inline sidecars use BKR 1.1. Compact files stay at 1.0, and the frame layout is unchanged. The reader rebuilds old 1.0 sidecars from events to recover added-kan, nine-terminals and multi-Ron decisions without modifying the source. Winners on one discard share the pre-settlement `event_idx`, scores and riichi sticks. Use `with_sidecar()` to create a new zero-copy version.
- **Sanma DTB5 export**: The current teacher requires open tanyao and one red five each in pinzu and souzu. Other BKR rule sets remain replayable but cannot be exported to DTB5. For MJAI logs that do not show every red five, pass the actual rule explicitly, e.g. `BkrReplay.from_mjai(events, rule="sanma_tenhou")`.

---

<a id="quick-start"></a>

## ⚡ Quick Start

### Pure-CPU Duplicate Battle Evaluation (Server / CI)

```python
import bakkai_arena as ba
from bakkai_arena.battle import FastShantenAgent, RandomLegalAgent, TsumogiriAgent, run_duplicate_battle

rule = ba.preset_rule("mleague")
agents = [
    FastShantenAgent(declare_riichi=True),
    FastShantenAgent(declare_riichi=False),
    TsumogiriAgent(),
    RandomLegalAgent(seed=42),
]
summary = run_duplicate_battle(
    agents,
    num_deals=16,           # 16 deals * 4 seat rotations = 64 bias-free games
    num_envs=16,
    game_mode="4p-red-half",
    rule=rule,
    agent_names=["Shanten+Riichi", "ShantenDama", "Tsumogiri", "Random"],
)
print(summary.format_table())
```

### `CompactV4` (`DTB4` / Lance 2.2) Dataset Cache Export & Decode

```python
import bakkai_arena as ba

# Export MJAI game directly to CompactV4 DTB4 binary packet in Rust (zero Python/model overhead)
dtb4_bytes = ba.cache.export_mjai_game_dtb4("sample-game-001", mjai_jsonl_text, split="train")

# Decode on pure CPU (NumPy) or stream into a Lance 2.2 dataset
codec = ba.cache.CompactV4Codec()
for packet in ba.cache.iter_dtb4_packets(dtb4_bytes):
    headers, var_blobs, ev_blobs = ba.cache.unpack_dtb4_packet_blobs(packet)
    decoded_np = codec.decode(headers, var_blobs, ev_blobs, compact=True, as_torch=False)
```

---

<a id="tests"></a>

## 🧪 Referee Rule Tests

```bash
cargo test --workspace --exclude arena-py
```

The Rust regression suites in `crates/arena-lut`, `crates/arena-engine`, `crates/arena-obs`, `crates/arena-rules`, and `crates/arena-env` verify 4P/3P shanten/ukeire/scoring, post-riichi okuri-kan rules, fixed-wall rule edge cases, zero-JSON V5 observation parity, and multi-game invariants with no Python or GPU required.

---

<a id="workspace"></a>

## 🏗️ Workspace Architecture

```mermaid
flowchart TB
    subgraph Rust["Rust Workspace (Edition 2024)"]
        direction LR
        LUT["arena-lut<br/>MahJax Base-5 LUTs & Rules"]
        ENG["arena-engine<br/>Zero-JSON 4P/3P Core"]
        OBS["arena-obs<br/>V5 Observations & Kawa"]
        JSON["arena-json<br/>Bounded JSON & SHA-256"]
        RULES["arena-rules<br/>Referee, Teacher & BAP1"]
        REPLAY["arena-replay<br/>BKR1 / MJAI / Tenhou"]
        CACHE["arena-cache<br/>CompactV4 DTB4 Exporter"]
        ENV["arena-env<br/>Rayon VecEnv & RolloutPool"]
        P2P["arena-p2p<br/>Mental Shuffle & Failover"]
        LUT --> ENG --> OBS --> RULES
        ENG --> REPLAY --> CACHE
        RULES --> ENV
        JSON --> RULES
        LUT --> P2P
    end

    PYO3["arena-py (PyO3 Native Extension)"]
    Rust --> PYO3

    subgraph Python["Python SDK (bakkai_arena)"]
        direction LR
        SDK["VecEnv / ArenaGame / compat"]
        BATTLE["battle (Pure-CPU & ONNX)"]
        PROT["protocol (BAP1 / MJAI)"]
        BKR["bkr & replay"]
        PCACHE["cache (Lance 2.2 & CUDA)"]
        GPU["gpu (CuPy MahJax LUTs)"]
        SERVER["server (FastAPI + OpenSkill)"]
    end

    PYO3 --> Python
```

| Crate / Package | Responsibility |
| :--- | :--- |
| [`crates/arena-lut`](../crates/arena-lut) | Pure-Rust MahJax Base-5 LUTs, 4P/3P shanten/ukeire/waits/yaku/fu scoring, tactical solvers, and custom `GameRule` presets. |
| [`crates/arena-engine`](../crates/arena-engine) | Zero-JSON 4P/3P Mahjong state machine with incremental `counts34`/`base5_codes` caches and lazy MJAI rendering. |
| [`crates/arena-obs`](../crates/arena-obs) | 4P/3P `Observation` encoders, `KawaOverview`, and zero-JSON `OnlineV5Tracker` (with precomputed ReaderV5 events). |
| [`crates/arena-json`](../crates/arena-json) | Strict bounded JSON parser & canonical SHA-256 digest. |
| [`crates/arena-rules`](../crates/arena-rules) | `reader_teacher` ground-truth evaluator, `MjaiReplay` validator, O(1) LUT menu refresh, and zero-JSON binary submission protocol. |
| [`crates/arena-replay`](../crates/arena-replay) | MJAI, Tenhou XML/archive, `BKR1` binary replay converters, and SHA-256 hash-chained `ReplayJournal`. |
| [`crates/arena-cache`](../crates/arena-cache) | Model-agnostic `CompactV4` (`DTB4`) feature/label builder & `arena-cache-export` streaming CLI. |
| [`crates/arena-env`](../crates/arena-env) | Model-agnostic Rayon `ArenaVecEnv` (with V5 batch observation & zero-JSON kyoku stats) & counterfactual `ArenaRolloutPool`. |
| [`crates/arena-p2p`](../crates/arena-p2p) | Pure-Rust `#![forbid(unsafe_code)]` P-384 Mental-Mahjong shuffle, `ML-KEM-1024` sealed Shamir/Feldman threshold failover, and `ML-DSA-87` quorum table engine. |
| [`crates/arena-py`](../crates/arena-py) | PyO3 native extension (`bakkai_arena._native`). |
| [`python/bakkai_arena`](../python/bakkai_arena) | Python SDK (`VecEnv`, `compat`, `battle` pure-CPU harness, `cache` `CompactV4`/Lance/CUDA codec, `gpu` CUDA MahJax engine, `server` headless arena). |

---

<a id="license"></a>

## 📄 License & Third-Party Notices

- **Bakkai-Mahjong-Arena** is licensed under the **GNU Affero General Public License v3.0 or later** (`AGPL-3.0-or-later`); see [LICENSE](../LICENSE).
- Portions of the Mahjong rules engine, LUT-accelerated evaluator, observation encoders, and replay parsers (`crates/arena-lut`, `crates/arena-engine`, `crates/arena-obs`, `crates/arena-replay`) are derived from and substantially modified from **[RiichiEnv](https://github.com/smly/RiichiEnv)** (`riichienv-core` v0.4.11, commit `479c1faeb33d082965eef8198f63261a79c0fce3`), licensed under the **Apache License, Version 2.0**.
- See [NOTICE](../NOTICE) and [LICENSES/Apache-2.0.txt](../LICENSES/Apache-2.0.txt) for upstream attribution, modification notices, and full Apache-2.0 license text (bundled automatically into Python wheels via PEP 639 `license-files` and included in the Docker runtime image).

[← Back to the visual guide](../README.md)
