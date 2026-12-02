# Bakkai-Mahjong-Arena

High-speed, **model-agnostic** Japanese Riichi Mahjong rules engine, MahJax Base-5 lookup algorithms, multi-format replay toolkit, `CompactV4` (`DTB4` / Lance 2.2) dataset cache pipeline, pure-CPU server battle harness, and CUDA GPU acceleration — packaged as a standalone Rust workspace + Python SDK (`bakkai_arena`).

> **Clean Architecture**: Contains **zero** neural network model definitions, loss functions, or training loops. All observations, replay tools, and `CompactV4` dataset cache codecs are strictly model-agnostic.

---

## Installation Profiles

Choose the lightweight dependency profile matching your environment:

```bash
# 1. Core pure-CPU engine (only requires numpy; zero PyTorch / CUDA / Arrow)
pip install .

# 2. Pure-CPU server deployment & match-testing (adds ONNX Runtime CPU + orjson; NO PyTorch / CUDA / training deps)
pip install ".[cpu]"          # alias: pip install ".[server-cpu]"

# 3. Dataset cache reading & Lance 2.2 building (adds pyarrow + pylance + orjson; NO PyTorch needed)
pip install ".[cache]"

# 4. CUDA GPU MahJax LUT kernels & GPU CompactV4 decoding (adds torch + cupy)
pip install ".[gpu]"

# 5. Headless Online AI Arena Server (FastAPI + WebSocket BAP1/JSON/MJAI + SQLite WAL + OpenSkill Ladder)
pip install ".[arena]"
bakkai-arena-server --data-dir ./arena_data --port 8765

# Or one-command Docker deployment:
docker compose up -d --build
```

---

## Features

1. **Common Rule Presets & Full Custom Rules (`GameRule` / `custom_rule`)**
   - Built-in presets for **4-Player (`yonma`)** and **3-Player (`sanma`)**:
     - `"tenhou"` (25k/30k, 3 red fives, kuitan, kazoe yakuman, double ron, sanchahou draw, tobi, agari-yame, West sudden death)
     - `"mleague"` (25k/30k, `+30/+10/-10/-30` uma + `+20` oka = `+50/+10/-10/-30`, 3 red fives, **kiriage mangan**, **sanbaiman cap**, **atamahane / head-bump**, no tobi, no agari-yame, no West extension, no abortive draws)
     - `"majsoul"` (25k/30k, double yakumans, kokushi ankan ron, liability-only pao)
     - `"wrc"` / `"ema"` (30k/30k, **0 red fives**, kiriage mangan, head-bump, no tobi, no abortive draws)
     - `"sanma_tenhou"` & `"sanma_majsoul"` (35k/40k, 108-tile wall, Kita nukidora)
   - Every rule knob (`starting_score`, `min_win_score`, `uma`, `honba_unit`, `tenpai_pool`, `aka_man/pin/sou` `0..=4`, `kuitan_allowed`, `kiriage_mangan`, `kazoe_yakuman`, `ura_dora_enabled`, `kan_dora_enabled`, `double_ron_allowed`, `tobi_ends_game`, `agari_yame`, `sudden_death`, abortive draws) is individually customizable via `ba.custom_rule(...)`.

2. **Pure-CPU Server Deployment, De-MJAI'd Native Protocol & `BAP1` Binary Wire (`bakkai_arena.protocol`)**
   - **Stateless Match Protocol (`ArenaGame` & `bakkai_arena.protocol`)**: `ArenaGame.snapshot()` is strictly public (zero concealed hands or wall tiles), `ArenaGame.seat_view(seat)` defaults to MJAI-free native bit-packed observations (`EventWord32` + `Base-5 [u32; 4]` + `TileSet64` bitmasks), and `MjaiBotAdapter` bridges legacy Mortal/MJAI bots at the edge (`include_mjai=True`).
   - **Zero-JSON Binary Inference Wire (`BAP1`)**: `ArenaGame.binary_decision_request(seat)` / `submit_binary(...)` and zero-copy `BinaryDecisionView` (`256 B` cache-line aligned header + `K × 16 B` lossless red-five-aware candidates + `W × 4 B` masked `EventWord32`, `24 B` `BAPA` action, `32 B` `BAPR` receipt) shrink per-step payloads **15.8x** (`~645 B` vs `10.2 KB`).
   - **Parallel CPU Match & Duplicate Evaluation (`bakkai_arena.battle`)**: Runs `run_cpu_battle` and variance-reduced **duplicate-deal** series (`run_duplicate_battle`) with **zero** PyTorch or GPU dependencies. `VecEnv` defaults to upstream-compatible `82`/`60`-dim RL action encoding while offering `preserve_aka_actions=True` (`34..36` in 4P, `60..61` in 3P) when discrete policies need independent red-five discard slots.
   - Includes pure-CPU baseline agents (`FastShantenAgent`, `TsumogiriAgent`, `RandomLegalAgent`, `FirstLegalAgent`) and `OnnxPolicyAgent` / `create_cpu_onnx_session`.

3. **Server-less P2P Protocol & Host-Disconnect Failover (`crates/arena-p2p` & `bakkai_arena.p2p`) — *Experimental / Post-Kyoku Audited***
   - **Mental Mahjong Shuffle + Stage B DLEQ + Post-Kyoku Bijection Audit**: Commutative prime-order Curve25519 subgroup shuffle (`136`/`108` tiles) with Chaum-Pedersen DLEQ proofs on Stage B per-slot re-encryption and full-deck bijection verification at round end. *(Experimental: Stage A permutation proofs are not yet implemented; deck integrity against Stage A substitution is verified post-kyoku rather than via a live Bayer-Groth ZK shuffle proof.)*
   - **Host Crash Continuation (`4 -> 3 -> 2`) & Split-Brain Guard**: Per-slot `(t, K)` Shamir secret sharing with Feldman commitments + Desmedt-Jajodia zero-decryption proactive resharing (`(3, 4) -> (2, 3)`) unlocks strictly one needed slot per draw when the Host or a peer crashes; majority Ed25519 `QuorumCertificate`s block `2 vs 2` split-brain forks; `2 -> 1` single-survivor island falls back seamlessly to local AI practice (`p2pIntegrity = "single_survivor_unrated"`).
   - **Cryptographic Anti-Cheat**: Verifies `TileSlotProof` on every discard/meld/win (blocking tile-swap cheats), masks unrevealed draw tiles in live `EventWord32` streams, and runs Post-Kyoku concealed-hand & full-deck audits with witness-signed `SlashEvidence`.

4. **`CompactV4` (`DTB4` + Lance 2.2) Dataset Cache Architecture (`crates/arena-cache` & `bakkai_arena.cache`)**
   - **Rust `DTB4` Streaming Exporter** (`arena-cache-export` CLI & `ba.cache.export_tenhou_game_dtb4` / `export_records_dtb4`): Converts MJAI / Tenhou / M-League logs directly into ultra-compact `CompactV4` binary packets (`214B` `HEADER_V4` + `126B` `STYLE_PRIOR` + `1–2B` `events-v2` opcodes + sparse bit-packed MahJax ground-truth labels) — ~45x smaller than uncompressed tensors.
   - **Pure-NumPy & Zero-Copy PyTorch Codec (`CompactV4Codec`)**: Losslessly encodes/decodes `CompactV4` rows in pure NumPy (`as_torch=False`) or zero-copy PyTorch views (`as_torch=True`).
   - **Memory-Capped Lance 2.2 Store (`CompactLanceV4Storage`, `write_dtb4_stream_to_lance`)**: Compatible with existing `defense-compact-lance-v4` datasets; supports `"live"`, `"prior"`, and `"zero"` opponent style modes plus raw byte fetching (`raw_batch`) for GPU decoding.
   - **CUDA Fused Decoder (`decode_compact_v4_cuda`)**: Reconstructs all feature and label tensors directly in GPU VRAM via CuPy `RawKernel` + DLPack.

5. **MahJax Base-5 Lookup Algorithms & Experimental GPU Sandbox (`bakkai_arena.gpu`)**
   - Exact O(1) `SHANTEN_LUT` (`17.43 MiB`), `SUIT_CAP_LUT` (`1.86 MiB`), and `HAND_LUT` (`238 KiB`).
   - `GpuHandEvaluator`: Bit-exact GPU batched shanten, 34-way discard shanten, wait masks, and ukeire.
   - `GpuMahjaxEnv`: **Experimental closed-hand (`menzen`) throughput sandbox** (38 actions, no Chi/Pon/Kan open melds, simplified closed-hand scoring — `IS_OFFICIAL_REFEREE = False`; use `RiichiEnv` / `VecEnv` / `ArenaGame` for official full-rule adjudication).

6. **Proprietary Binary `.bkr` (`BKR1`) Replay & Zero-Copy Training Sidecar (`bakkai_arena.bkr` & `bakkai_arena.replay`)**
   - **`BKR1` Binary Container (`~5.6 KB` raw / `~2.4 KB` gzipped per 4P hanchan)**: Losslessly preserves the full physical wall (`u8[136]` / `u8[108]`), dice & stack cut parameters, hand-discard slot indices, think-time deltas, custom `GameRule` binary block, per-kyoku `CRC32`, and whole-file `SHA-256` seal — **~5,500x smaller** than legacy full-frame JSONL logs and **~9x smaller** than MJAI JSONL.
   - **MahJax-Inspired Bit-Packed Primitives**: Precomputes Base-5 `[u32; 4]` haipai keyframes (`KyokuKeyframe`, `256 B`), fixed `u32` `EventWord32` instructions, lossless physical `MeldPack32` (`u32`), `DecompPack32[4]` suit decompositions, `YakuMask64` (`u64`), and `TileSet64` (`u64` wait / furiten-safe / pon / chi / kan / exhausted bitmasks).
   - **Recorder Switches & Optional `384 B` Aligned `SidecarFrame`**: `ArenaGame(..., record_bkr=True, record_pass_meta=False, include_sidecar=False)` supports configurable `CallPassMeta` recording (`record_pass_meta`) and an optional 64-byte aligned `SidecarFrame` tail section (`384 B/frame`) mapped zero-copy into NumPy (`SIDECAR_DTYPE`) / PyTorch / CUDA via `BkrReplay.extract_sidecar()` or Rayon-parallel `batch_extract_bkr_sidecars(...)`, plus direct `BkrReplay.export_dtb4(...)`.
   - **External Format Bridges**: Optional import/export adapters for **MJAI** `.jsonl`/`.jsonl.gz`, **Tenhou** `<mjloggm>` XML, and **Majsoul** (`MjSoulReplay`).

---

## Quick Start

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
dtb4_bytes = ba.cache.export_tenhou_game_dtb4("sample-game-001", mjai_jsonl_text, split="train")

# Decode on pure CPU (NumPy) or stream into a Lance 2.2 dataset
codec = ba.cache.CompactV4Codec()
for packet in ba.cache.iter_dtb4_packets(dtb4_bytes):
    headers, var_blobs, ev_blobs = ba.cache.unpack_dtb4_packet_blobs(packet)
    decoded_np = codec.decode(headers, var_blobs, ev_blobs, compact=True, as_torch=False)
```

---

## Referee Rule Tests

```bash
cargo test --workspace --exclude arena-py
```

The Rust regression suites in `crates/arena-lut`, `crates/arena-engine`, `crates/arena-obs`, `crates/arena-rules`, and `crates/arena-env` verify 4P/3P shanten/ukeire/scoring, post-riichi okuri-kan rules, fixed-wall rule edge cases, zero-JSON V5 observation parity, and multi-game invariants with no Python or GPU required.

## Workspace Structure

- `crates/arena-lut`: Pure-Rust MahJax Base-5 LUTs, 4P/3P shanten/ukeire/waits/yaku/fu scoring, tactical solvers, and custom `GameRule` presets.
- `crates/arena-engine`: Zero-JSON 4P/3P Mahjong state machine with incremental `counts34`/`base5_codes` caches and lazy MJAI rendering.
- `crates/arena-obs`: 4P/3P `Observation` encoders, `KawaOverview`, and zero-JSON `OnlineV5Tracker` (with precomputed ReaderV5 events).
- `crates/arena-json`: Strict bounded JSON parser & canonical SHA-256 digest.
- `crates/arena-rules`: `reader_teacher` ground-truth evaluator, `MjaiReplay` validator, O(1) LUT menu refresh, and zero-JSON binary submission protocol.
- `crates/arena-replay`: MJAI, Tenhou XML/archive, BKR binary replay converters, and SHA-256 hash-chained `ReplayJournal`.
- `crates/arena-cache`: Model-agnostic `CompactV4` (`DTB4`) feature/label builder & `arena-cache-export` streaming CLI.
- `crates/arena-env`: Model-agnostic Rayon `ArenaVecEnv` (with V5 batch observation & zero-JSON kyoku stats) & counterfactual `ArenaRolloutPool`.
- `crates/arena-p2p`: Pure-Rust `#![forbid(unsafe_code)]` Mental-Mahjong shuffle, Shamir/Feldman threshold failover, and `Ed25519` quorum table engine.
- `crates/arena-py`: PyO3 native extension (`bakkai_arena._native`).
- `python/bakkai_arena`: Python SDK (`VecEnv`, `compat`, `battle` pure-CPU harness, `cache` `CompactV4`/Lance/CUDA codec, `gpu` CUDA MahJax engine).

---

## License & Third-Party Notices

- **Bakkai-Mahjong-Arena** is licensed under the **GNU Affero General Public License v3.0 or later** (`AGPL-3.0-or-later`); see [LICENSE](LICENSE).
- Portions of the Mahjong rules engine, LUT-accelerated evaluator, observation encoders, and replay parsers (`crates/arena-lut`, `crates/arena-engine`, `crates/arena-obs`, `crates/arena-replay`) are derived from and substantially modified from **[RiichiEnv](https://github.com/smly/RiichiEnv)** (`riichienv-core` v0.4.11, commit `479c1faeb33d082965eef8198f63261a79c0fce3`), licensed under the **Apache License, Version 2.0**.
- See [NOTICE](NOTICE) and [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) for upstream attribution, modification notices, and full Apache-2.0 license text (bundled automatically into Python wheels via PEP 639 `license-files` and included in the Docker runtime image).
