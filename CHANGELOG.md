# Changelog

All notable changes to **Bakkai Mahjong Arena** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-13

### Breaking Changes
- **`arena-p2p` (Rust)**: `MentalDeckPeer::new` now returns `Result<Self, MentalDeckError>` instead of panicking on invalid seats; Rust callers should use `MentalDeckPeer::try_new(...)?` or handle the error explicitly. (`P2pSession` in Python is unchanged.)
- **Arena Server API**: Split administrative ban (`isDisabled`, admin-only; non-admin `PATCH` requests now return HTTP `403`) from owner self-pause (`isPaused`, which dequeues and stops auto-requeueing without closing active WebSockets or overriding admin bans).
- **Replay & Training Cache**: Inline decision-frame sidecars now write as **BKR 1.1** (legacy 1.0 sidecars are rebuilt from events on read without modifying source files); 3-player Sanma DTB5 export rejects unsupported rule configurations instead of mislabeling red fives.

### Added
- **Arena Server & Matchmaking**:
  - Split `is_paused` (owner self-pause) from `is_disabled` (admin ban) with idempotent SQLite schema migration, live WebSocket connection handling, and handshake synchronization.
  - Anonymous owner mode, OAuth handle hiding, bot descriptions/bios (100-character limit), and per-mode bot quotas (default 1 slot each for `yonma` and `sanma`).
  - Unpinned `Anchor-FastShanten` rating from a fixed 1850 so anchor ratings evolve organically.
  - Incremental `ohmyrust` CI audit gate (`.ohmyrust/check.mjs`) and rollout-spawn benchmark (`crates/arena-env/examples/bench_rollout_spawn.rs`).
- **P2P Anti-Cheat (`arena-p2p`)**:
  - Isolated `P2pPeerNode` with private zeroized keys, authenticated envelopes, certified proactive resharing, and zero-secret `P2pMatchSession` routing.
  - Non-deadlocking chombo settlement for fake concealed Riichi (`IllegalConcealedRiichi`): records `SlashEvidence`, applies Tenhou-style zero-sum mangan chombo penalties, voids the culprit's Tsumo while settling honest wins, and advances the kyoku cleanly even after culprit disconnect.
- **Python & Rust APIs**:
  - Exposed `Observation.rule`, `Observation3P.kita_tiles`, `Observation3P.rule`, and typed `_native.pyi` stubs for `count_hand_blocks`, `classify_wait_shape`, and `classify_suji_danger`.
  - Added `validate: bool = True` fast path on `GpuHandEvaluator.batch_*`.

### Fixed
- **Mahjong Referee, LUT & Rules (`arena-lut`, `arena-engine`, `arena-rules`)**:
  - Enforced the Tenhou/MjSoul 14-tile dead wall in 3P Sanma (`WallState3P`, `RolloutPool`, and P2P `WallSlotLayout`) so all 10 dora/ura indicators, up to 8 rinshan/kita draws, and 55 live draws remain strictly pairwise disjoint across all 108 tiles.
  - Rejected 5th-copy waits and wins across `HandEvaluator`, `HandEvaluator3P`, `fast_score_14_*`, and `tactical` solvers when concealed + meld counts already hold 4 copies.
  - Emitted `EngineEvent::Ankan` before Kokushi Chankan response windows without duplicate emission; resolved simultaneous Ron claims before Chi/Pon under `auto_win=True`.
  - Forwarded full `GameRule` (`kiriage_mangan`, `kazoe_yakuman`, `double_wind_4fu`, `allow_riichi_without_next_draw`) through `score_checked_with_rule`, `fu_parts`, and `tenpai_hint` (`ScoreTier::from_score_with_rule`); fixed furiten `certain` Menzen Tsumo reporting and post-Daiminkan `doujun_furiten` persistence in `duel_hint`.
  - Unified Tenhou ippatsu/chankan rules across live, projection, MJAI, Tenhou XML, legacy replay, and BKR state tracker; fixed dealer Tsumo honba (`pay_tsumo_oya`), MJAI `nagashi_eligible`, and `duel/ten.rs` terminal kyotaku distribution.
- **Observations, Env, PyO3, Replay & Cache (`arena-obs`, `arena-env`, `arena-py`, `arena-replay`, `arena-cache`)**:
  - Preserved `sequence_features` progression when `skip_mjai_logging=true` or after incremental event draining; preserved drawn red fives in `Observation::find_action` / `Observation3P::find_action`; tracked multi-aka hand counts in `OnlineV5Tracker` (including MJAI `start_kyoku`).
  - Validated `viewer_seat`, reseeded future kyokus per determinization branch, and enforced `stop_at_kyoku_end` in `ArenaRolloutPool`.
  - Fixed double-Ron second-winner honba subtraction in `py_analytics`, `RiichiEnv` `round_wind` bounds and `step()` external-MJAI cleanup, and `WindOrInt`/`Meld` tile-range validation.
  - Fixed Sanma BKR export to emit `declares_riichi: true` tenpai candidates and unbiased IPW call-response subsampling; latched `StyleTallyTrackerSanma::invalidate()` and deferred riichi tallying to `RiichiAccepted`; fixed BKR `TimeExt` + `CallPassMeta` matching, multi-initial-dora export, and gzip decompression bounds.
- **GPU, ONNX, Quant & Python SDK**:
  - Fixed `convrot_linear_cat` cache against CUDA/CPU caching-allocator pointer ABA, view/stride/neg-view aliasing, and `eval()` + `enable_grad()` bias gradient detachment; added `.resolve_neg()` before raw Triton pointer loads.
  - Added packed-dict `style_prior_bytes` `(N, 100)` shape validation and CUDA `ev_lens` bounds checking in `sanma_cuda_decoder.py`; aligned `count_valid` parity between CPU and CUDA Sanma decoders; hardened `sanma_lance_store` rollback, deduplication, and zero-copy Arrow reads.
  - Fixed `TsumogiriAgent` 3P detection under `fuse_riichi_discard=True` and multi-aka copy selection; added strict CPU LUT input validation (`lut.py`), ONNX pass guards (`passes.py`), and bounded gzip reads (`replay.py`).
- **Arena Server & Analytics**:
  - Fixed counterfactual fallback `pro_00` duplicate participant rows in `mlai_sync.py` so rating history, match lists, H2H, and period metrics never double-count `pro_00`.
  - Fixed 3P Sanma Tsumo style floors, disabled-bot exclusion from style axis scaling, `openskill` log-sum-exp stability under extreme rating spreads, and `_feed_mjai_bot` sync wrappers returning awaitables.
  - Published simulation rebuilds atomically and rejected incomplete bundles.

### Security
- **P2P Cryptography (`arena-p2p`, `arena-json`, `p2p.py`)**:
  - Prevented premature haitei-turn information leaks by gating unlocks and audits on `PublicKyokuBoard::kyoku_settled`.
  - Enforced full Stage A → Stage B → `locked_wall` digest chain continuity, per-seat ownership on staged private unlocks (`StagedKyokuDeck::oya`), cross-epoch replay binding across signatures/DLEQ/AAD/caches, and mandatory proactive resharing on threshold-reducing epoch changes.
  - Hardened `reconstruct_offline_unlock_scalar_audited` against Byzantine share `seen_x` poisoning, removed unsound multi-missing-seat sabotage framing, fixed binary-codec serde compatibility on `SlashEvidence`, ensured full secret scalar zeroization on Rayon error paths, and normalized bare `-0` integers in `arena-json`.
- **Arena Server Hardening (`bakkai_arena.server`)**:
  - Closed WebSocket API-key rotation and `is_paused` handshake TOCTOU races; disconnected banned bots on match completion (`4403`); immediately detached timed-out outbound bot sends without draining reserve banks.
  - Replaced blocking spectator broadcast locks with non-blocking bounded `_SpectatorSession(maxsize=4)` queues, room-end WebSocket closing, per-IP caps, and complete `coordinator.stop()` task draining.
  - Split `auth_limiter` / `public_limiter`, normalized IPv6 `/64` buckets, joined duplicate `X-Forwarded-For` headers right-to-left behind `trusted_proxies`, prevented `%`-prefixed empty-IP cap bypass, used UTF-8 constant-time comparison for admin tokens/OAuth state, bounded concurrent `scrypt` (`n=32768`) calls, and serialized `prune_replays` with DB-before-unlink recovery.

### Performance
- **CUDA & GPU (measured on RTX 4090)**:
  - **CUDA V5 Sanma decoder**: direct packed 2D input, FP32/FP16 native templates, single 16B-aligned VRAM arena, Warp-level parallel `var_blob`/SMEM zeroing, and coalesced `uint4` writeback — **15.26x faster** at `B=4096, compact=True` (`7.019 ms → 0.460 ms`, `8.91M rows/s`; `9.00M rows/s` GPU-resident).
  - **`GpuMahjaxEnv` & `GpuHandEvaluator`**: fused 3 CuPy kernels + batched 3-opponent Ron check + single `[2]` rare-branch sync — **7.85x faster** at `B=2048 × 100 steps` (`530.27 ms → 67.57 ms`, `3.03M env-steps/s`; `8.71x` with `auto_reset=False`).
  - **CUDA V4 Yonma kernel**: single-opponent staging unioned with replay scratch — **-60.7% static shared memory** (`22,878 B → 8,992 B`) and **1.38x–1.45x** kernel speedup (`4.01M rows/s` end-to-end).
- **Arena Server & SQLite**:
  - Dedicated WAL read-only connection pool with snapshot-pinned `_analytics_gen` cache invalidation, 4 composite covering indexes, `CROSS JOIN` head-to-head queries, N+1 query elimination, zero-deepcopy pre-serialized spectator snapshots, and off-event-loop `.bkr` export.
- **Rust Hot Paths**:
  - Shared `Arc<rayon::ThreadPool>` (`OnceLock`) across `NativeVecEnv` / `NativeRolloutPool`, zero-alloc stack `PackedRow`, zero-alloc yaku stack buffers, `SingleSuitShantenCache`, O(1) `step()` fast-path validation, selective rollback skipping on validated single-action `WaitAct`, streaming chunked Sanma DTB5 export, and Rayon + batched P-384 normalization / Montgomery batch inversion / cached verifying keys in `arena-p2p`.

---

## [0.2.0] - 2026-12-11

### Added
- Native ONNX export, shared-weight bundling, CPU runtime, and optional W8A8 **ConvRot8** quantization (`bakkai_arena.onnx`, `bakkai_arena.quant`).
- Headless Arena analytics & ranking APIs: 4-quadrant style analysis, Attack/Defense/Speed career stats, 22+ extended MJAI metrics, time-filtered leaderboards, head-to-head Wilson CI95 matchups, match deal-in matrices, official MLAI `pro_xx` / `pro_00` roster ingestion, and counterfactual analytics isolation.
- `double_wind_4fu` rule configuration, 2-player duel `EndlessEast` format, `duel_hint` furiten views, and `PATCH /api/auth/me` display name updates.
- Native Rust replay analytics operators (`count_hand_blocks`, `classify_wait_shape`, `classify_suji_danger`, `extract_match_analytics_*`).

### Fixed
- Deferred 4P kan-dora reveal until `WaitResponse` resolves without Ron.
- Replaced rollout/math modules with clean-room implementations and renamed duel presets under the `bakkai.*` namespace.
- Set explicit `User-Agent` header in `register_bot_http` and kept `pro_00` participant scores aligned with 4-seat counterfactual analytics.

---

## [0.1.0] - 2026-12-06

### Added
- Initial release of `bakkai-mahjong-arena`: Rust/PyO3 4-player Yonma and 3-player Sanma Riichi Mahjong referee engine, customizable rule presets (`tenhou`, `mjsoul`, `mleague`, `ema`, `wrc`, `sanma_tenhou`, `sanma_mjsoul`), Base-5 MahJax LUTs, parallel CPU `VecEnv` and `RolloutPool`, 4P custom preset walls, `.bkr` binary replay & `DTB4`/`DTB5` dataset pipelines, headless Arena server, experimental P2P protocol, and CUDA GPU acceleration.

[0.3.0]: https://github.com/sdbds/Bakkai-Mahjong-Arena/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/sdbds/Bakkai-Mahjong-Arena/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/sdbds/Bakkai-Mahjong-Arena/releases/tag/v0.1.0
