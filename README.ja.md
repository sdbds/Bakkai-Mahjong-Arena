<a id="top"></a>

<div align="center">

# 🀄 Bakkai-Mahjong-Arena

**高速・モデル非依存のリーチ麻雀ルールエンジン、MahJax 5進数ルックアップテーブル（LUT）、マルチフォーマット牌譜ツールキット、`CompactV4`（`DTB4` / Lance 2.2）データセットキャッシュパイプライン、純CPU サーバー対戦評価ハーネス、CUDA GPU アクセラレーション**

*独立した Rust ワークスペース + Python SDK（`bakkai_arena`）としてパッケージ化*

<br />

<!-- リポジトリステータスバッジ -->
[![GitHub Stars](https://img.shields.io/github/stars/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=github&color=f59e0b)](https://github.com/sdbds/Bakkai-Mahjong-Arena/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=github&color=3b82f6)](https://github.com/sdbds/Bakkai-Mahjong-Arena/network/members)
[![GitHub Issues](https://img.shields.io/github/issues/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=github&color=ef4444)](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues)
[![Last Commit](https://img.shields.io/github/last-commit/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=git&color=10b981)](https://github.com/sdbds/Bakkai-Mahjong-Arena/commits/main)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-2563eb?style=flat-square&logo=gnu&logoColor=white)](LICENSE)

<!-- 技術スタックバッジ -->
![Rust](https://img.shields.io/badge/Rust-1.92%2B%20%28Edition%202024%29-DEA584?style=flat-square&logo=rust&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Ready-005CED?style=flat-square&logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Arena%20Server-009688?style=flat-square&logo=fastapi&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.x%20Optional-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![Model-Agnostic](https://img.shields.io/badge/Design-Model--Agnostic-8B5CF6?style=flat-square)

<br />

<!-- クイックアクションボタン -->
[![Quick Start](https://img.shields.io/badge/Quick_Start-059669?style=for-the-badge&logo=python&logoColor=white)](#quick-start)
[![Docker Deploy](https://img.shields.io/badge/Docker_Deploy-2496ED?style=for-the-badge&logo=docker&logoColor=white)](#installation)
[![Report Bug](https://img.shields.io/badge/Report_Bug-DC2626?style=for-the-badge&logo=github&logoColor=white)](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues/new)
[![Pull Requests](https://img.shields.io/badge/Pull_Requests-7C3AED?style=for-the-badge&logo=git&logoColor=white)](https://github.com/sdbds/Bakkai-Mahjong-Arena/pulls)

<br />

<!-- 言語切替 -->
🌐 [English](README.md) · [简体中文](README.zh-CN.md) · **日本語** · [한국어](README.ko.md)

<br />

<!-- セクションナビゲーション -->
[主要指標](#highlights) · [インストール](#installation) · [主な機能](#features) · [クイックスタート](#quick-start) · [ルールテスト](#tests) · [アーキテクチャ](#workspace) · [ライセンス](#license)

</div>

---

> [!IMPORTANT]
> **クリーンなモデル非依存アーキテクチャ**：ニューラルネットワークのモデル定義、損失関数、学習ループを**一切含みません**。すべての観測エンコーダ、牌譜ツール、および `CompactV4` データセットキャッシュコーデックは厳密にモデル非依存として設計されています。

<a id="highlights"></a>

## ✨ 主要指標一覧

| サブシステム | 主要フォーマット / 指標 | エンジニアリング上の強み |
| :--- | :--- | :--- |
| **⚡ `BAP1` バイナリ通信プロトコル** | 1 ステップ約 `645 B`（`256 B` アラインヘッダ） | `10.2 KB` の JSON ペイロード比 **15.8 倍圧縮**；ゼロ JSON ネイティブ推論 |
| **🎞️ `.bkr`（`BKR1`）牌譜コンテナ** | 四麻半荘あたり生約 `5.6 KB` / gzip 約 `2.4 KB` | 従来の全フレーム JSONL 比 **約 5,500 倍**、MJAI JSONL 比 **約 9 倍** 小型化 |
| **📦 `CompactV4`（`DTB4`）キャッシュ** | `214 B` ヘッダ + `126 B` 事前分布 + `1–2 B` オペコード | 非圧縮テンソル比 **約 45 倍圧縮**；Lance 2.2 および CUDA 融合デコード対応 |
| **🧮 MahJax 5進数 LUT** | `17.43 MiB` 向聴表 · `1.86 MiB` 上限表 · `238 KiB` 手牌表 | ビット厳密な **O(1)** 四麻/三麻向聴数・受け入れ・待ち牌・GPU バッチ評価 |
| **🖥️ 純 CPU 対戦評価ハーネス** | PyTorch / CUDA / Arrow 依存ゼロ | Rayon 並列 `VecEnv`、デュプリケート対局評価、ONNX Runtime CPU 対応 |

---

<a id="installation"></a>

## 🛠️ インストールプロファイル

用途や実行環境に合わせて軽量な依存関係プロファイルを選択できます：

| プロファイル | インストールコマンド | 追加依存パッケージ | 推奨用途 |
| :--- | :--- | :--- | :--- |
| **コアエンジン（純 CPU）** | `pip install .` | `numpy` のみ | ルールエンジン、LUT、`VecEnv`、`.bkr` 牌譜（PyTorch / CUDA / Arrow 不要） |
| **CPU サーバー / 対戦評価** | `pip install ".[cpu]"` *（エイリアス：`.[server-cpu]`）* | `onnxruntime`、`orjson` | 学習依存なしの純 CPU サーバーデプロイ・対戦テスト |
| **データセットキャッシュ** | `pip install ".[cache]"` | `pyarrow`、`pylance`、`orjson` | `CompactV4` キャッシュ読み込み・Lance 2.2 構築（PyTorch 不要） |
| **CUDA GPU アクセラレーション** | `pip install ".[gpu]"` | `torch`、`cupy-cuda12x` | CUDA MahJax LUT カーネル・GPU 融合 `CompactV4` デコード |
| **オンライン AI アリーナサーバー** | `pip install ".[arena]"` | `fastapi`、`uvicorn`、`websockets`、`httpx`、`orjson` | ヘッドレス AI アリーナサーバー（`BAP1`/JSON/MJAI + SQLite WAL + OpenSkill ラダー） |

```bash
# 1. コア純 CPU エンジン（numpy のみ必須；PyTorch / CUDA / Arrow ゼロ依存）
pip install .

# 2. 純 CPU サーバーデプロイ・対戦テスト（ONNX Runtime CPU + orjson を追加；PyTorch / CUDA / 学習依存なし）
pip install ".[cpu]"          # エイリアス: pip install ".[server-cpu]"

# 3. データセットキャッシュ読み込み & Lance 2.2 構築（pyarrow + pylance + orjson を追加；PyTorch 不要）
pip install ".[cache]"

# 4. CUDA GPU MahJax LUT カーネル & GPU CompactV4 デコード（torch + cupy を追加）
pip install ".[gpu]"

# 5. ヘッドレス・オンライン AI アリーナサーバー（FastAPI + WebSocket BAP1/JSON/MJAI + SQLite WAL + OpenSkill ラダー）
pip install ".[arena]"
bakkai-arena-server --data-dir ./arena_data --port 8765

# または Docker Compose でワンコマンドデプロイ：
docker compose up -d --build
```

---

<a id="features"></a>

## 🚀 主な機能

### 1. 🎲 主要ルールプリセットとフルカスタムルール（`GameRule` / `custom_rule`）

**四人麻雀（`yonma`）**・**三人麻雀（`sanma`）**の代表的なルールプリセットを標準搭載：

| プリセット | 人数 | 持ち点 / 返し点 | 赤ドラ | 主なルール仕様 |
| :--- | :---: | :---: | :---: | :--- |
| `"tenhou"` | 四麻 | 25,000 / 30,000 | 3 | 喰いタン、数え役満、ダブロン、三家和流局、トビ終了、アガリ止め、西入サドンデス |
| `"mleague"` | 四麻 | 25,000 / 30,000 | 3 | `+30/+10/-10/-30` ウマ + `+20` オカ（`+50/+10/-10/-30`）、**切り上げ満貫**、**三倍満上限**、**頭ハネ**、トビなし、アガリ止めなし、西入なし、途中流局なし |
| `"majsoul"` | 四麻 | 25,000 / 30,000 | 3 | ダブル役満、国士無双の暗槓ロン、責任払い（パオ） |
| `"wrc"` / `"ema"` | 四麻 | 30,000 / 30,000 | **0** | 切り上げ満貫、頭ハネ、トビなし、途中流局なし |
| `"sanma_tenhou"` / `"sanma_majsoul"` | 三麻 | 35,000 / 40,000 | 2（`5p`、`5s`） | 108 枚牌山、北抜きドラ |

- `starting_score`、`min_win_score`、`uma`、`honba_unit`、`tenpai_pool`、`aka_man/pin/sou`（`0..=4`）、`kuitan_allowed`、`kiriage_mangan`、`kazoe_yakuman`、`ura_dora_enabled`、`kan_dora_enabled`、`double_ron_allowed`、`tobi_ends_game`、`agari_yame`、`sudden_death`、各種途中流局など、すべてのルール設定を `ba.custom_rule(...)` から個別にカスタマイズ可能です。

---

### 2. ⚡ 純 CPU サーバーデプロイ、脱 MJAI ネイティブプロトコル & `BAP1` バイナリ通信（`bakkai_arena.protocol`）

- **ステートレス対局プロトコル（`ArenaGame` & `bakkai_arena.protocol`）**：`ArenaGame.snapshot()` は厳密に公開情報のみを出力（他家手牌・牌山情報はゼロ）。`ArenaGame.seat_view(seat)` はデフォルトで MJAI 非依存のネイティブビットパック観測（`EventWord32` + `Base-5 [u32; 4]` + `TileSet64` ビットマスク）を提供し、境界層では `MjaiBotAdapter` により既存の Mortal / MJAI ボットも接続可能です（`include_mjai=True`）。
- **ゼロ JSON バイナリ推論プロトコル（`BAP1`）**：`ArenaGame.binary_decision_request(seat)` / `submit_binary(...)` およびゼロコピー `BinaryDecisionView`（`256 B` キャッシュラインアラインヘッダ + `K × 16 B` 赤 5 対応ロスレス候補アクション + `W × 4 B` マスク済み `EventWord32`、`24 B` `BAPA` アクション、`32 B` `BAPR` 受理レシート）により、1 ステップあたりの通信ペイロードを **15.8 倍** 削減（`10.2 KB` → 約 `645 B`）。
- **並列 CPU 対局 & デュプリケート評価（`bakkai_arena.battle`）**：PyTorch / GPU 依存**ゼロ**で `run_cpu_battle` および分散低減の**デュプリケート対局**（`run_duplicate_battle`）を実行可能。`VecEnv` はデフォルトで上流互換の `82`/`60` 次元 RL 行動空間を採用しつつ、離散方策で赤 5 切りスロットを独立させたい場合に `preserve_aka_actions=True`（四麻 `34..36`、三麻 `60..61`）をサポートします。
- **組み込み純 CPU エージェント**：ベースラインエージェント（`FastShantenAgent`、`TsumogiriAgent`、`RandomLegalAgent`、`FirstLegalAgent`）に加え、`OnnxPolicyAgent` / `create_cpu_onnx_session` を標準収録しています。

---

### 3. 🔐 サーバーレス P2P プロトコル & ホスト切断フェイルオーバー（`crates/arena-p2p` & `bakkai_arena.p2p`）

> [!NOTE]
> **実験的機能 / 局後監査方式**：Stage A の置換証明は未実装です。Stage A における牌差し替えに対する牌山完全性は、ライブの Bayer-Groth ZK シャッフル証明ではなく、局終了時の全牌山全単射監査によって検証されます。

- **メンタル麻雀シャッフル + Stage B DLEQ + 局後全単射監査**：Curve25519 素数位数部分群による可換シャッフル（`136`/`108` 枚）に、Stage B でのスロット単位再暗号化の Chaum-Pedersen DLEQ 証明と、局終了時の全牌山全単射検証を組み合わせています。
- **ホスト障害時の対局継続（`4 -> 3 -> 2`）& スプリットブレイン防止**：スロットごとの `(t, K)` Shamir 秘密分散 + Feldman コミットメント、さらに Desmedt-Jajodia ゼロ復号プロアクティブ再分散（`(3, 4) -> (2, 3)`）により、ホストやピアが切断されてもツモ時に必要な 1 スロットだけを厳密に復号。過半数 Ed25519 `QuorumCertificate` によって `2 vs 2` のスプリットブレイン分岐を遮断し、`2 -> 1` の単独残存状態ではローカル AI 練習モードへシームレスに移行します（`p2pIntegrity = "single_survivor_unrated"`）。
- **暗号学的アンチチート**：すべての打牌・副露・和了で `TileSlotProof` を検証（すり替え不正を遮断）、ライブ `EventWord32` ストリーム内の未公開ツモ牌をマスク、局終了時に暗手および全牌山を監査して立会人署名付き `SlashEvidence` を生成します。

---

### 4. 📦 `CompactV4`（`DTB4` + Lance 2.2）データセットキャッシュアーキテクチャ（`crates/arena-cache` & `bakkai_arena.cache`）

- **Rust `DTB4` ストリーミングエクスポーター**（`arena-cache-export` CLI および `ba.cache.export_tenhou_game_dtb4` / `export_records_dtb4`）：MJAI / 天鳳 / Mリーグ牌譜を超高圧縮な `CompactV4` バイナリパケット（`214 B` `HEADER_V4` + `126 B` `STYLE_PRIOR` + `1–2 B` `events-v2` オペコード + 疎ビットパック MahJax 正解ラベル）へ直接変換し、非圧縮テンソル比で **約 45 倍小型化** します。
- **純 NumPy & ゼロコピー PyTorch コーデック（`CompactV4Codec`）**：純 NumPy（`as_torch=False`）またはゼロコピー PyTorch ビュー（`as_torch=True`）で `CompactV4` 行をロスレスにエンコード・デコードします。
- **メモリ上限管理付き Lance 2.2 ストア（`CompactLanceV4Storage`、`write_dtb4_stream_to_lance`）**：既存の `defense-compact-lance-v4` データセットと互換性があり、`"live"`・`"prior"`・`"zero"` の相手スタイルモードおよび GPU デコード向け生バイト取得（`raw_batch`）に対応します。
- **CUDA 融合デコーダー（`decode_compact_v4_cuda`）**：CuPy `RawKernel` + DLPack により、すべての特徴量・ラベルテンソルを GPU VRAM 上に直接復元します。

---

### 5. 🧮 MahJax 5進数ルックアップアルゴリズム & 実験的 GPU サンドボックス（`bakkai_arena.gpu`）

- **厳密 O(1) ルックアップテーブル**：`SHANTEN_LUT`（`17.43 MiB`）、`SUIT_CAP_LUT`（`1.86 MiB`）、`HAND_LUT`（`238 KiB`）を実装。
- **`GpuHandEvaluator`**：ビット厳密な GPU バッチ向聴数計算、34 種打牌後向聴数、待ち牌マスク、受け入れ枚数評価を提供。
- **`GpuMahjaxEnv`**：**実験的な門前（`menzen`）高スループットサンドボックス**（38 行動、チー・ポン・カン副露なし、簡略化門前点数計算 — `IS_OFFICIAL_REFEREE = False`。公式フルルール裁定には `RiichiEnv` / `VecEnv` / `ArenaGame` をご使用ください）。

---

### 6. 🎞️ 独自バイナリ `.bkr`（`BKR1`）牌譜 & ゼロコピー学習サイドカー（`bakkai_arena.bkr` & `bakkai_arena.replay`）

- **`BKR1` バイナリコンテナ（四麻半荘あたり生約 `5.6 KB` / gzip 約 `2.4 KB`）**：完全な物理牌山（`u8[136]` / `u8[108]`）、サイコロ・開門パラメータ、手出し/ツモ切りスロット位置、思考時間差分、カスタム `GameRule` バイナリブロック、局ごとの `CRC32`、ファイル全体の `SHA-256` シールをロスレス保存 — 従来の全フレーム JSONL 比 **約 5,500 倍**、MJAI JSONL 比 **約 9 倍** の小型化を実現。
- **MahJax 着想のビットパックプリミティブ**：Base-5 `[u32; 4]` 配牌キーフレーム（`KyokuKeyframe`、`256 B`）、固定長 `u32` `EventWord32` 命令、ロスレス物理 `MeldPack32`（`u32`）、`DecompPack32[4]` 色分解、`YakuMask64`（`u64`）、`TileSet64`（`u64` 待ち牌 / フリテン安全 / ポン / チー / カン / 枯れ牌ビットマスク）を事前計算します。
- **記録スイッチ & オプションの `384 B` アライン `SidecarFrame`**：`ArenaGame(..., record_bkr=True, record_pass_meta=False, include_sidecar=False)` により、`CallPassMeta` 記録（`record_pass_meta`）およびオプションの 64 バイトアライン末尾 `SidecarFrame`（`384 B/frame`）を切り替え可能。`BkrReplay.extract_sidecar()` や Rayon 並列 `batch_extract_bkr_sidecars(...)` で NumPy（`SIDECAR_DTYPE`）/ PyTorch / CUDA へゼロコピー展開でき、`BkrReplay.export_dtb4(...)` による直接エクスポートにも対応します。
- **外部フォーマット変換ブリッジ**：**MJAI** `.jsonl`/`.jsonl.gz`、**天鳳** `<mjloggm>` XML、**雀魂**（`MjSoulReplay`）とのインポート/エクスポートアダプタをオプションで備えています。

---

<a id="quick-start"></a>

## ⚡ クイックスタート

### 純 CPU デュプリケート対局評価（サーバー / CI）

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
    num_deals=16,           # 16 牌山 × 4 席ローテーション = 席順バイアスなしの 64 半荘
    num_envs=16,
    game_mode="4p-red-half",
    rule=rule,
    agent_names=["Shanten+Riichi", "ShantenDama", "Tsumogiri", "Random"],
)
print(summary.format_table())
```

### `CompactV4`（`DTB4` / Lance 2.2）データセットキャッシュのエクスポート & デコード

```python
import bakkai_arena as ba

# Rust 側で MJAI 牌譜を直接 CompactV4 DTB4 バイナリパケットへ変換（Python / モデルオーバーヘッドゼロ）
dtb4_bytes = ba.cache.export_tenhou_game_dtb4("sample-game-001", mjai_jsonl_text, split="train")

# 純 CPU（NumPy）上でデコード、または Lance 2.2 データセットへストリーム書き込み
codec = ba.cache.CompactV4Codec()
for packet in ba.cache.iter_dtb4_packets(dtb4_bytes):
    headers, var_blobs, ev_blobs = ba.cache.unpack_dtb4_packet_blobs(packet)
    decoded_np = codec.decode(headers, var_blobs, ev_blobs, compact=True, as_torch=False)
```

---

<a id="tests"></a>

## 🧪 審判ルールテスト

```bash
cargo test --workspace --exclude arena-py
```

`crates/arena-lut`、`crates/arena-engine`、`crates/arena-obs`、`crates/arena-rules`、`crates/arena-env` に含まれる Rust 回帰テストスイートにより、四麻/三麻の向聴数・受け入れ・点数計算、リーチ後の送り槓ルール、固定牌山エッジケース、ゼロ JSON V5 観測パリティ、および複数局の不変条件を Python・GPU なしで検証できます。

---

<a id="workspace"></a>

## 🏗️ ワークスペース構成とアーキテクチャ

```mermaid
flowchart TB
    subgraph Rust["Rust Workspace (Edition 2024)"]
        direction LR
        LUT["arena-lut<br/>MahJax Base-5 LUT・ルール"]
        ENG["arena-engine<br/>ゼロ JSON 四麻/三麻コア"]
        OBS["arena-obs<br/>V5 観測・河オーバビュー"]
        JSON["arena-json<br/>有界 JSON・SHA-256"]
        RULES["arena-rules<br/>審判・Teacher・BAP1"]
        REPLAY["arena-replay<br/>BKR1 / MJAI / 天鳳牌譜"]
        CACHE["arena-cache<br/>CompactV4 DTB4 出力"]
        ENV["arena-env<br/>Rayon VecEnv・RolloutPool"]
        P2P["arena-p2p<br/>メンタルシャッフル・耐障害"]
        LUT --> ENG --> OBS --> RULES
        ENG --> REPLAY --> CACHE
        RULES --> ENV
        JSON --> RULES
        LUT --> P2P
    end

    PYO3["arena-py (PyO3 ネイティブ拡張)"]
    Rust --> PYO3

    subgraph Python["Python SDK (bakkai_arena)"]
        direction LR
        SDK["VecEnv / ArenaGame / compat"]
        BATTLE["battle (純 CPU・ONNX)"]
        PROT["protocol (BAP1 / MJAI)"]
        BKR["bkr・replay"]
        PCACHE["cache (Lance 2.2・CUDA)"]
        GPU["gpu (CuPy MahJax LUT)"]
        SERVER["server (FastAPI + OpenSkill)"]
    end

    PYO3 --> Python
```

| クレート / パッケージ | 役割 |
| :--- | :--- |
| [`crates/arena-lut`](crates/arena-lut) | 純 Rust 製 MahJax 5進数 LUT、四麻/三麻の向聴数・受け入れ・待ち・役・符計算、戦術ソルバー、カスタム `GameRule` プリセット。 |
| [`crates/arena-engine`](crates/arena-engine) | インクリメンタル `counts34`/`base5_codes` キャッシュと遅延 MJAI レンダリングを備えたゼロ JSON 四麻/三麻ステートマシン。 |
| [`crates/arena-obs`](crates/arena-obs) | 四麻/三麻 `Observation` エンコーダ、`KawaOverview`、事前計算 ReaderV5 イベント付きゼロ JSON `OnlineV5Tracker`。 |
| [`crates/arena-json`](crates/arena-json) | 厳格な上限付き JSON パーサーおよび正規化 SHA-256 ダイジェスト。 |
| [`crates/arena-rules`](crates/arena-rules) | `reader_teacher` 正解評価器、`MjaiReplay` バリデータ、O(1) LUT メニュー更新、ゼロ JSON バイナリ提出プロトコル。 |
| [`crates/arena-replay`](crates/arena-replay) | MJAI・天鳳 XML/アーカイブ・`BKR1` バイナリ牌譜コンバータ、SHA-256 ハッシュ連鎖 `ReplayJournal`。 |
| [`crates/arena-cache`](crates/arena-cache) | モデル非依存 `CompactV4`（`DTB4`）特徴量・ラベルビルダーおよび `arena-cache-export` ストリーミング CLI。 |
| [`crates/arena-env`](crates/arena-env) | モデル非依存の Rayon `ArenaVecEnv`（V5 バッチ観測・ゼロ JSON 局統計付き）および反事実 `ArenaRolloutPool`。 |
| [`crates/arena-p2p`](crates/arena-p2p) | 純 Rust `#![forbid(unsafe_code)]` メンタル麻雀シャッフル、Shamir/Feldman 閾値フェイルオーバー、`Ed25519` クォーラム卓エンジン。 |
| [`crates/arena-py`](crates/arena-py) | PyO3 ネイティブ拡張モジュール（`bakkai_arena._native`）。 |
| [`python/bakkai_arena`](python/bakkai_arena) | Python SDK（`VecEnv`、`compat`、`battle` 純 CPU ハーネス、`cache` `CompactV4`/Lance/CUDA コーデック、`gpu` CUDA MahJax エンジン、`server` ヘッドレスアリーナ）。 |

---

<a id="license"></a>

## 📄 ライセンスおよびサードパーティ表記

- **Bakkai-Mahjong-Arena** は **GNU Affero General Public License v3.0 or later**（`AGPL-3.0-or-later`）のもとでライセンスされています。詳細は [LICENSE](LICENSE) をご覧ください。
- 麻雀ルールエンジン、LUT アクセラレーション評価器、観測エンコーダ、牌譜パーサーの一部（`crates/arena-lut`、`crates/arena-engine`、`crates/arena-obs`、`crates/arena-replay`）は、**Apache License, Version 2.0** のもとで公開されている **[RiichiEnv](https://github.com/smly/RiichiEnv)**（`riichienv-core` v0.4.11、commit `479c1faeb33d082965eef8198f63261a79c0fce3`）から派生し、大幅に改変されたものです。
- 上流プロジェクトの帰属表示、改変履歴、および Apache-2.0 ライセンス全文については [NOTICE](NOTICE) と [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) をご参照ください（PEP 639 `license-files` により Python wheel に自動同梱され、Docker ランタイムイメージにも含まれます）。

<div align="right">

[⬆ トップへ戻る](#top)

</div>
