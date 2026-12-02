<a id="top"></a>

<div align="center">

# 🀄 Bakkai-Mahjong-Arena

**高速、模型无关的日本立直麻将规则引擎、MahJax 5 进制查表算法（LUT）、多格式牌谱工具链、`CompactV4`（`DTB4` / Lance 2.2）数据集缓存管线、纯 CPU 服务端对战评估框架与 CUDA GPU 加速引擎**

*以独立 Rust Workspace + Python SDK（`bakkai_arena`）形式打包分发*

<br />

<!-- 仓库状态徽章 -->
[![GitHub Stars](https://img.shields.io/github/stars/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=github&color=f59e0b)](https://github.com/sdbds/Bakkai-Mahjong-Arena/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=github&color=3b82f6)](https://github.com/sdbds/Bakkai-Mahjong-Arena/network/members)
[![GitHub Issues](https://img.shields.io/github/issues/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=github&color=ef4444)](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues)
[![Last Commit](https://img.shields.io/github/last-commit/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=git&color=10b981)](https://github.com/sdbds/Bakkai-Mahjong-Arena/commits/main)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-2563eb?style=flat-square&logo=gnu&logoColor=white)](LICENSE)

<!-- 技术栈徽章 -->
![Rust](https://img.shields.io/badge/Rust-1.92%2B%20%28Edition%202024%29-DEA584?style=flat-square&logo=rust&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Ready-005CED?style=flat-square&logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Arena%20Server-009688?style=flat-square&logo=fastapi&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.x%20Optional-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![Model-Agnostic](https://img.shields.io/badge/Design-Model--Agnostic-8B5CF6?style=flat-square)

<br />

<!-- 快捷按钮 -->
[![Quick Start](https://img.shields.io/badge/Quick_Start-059669?style=for-the-badge&logo=python&logoColor=white)](#quick-start)
[![Docker Deploy](https://img.shields.io/badge/Docker_Deploy-2496ED?style=for-the-badge&logo=docker&logoColor=white)](#installation)
[![Report Bug](https://img.shields.io/badge/Report_Bug-DC2626?style=for-the-badge&logo=github&logoColor=white)](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues/new)
[![Pull Requests](https://img.shields.io/badge/Pull_Requests-7C3AED?style=for-the-badge&logo=git&logoColor=white)](https://github.com/sdbds/Bakkai-Mahjong-Arena/pulls)

<br />

<!-- 语言切换 -->
🌐 [English](README.md) · **简体中文** · [日本語](README.ja.md) · [한국어](README.ko.md)

<br />

<!-- 目录导航 -->
[核心指标](#highlights) · [安装配置](#installation) · [功能特性](#features) · [快速上手](#quick-start) · [裁判规则测试](#tests) · [架构与目录](#workspace) · [许可证与声明](#license)

</div>

---

> [!IMPORTANT]
> **纯粹的模型无关架构**：本仓库**不包含任何**神经网络模型定义、损失函数或训练循环代码。所有观测编码、牌谱工具以及 `CompactV4` 数据集缓存编解码器均严格保持模型无关。

<a id="highlights"></a>

## ✨ 核心指标一览

| 子系统 | 关键格式 / 指标 | 工程优势 |
| :--- | :--- | :--- |
| **⚡ `BAP1` 二进制通信协议** | 单步约 `645 B`（`256 B` 缓存行对齐头） | 较 `10.2 KB` JSON 载荷缩小 **15.8 倍**；零 JSON 原生推理 |
| **🎞️ `.bkr`（`BKR1`）牌谱容器** | 四麻半庄原始约 `5.6 KB` / gzip 约 `2.4 KB` | 较传统全帧 JSONL 缩小 **约 5,500 倍**，较 MJAI JSONL 缩小 **约 9 倍** |
| **📦 `CompactV4`（`DTB4`）缓存** | `214 B` 帧头 + `126 B` 风格先验 + `1–2 B` 操作码 | 较未压缩张量缩小 **约 45 倍**；支持 Lance 2.2 与 CUDA 融合解码 |
| **🧮 MahJax 5 进制查表（LUT）** | `17.43 MiB` 向听表 · `1.86 MiB` 上限表 · `238 KiB` 手牌表 | 逐位精确 **O(1)** 四麻/三麻向听数、进张、听牌面与 GPU 批量计算 |
| **🖥️ 纯 CPU 对战评估框架** | 零 PyTorch / CUDA / Arrow 依赖 | Rayon 并行 `VecEnv`、复式发牌评估与 ONNX Runtime CPU 推理 |

---

<a id="installation"></a>

## 🛠️ 安装配置

按实际运行环境选择最轻量的依赖配置：

| 配置档 | 安装命令 | 新增依赖 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **核心引擎（纯 CPU）** | `pip install .` | 仅 `numpy` | 核心规则引擎、LUT、`VecEnv`、`.bkr` 牌谱（零 PyTorch / CUDA / Arrow） |
| **CPU 服务端 / 对战** | `pip install ".[cpu]"` *（别名 `.[server-cpu]`）* | `onnxruntime`、`orjson` | 纯 CPU 服务器部署与对战评测（无需任何训练或 GPU 依赖） |
| **数据集缓存** | `pip install ".[cache]"` | `pyarrow`、`pylance`、`orjson` | 读取 `CompactV4` 缓存与构建 Lance 2.2 数据集（无需 PyTorch） |
| **CUDA GPU 加速** | `pip install ".[gpu]"` | `torch`、`cupy-cuda12x` | CUDA MahJax LUT 核函数与 GPU 融合 `CompactV4` 解码 |
| **在线 AI 竞技场服务端** | `pip install ".[arena]"` | `fastapi`、`uvicorn`、`websockets`、`httpx`、`orjson` | 无头在线 AI 竞技场服务（`BAP1`/JSON/MJAI + SQLite WAL + OpenSkill 天梯） |

```bash
# 1. 核心纯 CPU 引擎（仅依赖 numpy；零 PyTorch / CUDA / Arrow）
pip install .

# 2. 纯 CPU 服务端部署与对战评测（增加 ONNX Runtime CPU + orjson；无 PyTorch / CUDA / 训练依赖）
pip install ".[cpu]"          # 别名：pip install ".[server-cpu]"

# 3. 数据集缓存读取与 Lance 2.2 构建（增加 pyarrow + pylance + orjson；无需 PyTorch）
pip install ".[cache]"

# 4. CUDA GPU MahJax LUT 核函数与 GPU CompactV4 解码（增加 torch + cupy）
pip install ".[gpu]"

# 5. 无头在线 AI 竞技场服务端（FastAPI + WebSocket BAP1/JSON/MJAI + SQLite WAL + OpenSkill 天梯）
pip install ".[arena]"
bakkai-arena-server --data-dir ./arena_data --port 8765

# 或使用 Docker Compose 一键部署：
docker compose up -d --build
```

---

<a id="features"></a>

## 🚀 功能特性

### 1. 🎲 常见规则预设与全参数自定义规则（`GameRule` / `custom_rule`）

内置**四人麻将（`yonma`）**与**三人麻将（`sanma`）**主流赛制预设：

| 预设名称 | 人数 | 起始 / 返点 | 赤宝牌 | 主要规则特性 |
| :--- | :---: | :---: | :---: | :--- |
| `"tenhou"` | 四麻 | 25k / 30k | 3 | 喰断、累计役满、双响、三家和流局、击飞、和了终局（一位和了结束）、西入加赛 |
| `"mleague"` | 四麻 | 25k / 30k | 3 | `+30/+10/-10/-30` 顺位马 + `+20` 头名赏（`+50/+10/-10/-30`）、**切上满贯**、**三倍满封顶**、**头跳（截和）**、无击飞、无和了终局、无西入、无途中流局 |
| `"majsoul"` | 四麻 | 25k / 30k | 3 | 双倍役满、国士无双抢暗杠、仅包牌责任制（包牌） |
| `"wrc"` / `"ema"` | 四麻 | 30k / 30k | **0** | 切上满贯、头跳、无击飞、无途中流局 |
| `"sanma_tenhou"` / `"sanma_majsoul"` | 三麻 | 35k / 40k | 2（`5p`、`5s`） | 108 张牌山、拔北宝牌 |

- 所有规则开关（`starting_score`、`min_win_score`、`uma`、`honba_unit`、`tenpai_pool`、`aka_man/pin/sou` `0..=4`、`kuitan_allowed`、`kiriage_mangan`、`kazoe_yakuman`、`ura_dora_enabled`、`kan_dora_enabled`、`double_ron_allowed`、`tobi_ends_game`、`agari_yame`、`sudden_death` 以及各类途中流局）均可通过 `ba.custom_rule(...)` 单独精细定制。

---

### 2. ⚡ 纯 CPU 服务端部署、去 MJAI 原生协议与 `BAP1` 二进制线路（`bakkai_arena.protocol`）

- **无状态对局协议（`ArenaGame` & `bakkai_arena.protocol`）**：`ArenaGame.snapshot()` 严格仅暴露公开场面信息（零暗牌与未翻牌山泄漏）；`ArenaGame.seat_view(seat)` 默认输出无 MJAI 依赖的原生位压缩观测（`EventWord32` + `Base-5 [u32; 4]` + `TileSet64` 位掩码）；同时提供 `MjaiBotAdapter` 在边界层兼容传统 Mortal / MJAI 机器人（`include_mjai=True`）。
- **零 JSON 二进制推理协议（`BAP1`）**：通过 `ArenaGame.binary_decision_request(seat)` / `submit_binary(...)` 及零拷贝 `BinaryDecisionView`（`256 B` 缓存行对齐帧头 + `K × 16 B` 无损赤五感知候选动作 + `W × 4 B` 掩码后 `EventWord32`、`24 B` `BAPA` 动作包、`32 B` `BAPR` 回执包），单步通信载荷压缩 **15.8 倍**（约 `645 B` 对比 `10.2 KB`）。
- **并行 CPU 对战与复式发牌评测（`bakkai_arena.battle`）**：提供 `run_cpu_battle` 与降方差**复式发牌**轮换赛（`run_duplicate_battle`），完全**零** PyTorch 或 GPU 依赖。`VecEnv` 默认采用兼容上游的 `82`/`60` 维强化学习动作空间，并在离散策略需要独立赤五切牌槽位时提供 `preserve_aka_actions=True`（四麻 `34..36`，三麻 `60..61`）。
- **内置纯 CPU 基线智能体**：内置 `FastShantenAgent`、`TsumogiriAgent`、`RandomLegalAgent`、`FirstLegalAgent`，并支持 `OnnxPolicyAgent` / `create_cpu_onnx_session`。

---

### 3. 🔐 无中心 P2P 协议与房主掉线容灾（`crates/arena-p2p` & `bakkai_arena.p2p`）

> [!NOTE]
> **实验性功能 / 局后审计模式**：Stage A 置换证明尚未实现；针对 Stage A 换牌攻击的牌山完整性目前在局末通过全牌山双射审计验证，而非实时 Bayer-Groth 零知识洗牌证明。

- **心理麻将洗牌 + Stage B DLEQ + 局后双射审计**：基于 Curve25519 素数阶子群的可交换洗牌（`136`/`108` 张牌），在 Stage B 逐槽重加密中附带 Chaum-Pedersen DLEQ 证明，并在局末执行全牌山双射完整性验证。
- **房主崩溃续局（`4 -> 3 -> 2`）与脑裂防护**：基于逐槽 `(t, K)` Shamir 秘密共享 + Feldman 承诺，配合 Desmedt-Jajodia 零解密主动重分享（`(3, 4) -> (2, 3)`），在房主或对端掉线时每次摸牌严格仅解锁所需的单个牌槽；基于多数派 Ed25519 `QuorumCertificate` 阻止 `2 vs 2` 脑裂分叉；`2 -> 1` 单存活者孤岛无缝降级为本地 AI 练习模式（`p2pIntegrity = "single_survivor_unrated"`）。
- **密码学反作弊**：在每次切牌/副露/和牌时校验 `TileSlotProof`（杜绝偷换牌作弊），在实时 `EventWord32` 事件流中掩码未揭示摸牌，并在局末执行暗手与全牌山审计，生成带见证人签名的 `SlashEvidence`。

---

### 4. 📦 `CompactV4`（`DTB4` + Lance 2.2）数据集缓存架构（`crates/arena-cache` & `bakkai_arena.cache`）

- **Rust `DTB4` 流式导出器**（`arena-cache-export` CLI 及 `ba.cache.export_tenhou_game_dtb4` / `export_records_dtb4`）：直接将 MJAI / 天凤 / M-League 牌谱转换为极致紧凑的 `CompactV4` 二进制包（`214 B` `HEADER_V4` + `126 B` `STYLE_PRIOR` + `1–2 B` `events-v2` 操作码 + 稀疏位压缩 MahJax 真值标签），体积较未压缩张量缩小 **约 45 倍**。
- **纯 NumPy 与零拷贝 PyTorch 编解码器（`CompactV4Codec`）**：支持纯 NumPy（`as_torch=False`）或零拷贝 PyTorch 视图（`as_torch=True`）无损编解码 `CompactV4` 数据行。
- **内存上限可控的 Lance 2.2 存储（`CompactLanceV4Storage`、`write_dtb4_stream_to_lance`）**：兼容既有 `defense-compact-lance-v4` 数据集；支持 `"live"`、`"prior"` 与 `"zero"` 三种对手风格模式，并支持直接拉取原始字节批次（`raw_batch`）供 GPU 解码。
- **CUDA 融合解码器（`decode_compact_v4_cuda`）**：通过 CuPy `RawKernel` + DLPack 直接在 GPU 显存中重建全部特征与标签张量。

---

### 5. 🧮 MahJax 5 进制查表算法与实验性 GPU 沙盒（`bakkai_arena.gpu`）

- **精确 O(1) 查找表**：内置 `SHANTEN_LUT`（`17.43 MiB`）、`SUIT_CAP_LUT`（`1.86 MiB`）与 `HAND_LUT`（`238 KiB`）。
- **`GpuHandEvaluator`**：逐位精确的 GPU 批量向听数、34 路切牌向听数、听牌掩码与进张数（Ukeire）评估器。
- **`GpuMahjaxEnv`**：**实验性门前清（`menzen`）高吞吐沙盒**（38 个动作，不含吃/碰/杠副露，采用简化门清计分——`IS_OFFICIAL_REFEREE = False`；正式全规则裁决请使用 `RiichiEnv` / `VecEnv` / `ArenaGame`）。

---

### 6. 🎞️ 自研二进制 `.bkr`（`BKR1`）牌谱与零拷贝训练侧车（`bakkai_arena.bkr` & `bakkai_arena.replay`）

- **`BKR1` 二进制容器（四麻半庄原始约 `5.6 KB` / gzip 约 `2.4 KB`）**：无损保留完整物理牌山（`u8[136]` / `u8[108]`）、骰子与开门参数、手切/摸切槽位索引、思考耗时增量、自定义 `GameRule` 二进制块、逐局 `CRC32` 与整文件 `SHA-256` 封签——较传统全帧 JSONL 缩小 **约 5,500 倍**，较 MJAI JSONL 缩小 **约 9 倍**。
- **受 MahJax 启发的位压缩原语**：预计算 Base-5 `[u32; 4]` 配牌关键帧（`KyokuKeyframe`，`256 B`）、定长 `u32` `EventWord32` 指令、无损物理 `MeldPack32`（`u32`）、`DecompPack32[4]` 花色拆解、`YakuMask64`（`u64`）与 `TileSet64`（`u64` 听牌 / 振听安全 / 碰 / 吃 / 杠 / 绝张位掩码）。
- **录制开关与可选 `384 B` 对齐 `SidecarFrame`**：`ArenaGame(..., record_bkr=True, record_pass_meta=False, include_sidecar=False)` 支持按需录制 `CallPassMeta`（`record_pass_meta`）以及可选的 64 字节对齐尾部侧车段 `SidecarFrame`（`384 B/帧`），可通过 `BkrReplay.extract_sidecar()` 或 Rayon 并行 `batch_extract_bkr_sidecars(...)` 零拷贝映射至 NumPy（`SIDECAR_DTYPE`）/ PyTorch / CUDA，亦支持 `BkrReplay.export_dtb4(...)` 直接导出。
- **外部格式桥接**：可选导入/导出适配 **MJAI** `.jsonl`/`.jsonl.gz`、**天凤** `<mjloggm>` XML 及 **雀魂**（`MjSoulReplay`）。

---

<a id="quick-start"></a>

## ⚡ 快速上手

### 纯 CPU 复式发牌对战评测（服务端 / CI）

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
    num_deals=16,           # 16 副牌山 × 4 席位轮换 = 64 场无座位偏差对局
    num_envs=16,
    game_mode="4p-red-half",
    rule=rule,
    agent_names=["Shanten+Riichi", "ShantenDama", "Tsumogiri", "Random"],
)
print(summary.format_table())
```

### `CompactV4`（`DTB4` / Lance 2.2）数据集缓存导出与解码

```python
import bakkai_arena as ba

# 在 Rust 中直接将 MJAI 牌谱导出为 CompactV4 DTB4 二进制包（零 Python / 模型开销）
dtb4_bytes = ba.cache.export_tenhou_game_dtb4("sample-game-001", mjai_jsonl_text, split="train")

# 在纯 CPU（NumPy）上解码，或流式写入 Lance 2.2 数据集
codec = ba.cache.CompactV4Codec()
for packet in ba.cache.iter_dtb4_packets(dtb4_bytes):
    headers, var_blobs, ev_blobs = ba.cache.unpack_dtb4_packet_blobs(packet)
    decoded_np = codec.decode(headers, var_blobs, ev_blobs, compact=True, as_torch=False)
```

---

<a id="tests"></a>

## 🧪 裁判规则测试

```bash
cargo test --workspace --exclude arena-py
```

`crates/arena-lut`、`crates/arena-engine`、`crates/arena-obs`、`crates/arena-rules` 与 `crates/arena-env` 中的 Rust 回归测试套件可独立验证四麻/三麻向听数、进张与计分、立直后暗杠（送り槓）规则、固定牌山边界用例、零 JSON V5 观测一致性及多局不变量，无需 Python 或 GPU 环境。

---

<a id="workspace"></a>

## 🏗️ 工作空间架构与目录

```mermaid
flowchart TB
    subgraph Rust["Rust Workspace (Edition 2024)"]
        direction LR
        LUT["arena-lut<br/>MahJax Base-5 LUT 与规则"]
        ENG["arena-engine<br/>零 JSON 四麻/三麻状态机"]
        OBS["arena-obs<br/>V5 观测与牌河概览"]
        JSON["arena-json<br/>有界 JSON 与 SHA-256"]
        RULES["arena-rules<br/>裁判、Teacher 与 BAP1"]
        REPLAY["arena-replay<br/>BKR1 / MJAI / 天凤牌谱"]
        CACHE["arena-cache<br/>CompactV4 DTB4 导出器"]
        ENV["arena-env<br/>Rayon VecEnv 与 RolloutPool"]
        P2P["arena-p2p<br/>心理洗牌与容灾引擎"]
        LUT --> ENG --> OBS --> RULES
        ENG --> REPLAY --> CACHE
        RULES --> ENV
        JSON --> RULES
        LUT --> P2P
    end

    PYO3["arena-py (PyO3 原生扩展)"]
    Rust --> PYO3

    subgraph Python["Python SDK (bakkai_arena)"]
        direction LR
        SDK["VecEnv / ArenaGame / compat"]
        BATTLE["battle (纯 CPU 与 ONNX)"]
        PROT["protocol (BAP1 / MJAI)"]
        BKR["bkr 与 replay"]
        PCACHE["cache (Lance 2.2 与 CUDA)"]
        GPU["gpu (CuPy MahJax LUT)"]
        SERVER["server (FastAPI + OpenSkill)"]
    end

    PYO3 --> Python
```

| Crate / 模块路径 | 职责说明 |
| :--- | :--- |
| [`crates/arena-lut`](crates/arena-lut) | 纯 Rust MahJax 5 进制 LUT、四麻/三麻向听数/进张/听牌/役种/符数计分、战术求解器及自定义 `GameRule` 预设。 |
| [`crates/arena-engine`](crates/arena-engine) | 零 JSON 四麻/三麻麻将状态机，内置增量 `counts34`/`base5_codes` 缓存与惰性 MJAI 渲染。 |
| [`crates/arena-obs`](crates/arena-obs) | 四麻/三麻 `Observation` 编码器、`KawaOverview` 及零 JSON `OnlineV5Tracker`（含预计算 ReaderV5 事件）。 |
| [`crates/arena-json`](crates/arena-json) | 严格有界 JSON 解析器与规范化 SHA-256 摘要计算。 |
| [`crates/arena-rules`](crates/arena-rules) | `reader_teacher` 真值评估器、`MjaiReplay` 校验器、O(1) LUT 菜单刷新与零 JSON 二进制动作提交协议。 |
| [`crates/arena-replay`](crates/arena-replay) | MJAI、天凤 XML/归档、`BKR1` 二进制牌谱转换器，以及 SHA-256 哈希链 `ReplayJournal`。 |
| [`crates/arena-cache`](crates/arena-cache) | 模型无关 `CompactV4`（`DTB4`）特征/标签构建器与 `arena-cache-export` 流式命令行工具。 |
| [`crates/arena-env`](crates/arena-env) | 模型无关 Rayon 并行 `ArenaVecEnv`（支持 V5 批量观测与零 JSON 局统计）及反事实分支 `ArenaRolloutPool`。 |
| [`crates/arena-p2p`](crates/arena-p2p) | 纯 Rust `#![forbid(unsafe_code)]` 心理麻将洗牌、Shamir/Feldman 门限容灾与 `Ed25519` 法定人数牌桌引擎。 |
| [`crates/arena-py`](crates/arena-py) | PyO3 原生 Python 扩展模块（`bakkai_arena._native`）。 |
| [`python/bakkai_arena`](python/bakkai_arena) | Python SDK（`VecEnv`、`compat`、`battle` 纯 CPU 评测框架、`cache` `CompactV4`/Lance/CUDA 编解码、`gpu` CUDA MahJax 引擎、`server` 无头竞技场）。 |

---

<a id="license"></a>

## 📄 许可证与第三方声明

- **Bakkai-Mahjong-Arena** 基于 **GNU Affero General Public License v3.0 or later**（`AGPL-3.0-or-later`）开源许可发布；详见 [LICENSE](LICENSE)。
- 麻将规则引擎、LUT 加速评估器、观测编码器及牌谱解析器的部分实现（`crates/arena-lut`、`crates/arena-engine`、`crates/arena-obs`、`crates/arena-replay`）衍生并大幅修改自 **[RiichiEnv](https://github.com/smly/RiichiEnv)**（`riichienv-core` v0.4.11，commit `479c1faeb33d082965eef8198f63261a79c0fce3`），其上游采用 **Apache License, Version 2.0** 许可。
- 上游归属声明、修改记录及完整 Apache-2.0 许可全文请参阅 [NOTICE](NOTICE) 与 [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)（已通过 PEP 639 `license-files` 自动打包至 Python wheel 并包含在 Docker 运行时镜像中）。

<div align="right">

[⬆ 返回顶部](#top)

</div>
