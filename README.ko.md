<a id="top"></a>

<div align="center">

# 🀄 Bakkai-Mahjong-Arena

**초고속 모델 독립적(Model-Agnostic) 일본 리치 마작 규칙 엔진, MahJax 5진수 룩업 테이블(LUT), 멀티 포맷 패보 툴킷, `CompactV4`(`DTB4` / Lance 2.2) 데이터셋 캐시 파이프라인, 순수 CPU 서버 대국 평가 하네스 및 CUDA GPU 가속 엔진**

*독립형 Rust 워크스페이스 + Python SDK(`bakkai_arena`)로 패키징*

<br />

<!-- 저장소 상태 배지 -->
[![GitHub Stars](https://img.shields.io/github/stars/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=github&color=f59e0b)](https://github.com/sdbds/Bakkai-Mahjong-Arena/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=github&color=3b82f6)](https://github.com/sdbds/Bakkai-Mahjong-Arena/network/members)
[![GitHub Issues](https://img.shields.io/github/issues/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=github&color=ef4444)](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues)
[![Last Commit](https://img.shields.io/github/last-commit/sdbds/Bakkai-Mahjong-Arena?style=flat-square&logo=git&color=10b981)](https://github.com/sdbds/Bakkai-Mahjong-Arena/commits/main)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-2563eb?style=flat-square&logo=gnu&logoColor=white)](LICENSE)

<!-- 기술 스택 배지 -->
![Rust](https://img.shields.io/badge/Rust-1.92%2B%20%28Edition%202024%29-DEA584?style=flat-square&logo=rust&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Ready-005CED?style=flat-square&logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Arena%20Server-009688?style=flat-square&logo=fastapi&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.x%20Optional-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![Model-Agnostic](https://img.shields.io/badge/Design-Model--Agnostic-8B5CF6?style=flat-square)

<br />

<!-- 빠른 실행 버튼 -->
[![Quick Start](https://img.shields.io/badge/Quick_Start-059669?style=for-the-badge&logo=python&logoColor=white)](#quick-start)
[![Docker Deploy](https://img.shields.io/badge/Docker_Deploy-2496ED?style=for-the-badge&logo=docker&logoColor=white)](#installation)
[![Report Bug](https://img.shields.io/badge/Report_Bug-DC2626?style=for-the-badge&logo=github&logoColor=white)](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues/new)
[![Pull Requests](https://img.shields.io/badge/Pull_Requests-7C3AED?style=for-the-badge&logo=git&logoColor=white)](https://github.com/sdbds/Bakkai-Mahjong-Arena/pulls)

<br />

<!-- 언어 전환 -->
🌐 [English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · **한국어**

<br />

<!-- 섹션 바로가기 -->
[핵심 지표](#highlights) · [설치 프로필](#installation) · [주요 기능](#features) · [빠른 시작](#quick-start) · [심판 규칙 테스트](#tests) · [아키텍처](#workspace) · [라이선스](#license)

</div>

---

> [!IMPORTANT]
> **순수 모델 독립적(Model-Agnostic) 아키텍처**: 신경망 모델 정의, 손실 함수, 학습 루프를 **전혀 포함하지 않습니다**. 모든 관측 인코딩, 패보 도구, 그리고 `CompactV4` 데이터셋 캐시 코덱은 엄격하게 모델 독립적으로 설계되었습니다.

<a id="highlights"></a>

## ✨ 한눈에 보는 핵심 지표

| 서브시스템 | 핵심 포맷 / 지표 | 엔지니어링 강점 |
| :--- | :--- | :--- |
| **⚡ `BAP1` 바이너리 통신 프로토콜** | 스텝당 약 `645 B`(`256 B` 정렬 헤더) | `10.2 KB` JSON 페이로드 대비 **15.8배 경량화**; 제로 JSON 네이티브 추론 |
| **🎞️ `.bkr`(`BKR1`) 패보 컨테이너** | 4인 반장당 원본 약 `5.6 KB` / gzip 약 `2.4 KB` | 기존 풀 프레임 JSONL 대비 **약 5,500배**, MJAI JSONL 대비 **약 9배** 절감 |
| **📦 `CompactV4`(`DTB4`) 캐시** | `214 B` 헤더 + `126 B` 사전 분포 + `1–2 B` 옵코드 | 비압축 텐서 대비 **약 45배 압축**; Lance 2.2 및 CUDA 퓨전 디코딩 지원 |
| **🧮 MahJax 5진수 LUT** | `17.43 MiB` 샹텐표 · `1.86 MiB` 상한표 · `238 KiB` 손패표 | 비트 단위 정확한 **O(1)** 4인/3인 샹텐수, 유효패, 대기패 및 GPU 배치 평가 |
| **🖥️ 순수 CPU 대국 평가 하네스** | PyTorch / CUDA / Arrow 의존성 제로 | Rayon 병렬 `VecEnv`, 듀플리케이트 대국 평가 및 ONNX Runtime CPU 지원 |

---

<a id="installation"></a>

## 🛠️ 설치 프로필

실행 환경에 맞는 경량 의존성 프로필을 선택하세요:

| 프로필 | 설치 명령어 | 추가 의존성 | 추천 용도 |
| :--- | :--- | :--- | :--- |
| **코어 엔진(순수 CPU)** | `pip install .` | `numpy`만 필요 | 핵심 규칙 엔진, LUT, `VecEnv`, `.bkr` 패보(PyTorch / CUDA / Arrow 불필요) |
| **CPU 서버 / 대국 평가** | `pip install ".[cpu]"` *(별칭: `.[server-cpu]`)* | `onnxruntime`, `orjson` | 학습 의존성 없는 순수 CPU 서버 배포 및 매치 테스트 |
| **데이터셋 캐시** | `pip install ".[cache]"` | `pyarrow`, `pylance`, `orjson` | `CompactV4` 캐시 읽기 및 Lance 2.2 데이터셋 구축(PyTorch 불필요) |
| **CUDA GPU 가속** | `pip install ".[gpu]"` | `torch`, `cupy-cuda12x` | CUDA MahJax LUT 커널 및 GPU 퓨전 `CompactV4` 디코딩 |
| **온라인 AI 아레나 서버** | `pip install ".[arena]"` | `fastapi`, `uvicorn`, `websockets`, `httpx`, `orjson` | 헤드리스 AI 아레나 서버(`BAP1`/JSON/MJAI + SQLite WAL + OpenSkill 래더) |

```bash
# 1. 코어 순수 CPU 엔진 (numpy만 필요; PyTorch / CUDA / Arrow 의존성 없음)
pip install .

# 2. 순수 CPU 서버 배포 및 대국 테스트 (ONNX Runtime CPU + orjson 추가; PyTorch / CUDA / 학습 의존성 없음)
pip install ".[cpu]"          # 별칭: pip install ".[server-cpu]"

# 3. 데이터셋 캐시 읽기 및 Lance 2.2 구축 (pyarrow + pylance + orjson 추가; PyTorch 불필요)
pip install ".[cache]"

# 4. CUDA GPU MahJax LUT 커널 및 GPU CompactV4 디코딩 (torch + cupy 추가)
pip install ".[gpu]"

# 5. 헤드리스 온라인 AI 아레나 서버 (FastAPI + WebSocket BAP1/JSON/MJAI + SQLite WAL + OpenSkill 래더)
pip install ".[arena]"
bakkai-arena-server --data-dir ./arena_data --port 8765

# 또는 Docker Compose 원커맨드 배포:
docker compose up -d --build
```

---

<a id="features"></a>

## 🚀 주요 기능

### 1. 🎲 주요 규칙 프리셋 및 전체 커스텀 규칙(`GameRule` / `custom_rule`)

**4인 마작(`yonma`)**과 **3인 마작(`sanma`)**의 표준 규칙 프리셋을 기본 제공합니다:

| 프리셋 | 인원 | 시작 / 반환점 | 적도라 | 주요 규칙 특징 |
| :--- | :---: | :---: | :---: | :--- |
| `"tenhou"` | 4인 | 25k / 30k | 3 | 쿠이탕, 헤아림 역만, 더블 론, 삼가화 유국, 토비, 아가리야메, 서입 서든데스 |
| `"mleague"` | 4인 | 25k / 30k | 3 | `+30/+10/-10/-30` 우마 + `+20` 오카(`+50/+10/-10/-30`), **키리아게 만관**, **삼배만 상한**, **아타마하네(선착순 론)**, 토비 없음, 아가리야메 없음, 서입 연장 없음, 도중 유국 없음 |
| `"majsoul"` | 4인 | 25k / 30k | 3 | 더블 역만, 국사무쌍 안깡 론, 파오(책임지불) |
| `"wrc"` / `"ema"` | 4인 | 30k / 30k | **0** | 키리아게 만관, 아타마하네, 토비 없음, 도중 유국 없음 |
| `"sanma_tenhou"` / `"sanma_majsoul"` | 3인 | 35k / 40k | 2(`5p`, `5s`) | 108장 패산, 키타(북 빼기 도라) |

- 모든 세부 규칙 옵션(`starting_score`, `min_win_score`, `uma`, `honba_unit`, `tenpai_pool`, `aka_man/pin/sou` `0..=4`, `kuitan_allowed`, `kiriage_mangan`, `kazoe_yakuman`, `ura_dora_enabled`, `kan_dora_enabled`, `double_ron_allowed`, `tobi_ends_game`, `agari_yame`, `sudden_death`, 각종 도중 유국)을 `ba.custom_rule(...)`로 개별 커스터마이징할 수 있습니다.

---

### 2. ⚡ 순수 CPU 서버 배포, 탈-MJAI 네이티브 프로토콜 & `BAP1` 바이너리 와이어(`bakkai_arena.protocol`)

- **무상태(Stateless) 대국 프로토콜(`ArenaGame` & `bakkai_arena.protocol`)**: `ArenaGame.snapshot()`은 엄격하게 공개 정보만 노출(비공개 손패 및 패산 노출 제로)하며, `ArenaGame.seat_view(seat)`는 기본적으로 MJAI 의존성이 없는 네이티브 비트 패킹 관측(`EventWord32` + `Base-5 [u32; 4]` + `TileSet64` 비트마스크)을 제공합니다. 경계 계층에서는 `MjaiBotAdapter`를 통해 기존 Mortal/MJAI 봇도 연결할 수 있습니다(`include_mjai=True`).
- **제로 JSON 바이너리 추론 와이어(`BAP1`)**: `ArenaGame.binary_decision_request(seat)` / `submit_binary(...)` 및 제로 카피 `BinaryDecisionView`(`256 B` 캐시 라인 정렬 헤더 + `K × 16 B` 무손실 적5 인식 후보 액션 + `W × 4 B` 마스킹된 `EventWord32`, `24 B` `BAPA` 액션, `32 B` `BAPR` 영수증)로 스텝당 페이로드를 **15.8배** 축소(`10.2 KB` → 약 `645 B`)합니다.
- **병렬 CPU 대국 및 듀플리케이트 평가(`bakkai_arena.battle`)**: PyTorch나 GPU 의존성 **없이** `run_cpu_battle`과 분산 저감 **듀플리케이트 대국**(`run_duplicate_battle`)을 실행합니다. `VecEnv`는 기본적으로 업스트림 호환 `82`/`60`차원 RL 액션 인코딩을 사용하며, 이산 정책에서 독립적인 적5 버림패 슬롯이 필요할 경우 `preserve_aka_actions=True`(4인 `34..36`, 3인 `60..61`)를 지원합니다.
- **내장 순수 CPU 에이전트**: 베이스라인 에이전트(`FastShantenAgent`, `TsumogiriAgent`, `RandomLegalAgent`, `FirstLegalAgent`)와 `OnnxPolicyAgent` / `create_cpu_onnx_session`을 함께 제공합니다.

---

### 3. 🔐 서버리스 P2P 프로토콜 및 호스트 연결 끊김 장애 조치(`crates/arena-p2p` & `bakkai_arena.p2p`)

> [!NOTE]
> **실험적 기능 / 국 종료 후 감사(Post-Kyoku Audited) 방식**: Stage A 순열 증명은 아직 구현되지 않았습니다. Stage A 패 치환 공격에 대한 패산 무결성은 실시간 Bayer-Groth 영지식 셔플 증명 대신 국 종료 시 전체 패산 일대일 대응(bijection) 감사로 검증됩니다.

- **멘탈 마작 셔플 + Stage B DLEQ + 국 종료 후 일대일 대응 감사**: Curve25519 소수 위수 부분군 기반 가환 셔플(`136`/`108`장)에 Stage B 슬롯별 재암호화 Chaum-Pedersen DLEQ 증명 및 국 종료 시 전체 패산 일대일 대응 검증을 결합합니다.
- **호스트 장애 시 대국 지속(`4 -> 3 -> 2`) 및 스플릿 브레인 방지**: 슬롯별 `(t, K)` Shamir 비밀 분산 + Feldman 커밋먼트와 Desmedt-Jajodia 무복호화 능동 재분산(`(3, 4) -> (2, 3)`)을 통해 호스트나 피어가 이탈해도 쯔모 시 필요한 단 1개의 슬롯만 엄격하게 복호화합니다. 과반수 Ed25519 `QuorumCertificate`로 `2 vs 2` 스플릿 브레인 분기를 차단하며, `2 -> 1` 단독 생존 시 로컬 AI 연습 모드로 매끄럽게 전환합니다(`p2pIntegrity = "single_survivor_unrated"`).
- **암호학적 안티치트**: 모든 타패/후로/화료 시 `TileSlotProof`를 검증하여 패 바꿔치기 부정행위를 차단하고, 실시간 `EventWord32` 스트림에서 미공개 쯔모패를 마스킹하며, 국 종료 후 비공개 손패 및 전체 패산 감사를 수행해 증인 서명된 `SlashEvidence`를 생성합니다.

---

### 4. 📦 `CompactV4`(`DTB4` + Lance 2.2) 데이터셋 캐시 아키텍처(`crates/arena-cache` & `bakkai_arena.cache`)

- **Rust `DTB4` 스트리밍 익스포터**(`arena-cache-export` CLI 및 `ba.cache.export_tenhou_game_dtb4` / `export_records_dtb4`): MJAI / 천봉 / M-League 로그를 초고밀도 `CompactV4` 바이너리 패킷(`214 B` `HEADER_V4` + `126 B` `STYLE_PRIOR` + `1–2 B` `events-v2` 옵코드 + 희소 비트 패킹 MahJax 정답 라벨)으로 직접 변환하여 비압축 텐서 대비 **약 45배** 크기를 줄입니다.
- **순수 NumPy 및 제로 카피 PyTorch 코덱(`CompactV4Codec`)**: 순수 NumPy(`as_torch=False`) 또는 제로 카피 PyTorch 뷰(`as_torch=True`)로 `CompactV4` 행을 무손실 인코딩/디코딩합니다.
- **메모리 상한 제어 Lance 2.2 저장소(`CompactLanceV4Storage`, `write_dtb4_stream_to_lance`)**: 기존 `defense-compact-lance-v4` 데이터셋과 호환되며 `"live"`, `"prior"`, `"zero"` 상대 스타일 모드 및 GPU 디코딩용 원시 바이트 조회(`raw_batch`)를 지원합니다.
- **CUDA 퓨전 디코더(`decode_compact_v4_cuda`)**: CuPy `RawKernel` + DLPack을 통해 모든 피처 및 라벨 텐서를 GPU VRAM에서 직접 복원합니다.

---

### 5. 🧮 MahJax 5진수 룩업 알고리즘 및 실험적 GPU 샌드박스(`bakkai_arena.gpu`)

- **정확한 O(1) 룩업 테이블**: `SHANTEN_LUT`(`17.43 MiB`), `SUIT_CAP_LUT`(`1.86 MiB`), `HAND_LUT`(`238 KiB`) 제공.
- **`GpuHandEvaluator`**: 비트 단위 정확한 GPU 배치 샹텐수, 34종 타패별 샹텐수, 대기패 마스크, 유효패(우케이레) 계산기.
- **`GpuMahjaxEnv`**: **실험적 멘젠(`menzen`) 고처리량 샌드박스**(38개 액션, 치/퐁/깡 후로 없음, 단순화된 멘젠 점수 계산 — `IS_OFFICIAL_REFEREE = False`; 공식 전체 규칙 판정에는 `RiichiEnv` / `VecEnv` / `ArenaGame`을 사용하세요).

---

### 6. 🎞️ 독자 바이너리 `.bkr`(`BKR1`) 패보 및 제로 카피 학습 사이드카(`bakkai_arena.bkr` & `bakkai_arena.replay`)

- **`BKR1` 바이너리 컨테이너(4인 반장당 원본 약 `5.6 KB` / gzip 약 `2.4 KB`)**: 전체 물리 패산(`u8[136]` / `u8[108]`), 주사위 및 개문 위치, 손패/쯔모기리 슬롯 인덱스, 사고 시간 델타, 커스텀 `GameRule` 바이너리 블록, 국별 `CRC32`, 파일 전체 `SHA-256` 봉인을 무손실 보존하며 기존 풀 프레임 JSONL 대비 **약 5,500배**, MJAI JSONL 대비 **약 9배** 작습니다.
- **MahJax 영감 비트 패킹 프리미티브**: Base-5 `[u32; 4]` 배패 키프레임(`KyokuKeyframe`, `256 B`), 고정 길이 `u32` `EventWord32` 명령어, 무손실 물리 `MeldPack32`(`u32`), `DecompPack32[4]` 무늬 분해, `YakuMask64`(`u64`), `TileSet64`(`u64` 대기 / 후리텐 안전 / 퐁 / 치 / 깡 / 소진 패 비트마스크)을 사전 계산합니다.
- **레코더 스위치 및 선택적 `384 B` 정렬 `SidecarFrame`**: `ArenaGame(..., record_bkr=True, record_pass_meta=False, include_sidecar=False)`로 `CallPassMeta` 기록(`record_pass_meta`)과 선택적 64바이트 정렬 후미 `SidecarFrame`(`384 B/frame`)을 제어할 수 있으며, `BkrReplay.extract_sidecar()` 또는 Rayon 병렬 `batch_extract_bkr_sidecars(...)`를 통해 NumPy(`SIDECAR_DTYPE`) / PyTorch / CUDA로 제로 카피 매핑하거나 `BkrReplay.export_dtb4(...)`로 바로 내보낼 수 있습니다.
- **외부 포맷 브리지**: **MJAI** `.jsonl`/`.jsonl.gz`, **천봉** `<mjloggm>` XML, **작혼**(`MjSoulReplay`)용 선택적 가져오기/내보내기 어댑터를 제공합니다.

---

<a id="quick-start"></a>

## ⚡ 빠른 시작

### 순수 CPU 듀플리케이트 대국 평가(서버 / CI)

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
    num_deals=16,           # 16개 패산 × 4개 좌석 로테이션 = 좌석 편향 없는 64판 대국
    num_envs=16,
    game_mode="4p-red-half",
    rule=rule,
    agent_names=["Shanten+Riichi", "ShantenDama", "Tsumogiri", "Random"],
)
print(summary.format_table())
```

### `CompactV4`(`DTB4` / Lance 2.2) 데이터셋 캐시 내보내기 및 디코딩

```python
import bakkai_arena as ba

# Rust에서 MJAI 패보를 바로 CompactV4 DTB4 바이너리 패킷으로 내보내기 (Python/모델 오버헤드 제로)
dtb4_bytes = ba.cache.export_tenhou_game_dtb4("sample-game-001", mjai_jsonl_text, split="train")

# 순수 CPU(NumPy)에서 디코딩하거나 Lance 2.2 데이터셋으로 스트리밍 저장
codec = ba.cache.CompactV4Codec()
for packet in ba.cache.iter_dtb4_packets(dtb4_bytes):
    headers, var_blobs, ev_blobs = ba.cache.unpack_dtb4_packet_blobs(packet)
    decoded_np = codec.decode(headers, var_blobs, ev_blobs, compact=True, as_torch=False)
```

---

<a id="tests"></a>

## 🧪 심판 규칙 테스트

```bash
cargo test --workspace --exclude arena-py
```

`crates/arena-lut`, `crates/arena-engine`, `crates/arena-obs`, `crates/arena-rules`, `crates/arena-env`의 Rust 회귀 테스트 스위트는 Python이나 GPU 없이도 4인/3인 샹텐수·유효패·점수 계산, 리치 후 안깡(오쿠리깡) 규칙, 고정 패산 경계 케이스, 제로 JSON V5 관측 동등성 및 다중 대국 불변식을 검증합니다.

---

<a id="workspace"></a>

## 🏗️ 워크스페이스 아키텍처 및 구조

```mermaid
flowchart TB
    subgraph Rust["Rust Workspace (Edition 2024)"]
        direction LR
        LUT["arena-lut<br/>MahJax Base-5 LUT & 규칙"]
        ENG["arena-engine<br/>제로 JSON 4인/3인 코어"]
        OBS["arena-obs<br/>V5 관측 & 카와 개요"]
        JSON["arena-json<br/>제한 JSON & SHA-256"]
        RULES["arena-rules<br/>심판, Teacher & BAP1"]
        REPLAY["arena-replay<br/>BKR1 / MJAI / 천봉 패보"]
        CACHE["arena-cache<br/>CompactV4 DTB4 익스포터"]
        ENV["arena-env<br/>Rayon VecEnv & RolloutPool"]
        P2P["arena-p2p<br/>멘탈 셔플 & 장애 조치"]
        LUT --> ENG --> OBS --> RULES
        ENG --> REPLAY --> CACHE
        RULES --> ENV
        JSON --> RULES
        LUT --> P2P
    end

    PYO3["arena-py (PyO3 네이티브 확장)"]
    Rust --> PYO3

    subgraph Python["Python SDK (bakkai_arena)"]
        direction LR
        SDK["VecEnv / ArenaGame / compat"]
        BATTLE["battle (순수 CPU & ONNX)"]
        PROT["protocol (BAP1 / MJAI)"]
        BKR["bkr & replay"]
        PCACHE["cache (Lance 2.2 & CUDA)"]
        GPU["gpu (CuPy MahJax LUT)"]
        SERVER["server (FastAPI + OpenSkill)"]
    end

    PYO3 --> Python
```

| 크레이트 / 패키지 | 역할 |
| :--- | :--- |
| [`crates/arena-lut`](crates/arena-lut) | 순수 Rust MahJax 5진수 LUT, 4인/3인 샹텐수/유효패/대기패/역/부수 계산, 전술 솔버 및 커스텀 `GameRule` 프리셋. |
| [`crates/arena-engine`](crates/arena-engine) | 증분 `counts34`/`base5_codes` 캐시와 지연 MJAI 렌더링을 갖춘 제로 JSON 4인/3인 마작 상태 머신. |
| [`crates/arena-obs`](crates/arena-obs) | 4인/3인 `Observation` 인코더, `KawaOverview`, 사전 계산된 ReaderV5 이벤트를 포함한 제로 JSON `OnlineV5Tracker`. |
| [`crates/arena-json`](crates/arena-json) | 엄격한 크기 제한 JSON 파서 및 정규화 SHA-256 다이제스트. |
| [`crates/arena-rules`](crates/arena-rules) | `reader_teacher` 정답 평가기, `MjaiReplay` 검증기, O(1) LUT 메뉴 갱신 및 제로 JSON 바이너리 제출 프로토콜. |
| [`crates/arena-replay`](crates/arena-replay) | MJAI, 천봉 XML/아카이브, `BKR1` 바이너리 패보 변환기 및 SHA-256 해시 체인 `ReplayJournal`. |
| [`crates/arena-cache`](crates/arena-cache) | 모델 독립적 `CompactV4`(`DTB4`) 피처/라벨 빌더 및 `arena-cache-export` 스트리밍 CLI. |
| [`crates/arena-env`](crates/arena-env) | 모델 독립적 Rayon `ArenaVecEnv`(V5 배치 관측 및 제로 JSON 국 통계 포함) 및 반사실적 `ArenaRolloutPool`. |
| [`crates/arena-p2p`](crates/arena-p2p) | 순수 Rust `#![forbid(unsafe_code)]` 멘탈 마작 셔플, Shamir/Feldman 임계값 장애 조치 및 `Ed25519` 정족수 테이블 엔진. |
| [`crates/arena-py`](crates/arena-py) | PyO3 네이티브 확장 모듈(`bakkai_arena._native`). |
| [`python/bakkai_arena`](python/bakkai_arena) | Python SDK(`VecEnv`, `compat`, `battle` 순수 CPU 하네스, `cache` `CompactV4`/Lance/CUDA 코덱, `gpu` CUDA MahJax 엔진, `server` 헤드리스 아레나). |

---

<a id="license"></a>

## 📄 라이선스 및 서드파티 고지

- **Bakkai-Mahjong-Arena**는 **GNU Affero General Public License v3.0 or later**(`AGPL-3.0-or-later`) 라이선스에 따라 배포됩니다. 자세한 내용은 [LICENSE](LICENSE)를 참조하세요.
- 마작 규칙 엔진, LUT 가속 평가기, 관측 인코더 및 패보 파서의 일부(`crates/arena-lut`, `crates/arena-engine`, `crates/arena-obs`, `crates/arena-replay`)는 **Apache License, Version 2.0** 라이선스의 **[RiichiEnv](https://github.com/smly/RiichiEnv)**(`riichienv-core` v0.4.11, commit `479c1faeb33d082965eef8198f63261a79c0fce3`)에서 파생되어 대폭 수정되었습니다.
- 업스트림 출처 표기, 수정 내역 및 전체 Apache-2.0 라이선스 전문은 [NOTICE](NOTICE)와 [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)에서 확인할 수 있습니다(PEP 639 `license-files`를 통해 Python wheel에 자동 포함되며 Docker 런타임 이미지에도 포함되어 있습니다).

<div align="right">

[⬆ 맨 위로 돌아가기](#top)

</div>
