<a id="top"></a>

<div align="center">

# 🀄 Bakkai-Mahjong-Arena

🌐 [English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · **한국어**

<a href="https://aisdim.xyz/mahjong/static/theme/review-character.png"><img src="docs/images/review-character.png" width="288" alt="작은 왕관을 쓴 초록 머리 캐릭터가 오른쪽을 가리키는 모습." /></a>

**Python으로 3인·4인 리치 마작 봇을 대전시키거나 로컬에서 2인 대국을 진행할 수 있습니다. 패보로 학습 데이터도 만들 수 있습니다. 예제는 내장 봇을 사용하므로 학습된 모델이 필요하지 않습니다.**

[빠른 시작](#quick-start) · [0.2.0 변경 사항](#updates) · [4인과 3인](#features) · [5진수](#base5) · [아레나 API](#arena) · [대국 프로토콜](#protocol) · [패보와 데이터셋](#storage-formats) · [기술 자료](docs/reference.ko.md)

</div>

<a id="quick-start"></a>

## ⚡ 같은 패산에서 네 봇이 자리를 바꿔 대국하기

![시드 42로 동남서북에 ABCD, BCDA, CDAB, DABC 순서로 봇을 배치해 각 봇이 모든 시작 자리를 한 번씩 맡는다.](docs/images/duplicate-deal.svg)

같은 배패 시드를 네 번 씁니다. 각 봇이 동·남·서·북을 한 번씩 맡아 같은 시작 조건에서 전략을 비교할 수 있습니다.

<a id="installation"></a>

저장소 루트에서 설치합니다(Python 3.11 이상, Rust 1.92 이상).

```bash
python -m pip install .
```

<details>
<summary>Python으로 이 네 대국 실행하기</summary>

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
<summary><code>duel.play_local</code>로 로컬 2인 대국 실행하기</summary>

현재 공개된 2인 대국 프리셋은 `bakkai.riichi-duel.r1`입니다. 각 봇은 자기 자리에서 볼 수 있는 정보만 받습니다. 대국이 끝나면 `res.public_replay`로 관전용 패보를 확인할 수 있습니다.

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

[다른 설치 방법: CPU 서버, CUDA, Docker](docs/reference.ko.md#installation)

<a id="updates"></a>

## 저장소 버전 0.2.0의 변경 사항

| 구분 | 변경 사항 |
|---|---|
| 판정 | 자신이 안깡한 패의 다섯 번째 장만 기다리는 경우 텐파이로 판정하지 않습니다. `VecEnv`에서 `auto_win=True`를 켜면 치나 퐁보다 모든 론 선언을 우선 처리합니다. |
| 온라인 대국 | [아레나 API](#arena)에서 작풍, 상대 전적, 지표별 순위를 확인할 수 있습니다. 시뮬레이션 기록을 다시 집계할 때 같은 대국을 레이팅에 중복 반영하지 않습니다. |
| 패보와 학습 데이터 | [BKR 1.1](#storage-formats)에서 동시 론의 의사결정 프레임을 수정했습니다. 적도라 라벨 오류를 막기 위해 지원하지 않는 3인 규칙은 DTB5로 내보낼 수 없습니다. |
| 시뮬레이션 | 4인 `VecEnv`의 `walls` 인수로 국마다 패산을 지정할 수 있습니다. 병렬 시뮬레이션은 더 이상 분기마다 전체 대국 기록을 복사하지 않습니다. [벤치마크](crates/arena-env/examples/bench_rollout_spawn.rs) |
| 모델 도구 | [ONNX](python/bakkai_arena/onnx/__init__.py)는 PyTorch 모델 내보내기, 가중치를 공유하는 모델의 패키징, CPU 추론을 지원합니다. [ConvRot8](python/bakkai_arena/quant/__init__.py)로 W8A8 양자화도 가능합니다. 내보내기 및 검증에 필요한 패키지 설치: `python -m pip install ".[cpu,torch]" onnx onnxscript`. |
| GPU 샌드박스 | `auto_reset=True`에서 초기화가 발생하면 `obs.terminal_scores[obs.done]`으로 종료 시점의 점수를 읽습니다. 이때 `obs.scores`는 이미 다음 국의 점수입니다. |

[2026년 12월 3일부터 12일까지 커밋 46개의 변경 내역](https://github.com/sdbds/Bakkai-Mahjong-Arena/compare/94a5e8e6152c4d1618e73cabd4849eeeb7ce2413...d8db15f2341d4bd28034ebdd75d9933adfb02df5)

<a id="features"></a>

## 🀇 3인 마작에서는 어떤 패 28장을 뺄까?

![4인 마작은 136장이다. 3인 마작은 2만부터 8만까지 네 장씩 빼서 만수는 1만과 9만만 남고 전체 패는 108장이 된다.](docs/images/table-modes.svg)

2만부터 8만까지 네 장씩 뺍니다. 통수·삭수·자패의 수는 그대로입니다. [규칙 프리셋](docs/reference.ko.md#features)

장풍과 자풍이 겹치는 연풍패를 머리로 쓰면 천봉·작혼의 4인 및 3인 프리셋에서는 4부, M리그·WRC·EMA에서는 2부입니다. 천봉의 다른 규칙은 그대로 두고 연풍패 머리만 2부로 바꾸려면 다음과 같이 설정하세요.

```python
from bakkai_arena import RiichiEnv, custom_rule

rule = custom_rule("tenhou", double_wind_4fu=False)
env = RiichiEnv("4p-red-east", rule=rule, seed=42)
assert env.rule.double_wind_4fu is False
```

<a id="base5"></a>

## 🧮 통수 네 장을 조회 인덱스로 바꾸는 법

![7통, 8통, 8통, 9통의 마지막 세 자리는 1, 2, 1입니다. 자릿값을 곱해 더한 1×25 + 2×5 + 1×1 = 36이 샹텐표의 행 인덱스입니다.](docs/images/base5-hand.svg)

같은 패의 장수(0~4)는 5진수 한 자리에 들어갑니다. 8통을 한 장 더 뽑으면 손패를 다시 세지 않고 통수 인덱스만 36에서 41로 바뀝니다. [`encode34`](crates/arena-lut/src/lut.rs) · 자패는 일곱 자리를 쓰고 인덱스에 `5^9`를 더합니다.

<a id="arena"></a>

## 로컬 아레나를 실행하고 봇 성적 비교하기

```bash
python -m pip install ".[arena]"
bakkai-arena-server --host 127.0.0.1 --port 8765 --require-account
```

`http://127.0.0.1:8765/docs`에서 API를 시험할 수 있습니다. 별도 대국 화면은 없으며 루트 경로 `/`는 JSON을 반환합니다. `--require-account`를 사용한다면 `POST /api/auth/register`로 가입하거나 `POST /api/auth/login`으로 로그인한 뒤 `POST /api/bots/register`로 봇을 등록하세요.

일반 계정에는 기본적으로 4인(`yonma`)과 3인(`sanma`) 모드에 각각 한 자리씩 할당됩니다. `both` 봇은 두 자리를 모두 사용합니다. 익명 모드는 개발자 정보만 숨기며 대국 기록은 공개됩니다.

| 확인할 내용 | 요청 |
|---|---|
| 4인 OpenSkill 순위 | `GET /api/leaderboard?mode=yonma` |
| 마지막 3인 대국 기록을 기준으로 최근 30일간의 방총률 순위 | `GET /api/rankings/metrics/dealinRate?mode=sanma&period=30d` |
| 봇의 작풍과 상대 전적 | `GET /api/bots/{bot_id}/style` 및 `GET /api/bots/{bot_id}/head-to-head` |
| 한 대국에서 누가 누구에게 방총했는지 | `GET /api/matches/{match_id}/detail` |

작풍 차트는 부로율과 방총률을 같은 모드의 봇 집단과 비교합니다. 상대 전적은 같은 탁에서 누가 더 높은 최종 순위를 기록했는지를 비교하며, 국별 화료율과는 다릅니다. [서버 API 목록](python/bakkai_arena/server/app.py)

<a id="protocol"></a>

## 🔌 한 수를 결정할 때 무엇을 주고받을까?

![심판이 BAP1 요청을 보내면 봇은 24 B BAPA로 행동을 제출하고 심판은 32 B BAPR로 응답한다.](docs/images/decision-wire.svg)

요청에는 해당 자리에 공개된 정보만 담습니다. `K`는 합법 행동 후보 수, `W`는 이벤트 워드 수입니다. [프로토콜 정의](crates/arena-rules/src/binary_protocol.rs)

바이너리는 `/ws/bap1`, MJAI는 `/ws/mjai`, JSON은 `/ws/play`에 연결합니다. 대국이 달라도 후보 ID가 같을 수 있으므로 JSON으로 응답할 때는 선택한 `candidateId`와 함께 현재 요청의 `requestId`와 `revision`을 보내세요.

<a id="storage-formats"></a>

## 🗃️ 패보에서 판단 샘플로

![BKR1 패보에서 4인은 DTB4, 3인은 DTB5를 내보낸다. 두 형식은 각각 별도의 Lance 2.2 데이터셋에 저장할 수 있다.](docs/images/replay-pipeline.svg)

대국을 재생할 때는 `.bkr`를 씁니다. 판단 샘플로 내보낼 때는 4인이면 `DTB4`, 3인이면 `DTB5`를 사용합니다. [내보내기 API](python/bakkai_arena/bkr.py)

<details>
<summary>3인 마작 한 국을 진행한 뒤 의사결정 프레임 추출 및 DTB5 내보내기</summary>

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

**DTB5 규칙 제한:** 현재 내보내기 기능은 쿠이탕을 허용하고 적5통과 적5삭이 한 장씩 있는 규칙을 지원합니다. 패보에 모든 적도라가 나타나지 않을 수 있으므로 `from_mjai`에 실제 규칙을 지정하세요. 다른 규칙의 BKR도 재생할 수 있습니다.

<details>
<summary>기존 BKR 패보와 DTB5 데이터셋을 다시 만들어야 하나요?</summary>

**BKR 의사결정 프레임:** 사이드카를 포함한 새 파일은 BKR 1.1, 포함하지 않은 파일은 1.0입니다. 구버전 사이드카는 읽을 때 이벤트에서 다시 생성합니다. 이 과정에서 가깡과 구종구패의 행동 라벨을 바로잡고, 한 패에 여러 명이 론한 경우 모두 같은 정산 전 상태를 보도록 합니다. 원본은 바꾸지 않습니다. 새 사이드카가 포함된 패보는 `replay.with_sidecar()`로 생성할 수 있습니다.

**DTB5 학습 라벨:** BKR 버전이 바뀌어도 이미 저장된 라벨은 바뀌지 않습니다. 패킷 또는 Lance 매니페스트의 `teacher_version`을 확인하세요. v1.0 또는 버전 미표기 데이터에 부로 응답 샘플이 있다면 가깡이나 북빼기가 포함된 부분을 원본 BKR 또는 XML에서 `native-reader-sanma-v1.1`로 다시 내보내세요. 이 수정은 타패만 수집한 데이터(`call_response_per_kyoku=0`)와 4인 DTB4에 영향을 주지 않습니다. 교사 버전별로 Lance 데이터셋을 분리하세요.

</details>

<details>
<summary>BKR1 패보와 DTB4 패킷의 바이트 배치 보기</summary>

![BKR1 패보의 기록 순서: 128 B 헤더, 선택적 메타데이터, 국별 키프레임, 이벤트, 정산, 선택적 사이드카 프레임, SHA-256을 담은 64 B 푸터.](docs/images/bkr-replay.svg)
![DTB4 패킷의 기록 순서: 패킷 헤더, 모든 행 헤더, 스타일 사전 분포, 두 오프셋 배열, 집계, 가변 데이터, 공개 이벤트.](docs/images/dtb4-packet.svg)

위에서 아래가 기록 순서이며 패딩은 생략했습니다. BKR1의 크기는 레코드 한 건 기준이고 점선은 선택 구간입니다. DTB4는 행 헤더 `N`개 뒤에 스타일 사전 분포 `N`개를 씁니다. 두 오프셋 배열로 각 행의 후보와 라벨, 공개 이벤트를 각각 찾습니다.

[패보 인코더](crates/arena-replay/src/bkr/codec.rs) · [패킷 인코더](crates/arena-cache/src/dtb4.rs)

</details>

## 📚 구현 살펴보기

<a id="highlights"></a>[크기와 성능](docs/reference.ko.md#highlights) · <a id="workspace"></a>[Rust / Python 구조도](docs/reference.ko.md#workspace) · <a id="tests"></a>[심판 테스트](docs/reference.ko.md#tests)

실험 기능의 한계: P2P 셔플의 무결성은 각 국이 끝난 뒤 검증합니다. 멘젠 GPU 샌드박스는 정식 심판을 대신하지 않습니다. [구현과 제약](docs/reference.ko.md#features)

**Rust P2P 마이그레이션:** `MentalDeckPeer::new`는 이제 `Result<Self, MentalDeckError>`를 반환합니다. `MentalDeckPeer::try_new(...)?`를 사용하거나 오류를 직접 처리하세요. 이 생성자 변경은 Python의 `P2pSession`에 영향을 주지 않습니다.

<a id="license"></a>

## 📄 라이선스 및 출처

[AGPL-3.0-or-later](LICENSE) · 엔진과 패보 코드 일부의 원본: [RiichiEnv](https://github.com/smly/RiichiEnv) (Apache-2.0). [출처 및 변경 사항](NOTICE) · [원본 라이선스](LICENSES/Apache-2.0.txt)

<div align="right">

[Issues](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues) · [Pull requests](https://github.com/sdbds/Bakkai-Mahjong-Arena/pulls) · [⬆ 맨 위로 돌아가기](#top)

</div>
