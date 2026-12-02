<a id="top"></a>

<div align="center">

# 🀄 Bakkai-Mahjong-Arena

🌐 [English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · **한국어**

<a href="https://aisdim.xyz/mahjong/static/theme/review-character.png"><img src="docs/images/review-character.png" width="288" alt="작은 왕관을 쓴 초록 머리 캐릭터가 오른쪽을 가리키는 모습." /></a>

**3인·4인 리치 마작 규칙 엔진입니다. Python에서 봇을 대전시키고 패보를 판단 시점별 데이터셋으로 만들 수 있습니다. 특정 모델이 필요하지 않습니다.**

[빠른 시작](#quick-start) · [4인과 3인](#features) · [5진수](#base5) · [대국 프로토콜](#protocol) · [저장 형식](#storage-formats) · [기술 자료](docs/reference.ko.md)

</div>

<a id="quick-start"></a>

## ⚡ 같은 패산에서 네 봇이 자리를 바꿔 대국하기

![시드 42로 동남서북에 ABCD, BCDA, CDAB, DABC 순서로 봇을 배치해 각 봇이 모든 시작 자리를 한 번씩 맡는다.](docs/images/duplicate-deal.svg)

같은 배패 시드를 네 번 씁니다. 각 봇이 동·남·서·북을 한 번씩 맡아 같은 시작 조건에서 전략을 비교할 수 있습니다.

<a id="installation"></a>

저장소 루트에서 설치합니다(Python 3.11 이상, Rust 1.92 이상).

```bash
pip install .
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
print(result.format_table())
```

</details>

[다른 설치 방법: CPU 서버, CUDA, Docker](docs/reference.ko.md#installation)

<a id="features"></a>

## 🀇 3인 마작에서는 어떤 패 28장을 뺄까?

![4인 마작은 136장이다. 3인 마작은 2만부터 8만까지 네 장씩 빼서 만수는 1만과 9만만 남고 전체 패는 108장이 된다.](docs/images/table-modes.svg)

2만부터 8만까지 네 장씩 뺍니다. 통수·삭수·자패의 수는 그대로입니다. [규칙 프리셋](docs/reference.ko.md#features)

<a id="base5"></a>

## 🧮 통수 네 장을 조회 인덱스로 바꾸는 법

![7통, 8통, 8통, 9통의 마지막 세 자리는 1, 2, 1입니다. 자릿값을 곱해 더한 1×25 + 2×5 + 1×1 = 36이 샹텐표의 행 인덱스입니다.](docs/images/base5-hand.svg)

같은 패의 장수(0~4)는 5진수 한 자리에 들어갑니다. 8통을 한 장 더 뽑으면 손패를 다시 세지 않고 통수 인덱스만 36에서 41로 바뀝니다. [`encode34`](crates/arena-lut/src/lut.rs) · 자패는 일곱 자리를 쓰고 인덱스에 `5^9`를 더합니다.

<a id="protocol"></a>

## 🔌 한 수를 결정할 때 무엇을 주고받을까?

![심판이 BAP1 요청을 보내면 봇은 24 B BAPA로 행동을 제출하고 심판은 32 B BAPR로 응답한다.](docs/images/decision-wire.svg)

요청에는 해당 자리에 공개된 정보만 담습니다. `K`는 합법 행동 후보 수, `W`는 이벤트 워드 수입니다. [프로토콜 정의](crates/arena-rules/src/binary_protocol.rs)

<a id="storage-formats"></a>

## 🗃️ 패보에서 판단 샘플로

![BKR1 패보에서 4인은 DTB4, 3인은 DTB5를 내보낸다. 두 형식은 각각 별도의 Lance 2.2 데이터셋에 저장할 수 있다.](docs/images/replay-pipeline.svg)

대국을 재생할 때는 `.bkr`를 씁니다. 판단 샘플로 내보낼 때는 4인이면 `DTB4`, 3인이면 `DTB5`를 사용합니다. [내보내기 API](python/bakkai_arena/bkr.py)

<details>
<summary>BKR1 패보와 DTB4 패킷의 바이트 배치 보기</summary>

![BKR1 패보의 기록 순서: 128 B 헤더, 선택적 메타데이터, 국별 키프레임, 이벤트, 정산, 선택적 사이드카 프레임, SHA-256을 담은 64 B 푸터.](docs/images/bkr-replay.svg)
![DTB4 패킷의 기록 순서: 패킷 헤더, 모든 행 헤더, 스타일 사전 분포, 두 오프셋 배열, 집계, 가변 데이터, 공개 이벤트.](docs/images/dtb4-packet.svg)

위에서 아래가 기록 순서이며 패딩은 생략했습니다. BKR1의 크기는 레코드 한 건 기준이고 점선은 선택 구간입니다. DTB4는 행 헤더 `N`개 뒤에 스타일 사전 분포 `N`개를 씁니다. 두 오프셋 배열로 각 행의 후보와 라벨, 공개 이벤트를 각각 찾습니다.

[패보 인코더](crates/arena-replay/src/bkr/codec.rs) · [패킷 인코더](crates/arena-cache/src/dtb4.rs)

</details>

## 📚 구현 살펴보기

<a id="highlights"></a>[크기와 성능](docs/reference.ko.md#highlights) · <a id="workspace"></a>[Rust / Python 구조도](docs/reference.ko.md#workspace) · <a id="tests"></a>[심판 테스트](docs/reference.ko.md#tests)

실험 기능의 한계: P2P 셔플의 무결성은 각 국이 끝난 뒤 감사합니다. 멘젠 GPU 샌드박스는 정식 심판을 대신하지 않습니다. [구현과 제약](docs/reference.ko.md#features)

<a id="license"></a>

## 📄 라이선스 및 출처

[AGPL-3.0-or-later](LICENSE) · 엔진과 패보 코드 일부의 원본: [RiichiEnv](https://github.com/smly/RiichiEnv) (Apache-2.0). [출처 및 변경 사항](NOTICE) · [원본 라이선스](LICENSES/Apache-2.0.txt)

<div align="right">

[Issues](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues) · [Pull requests](https://github.com/sdbds/Bakkai-Mahjong-Arena/pulls) · [⬆ 맨 위로 돌아가기](#top)

</div>
