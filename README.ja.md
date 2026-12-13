<a id="top"></a>

<div align="center">

# 🀄 Bakkai-Mahjong-Arena

🌐 [English](README.md) · [简体中文](README.zh-CN.md) · **日本語** · [한국어](README.ko.md)

<a href="https://aisdim.xyz/mahjong/static/theme/review-character.png"><img src="docs/images/review-character.png" width="288" alt="小さな王冠をかぶった緑髪のキャラクターが右を指している。" /></a>

**Python で三麻・四麻のボットを対戦させたり、ローカルで二人打ちのリーチ麻雀を試したりできます。牌譜から学習用データも作れます。サンプルは内蔵ボットを使うので、学習済みモデルは不要です。**

[クイックスタート](#quick-start) · [0.2.0 の変更点](#updates) · [四麻と三麻](#features) · [5進数](#base5) · [アリーナ API](#arena) · [対局プロトコル](#protocol) · [牌譜とデータセット](#storage-formats) · [技術資料](docs/reference.ja.md)

</div>

<a id="quick-start"></a>

## ⚡ 同じ牌山で4体のボットが席を交代

![シード42の東南西北に ABCD、BCDA、CDAB、DABC の順でボットを配置し、各ボットがすべての開始席を一度ずつ担当する。](docs/images/duplicate-deal.svg)

同じ配牌シードを4回使い、各ボットが東南西北を一度ずつ担当します。同じ開始条件で戦略を比べられます。

<a id="installation"></a>

リポジトリのルートでインストールします（Python 3.11 以上、Rust 1.92 以上）。

```bash
python -m pip install .
```

<details>
<summary>この4対局を Python で実行</summary>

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
<summary><code>duel.play_local</code> で二人打ちを試す</summary>

現在公開されている二人打ちのプリセットは `bakkai.riichi-duel.r1` です。各ボットには自分の席から見える情報だけが渡されます。対局後は `res.public_replay` で観戦用の牌譜を取得できます。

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

[その他の導入方法：CPU サーバー、CUDA、Docker](docs/reference.ja.md#installation)

<a id="updates"></a>

## リポジトリ版 0.2.0 の変更点

| 対象 | 変更内容 |
|---|---|
| 裁定 | 自分で暗槓した牌の5枚目しか待ちがない場合は聴牌になりません。`VecEnv` の `auto_win=True` では、チー・ポンよりも全員のロン宣言を優先して処理します。 |
| オンライン対局 | [アリーナ API](#arena) で打ち筋・対戦成績・指標別の順位を確認できます。シミュレーションの再集計で同じ対局がレーティングに二重計上されなくなりました。 |
| 牌譜と学習データ | [BKR 1.1](#storage-formats) で複数ロンの判断フレームを修正しました。赤牌の誤判定を防ぐため、未対応の三麻ルールでは DTB5 の出力を停止します。 |
| シミュレーション | 四麻の `VecEnv` では `walls` で局ごとに牌山を指定できます。並列シミュレーションで分岐ごとに対局履歴全体をコピーする処理をなくしました。[ベンチマーク](crates/arena-env/examples/bench_rollout_spawn.rs) |
| モデル | [ONNX](python/bakkai_arena/onnx/__init__.py) は PyTorch からの書き出し、重みを共有するモデルのパッケージ化、CPU 推論に対応。[ConvRot8](python/bakkai_arena/quant/__init__.py) で W8A8 量子化も可能です。書き出しと検証に必要なパッケージ：`python -m pip install ".[cpu,torch]" onnx onnxscript`。 |
| GPU サンドボックス | `auto_reset=True` でリセットが発生したときは、`obs.terminal_scores[obs.done]` で終了時の点数を取得します。`obs.scores` はすでに次の局の点数です。 |

[2026 年 12 月 3 日から 12 日までの 46 コミットの差分](https://github.com/sdbds/Bakkai-Mahjong-Arena/compare/94a5e8e6152c4d1618e73cabd4849eeeb7ce2413...d8db15f2341d4bd28034ebdd75d9933adfb02df5)

<a id="features"></a>

## 🀇 三麻で使わない28枚はどれ？

![四麻は全136枚。三麻は二萬から八萬を各4枚抜くため、萬子は一萬と九萬だけが残り、牌山は108枚になる。](docs/images/table-modes.svg)

三麻では二萬から八萬を4枚ずつ抜きます。筒子・索子・字牌の枚数は変わりません。 [ルールプリセット](docs/reference.ja.md#features)

連風牌の雀頭は天鳳・雀魂の四麻と三麻で 4 符、M リーグ・WRC・EMA で 2 符です。天鳳の他のルールを変えずに連風牌の雀頭だけを 2 符にする例です。

```python
from bakkai_arena import RiichiEnv, custom_rule

rule = custom_rule("tenhou", double_wind_4fu=False)
env = RiichiEnv("4p-red-east", rule=rule, seed=42)
assert env.rule.double_wind_4fu is False
```

<a id="base5"></a>

## 🧮 筒子4枚が表の添字になるまで

![七筒・八筒・八筒・九筒の末尾3桁は 1、2、1。桁の重みを掛けて足すと 1×25 + 2×5 + 1×1 = 36 となり、向聴表の添字は 36。](docs/images/base5-hand.svg)

同じ牌の枚数（0〜4）は5進数の1桁に収まります。八筒をもう1枚ツモると、手牌を数え直さずに筒子の添字が36から41になります。 [`encode34`](crates/arena-lut/src/lut.rs) · 字牌は7桁で、添字に `5^9` を足します。

<a id="arena"></a>

## ローカルでアリーナを起動してボットを比較する

```bash
python -m pip install ".[arena]"
bakkai-arena-server --host 127.0.0.1 --port 8765 --require-account
```

`http://127.0.0.1:8765/docs` から API を試せます。対局用の画面はなく、ルート `/` は JSON を返します。`--require-account` を指定した場合は、`POST /api/auth/register` でアカウントを作成するか、`POST /api/auth/login` でログインしてから `POST /api/bots/register` でボットを登録します。

一般アカウントの登録枠は既定で四麻（`yonma`）と三麻（`sanma`）に各 1 枠です。`both` のボットは両方の枠を使います。匿名モードで非公開になるのは開発者の情報で、対局記録は公開されます。

| 調べたいこと | リクエスト |
|---|---|
| 四麻の OpenSkill 順位 | `GET /api/leaderboard?mode=yonma` |
| 三麻の最終対局日からさかのぼって 30 日間の放銃率ランキング | `GET /api/rankings/metrics/dealinRate?mode=sanma&period=30d` |
| ボットの打ち筋と同卓時の対戦成績 | `GET /api/bots/{bot_id}/style` と `GET /api/bots/{bot_id}/head-to-head` |
| 対局中に誰が誰に放銃したか | `GET /api/matches/{match_id}/detail` |

打ち筋の分布図では副露率と放銃率を同じモードのボット群と比較します。対戦成績は同卓時の最終順位の比較で、局ごとの和了率ではありません。[API 一覧](python/bakkai_arena/server/app.py)

<a id="protocol"></a>

## 🔌 一手の判断で何を送る？

![審判が BAP1 で判断を要求し、ボットが 24 B の BAPA で行動を返す。審判は 32 B の BAPR で受領を通知する。](docs/images/decision-wire.svg)

要求に含まれるのは着席者から見える情報だけです。`K` は合法手の候補数、`W` はイベントのワード数です。 [通信仕様](crates/arena-rules/src/binary_protocol.rs)

接続先はバイナリが `/ws/bap1`、MJAI が `/ws/mjai`、JSON が `/ws/play` です。候補の ID は別の対局でも使われるため、JSON では選んだ `candidateId` と一緒に、今回の要求の `requestId` と `revision` を返してください。

<a id="storage-formats"></a>

## 🗃️ 牌譜から判断サンプルへ

![BKR1 牌譜から、四麻なら DTB4、三麻なら DTB5 を出力する。それぞれ別の Lance 2.2 データセットに保存できる。](docs/images/replay-pipeline.svg)

対局の再生には `.bkr` を使います。判断サンプルにする場合は四麻を `DTB4`、三麻を `DTB5` に書き出します。 [出力 API](python/bakkai_arena/bkr.py)

<details>
<summary>三麻を 1 局打ち、判断時点のフレームと DTB5 パケットを取得する</summary>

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

**DTB5 のルール制限：** 現在の出力形式は喰いタンあり、赤五筒・赤五索が各 1 枚のルールに対応します。すべての赤牌が牌譜に現れるとは限らないため、`from_mjai` に実際のルールを指定してください。ほかのルールでも BKR の再生は可能です。

<details>
<summary>既存の BKR 牌譜や DTB5 データセットは作り直す必要がありますか？</summary>

**BKR の判断フレーム：** サイドカーを内蔵する新規ファイルは BKR 1.1、内蔵しないものは 1.0 です。旧版のサイドカーは読み込み時にイベントから再構築され、加槓・九種九牌の行動ラベルが修正されます。複数のロンがあったときは全員が同じ精算前の状態を参照します。元ファイルは変更されません。新版のサイドカー付き牌譜は `replay.with_sidecar()` で作れます。

**DTB5 の教師ラベル：** BKR の更新で保存済みラベルは変わりません。パケットまたは Lance マニフェストの `teacher_version` を確認してください。v1.0 またはバージョン不明で鳴きの応答も収録している場合、加槓・抜き北を含む部分は元の BKR または XML から `native-reader-sanma-v1.1` で再出力してください。この修正は打牌のみのデータ（`call_response_per_kyoku=0`）や四麻の DTB4 には影響しません。教師のバージョンごとに Lance データセットを分けてください。

</details>

<details>
<summary>BKR1 牌譜と DTB4 パケットのバイト配置を見る</summary>

![BKR1 牌譜の書き込み順：128 B ヘッダ、任意のメタデータ、局のキーフレーム、イベント、精算、任意のサイドカー、SHA-256 を含む 64 B のフッタ。](docs/images/bkr-replay.svg)
![DTB4 パケットの書き込み順：パケット先頭、全行の行ヘッダ、スタイル事前分布、2組のオフセット、集計、可変長データ、イベント。](docs/images/dtb4-packet.svg)

上から下が書き込み順です（パディングは省略）。BKR1 のサイズは1件分で、破線は省略可能です。DTB4 は `N` 件の行ヘッダをまとめて書き、続いて `N` 件のスタイル事前分布を書きます。2組のオフセットで各行の候補・ラベルと公開イベントを取り出せます。

[牌譜のエンコーダー](crates/arena-replay/src/bkr/codec.rs) · [パケットのエンコーダー](crates/arena-cache/src/dtb4.rs)

</details>

## 📚 実装を詳しく見る

<a id="highlights"></a>[サイズと性能](docs/reference.ja.md#highlights) · <a id="workspace"></a>[Rust / Python の構成図](docs/reference.ja.md#workspace) · <a id="tests"></a>[審判テスト](docs/reference.ja.md#tests)

実験機能の制約：P2P の洗牌結果は局終了後に監査します。門前用 GPU サンドボックスは公式裁定には使えません。 [実装と制約](docs/reference.ja.md#features)

**Rust P2P の移行：** `MentalDeckPeer::new` の戻り値は `Result<Self, MentalDeckError>` になりました。`MentalDeckPeer::try_new(...)?` を使うか、エラーを明示的に処理してください。この変更は Python の `P2pSession` には影響しません。

<a id="license"></a>

## 📄 ライセンスと謝辞

[AGPL-3.0-or-later](LICENSE) · エンジンと牌譜処理の一部の改変元： [RiichiEnv](https://github.com/smly/RiichiEnv) (Apache-2.0)。[帰属・変更の記録](NOTICE) · [上流ライセンス](LICENSES/Apache-2.0.txt)

<div align="right">

[Issues](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues) · [Pull requests](https://github.com/sdbds/Bakkai-Mahjong-Arena/pulls) · [⬆ トップへ戻る](#top)

</div>
