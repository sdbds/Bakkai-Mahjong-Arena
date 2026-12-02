<a id="top"></a>

<div align="center">

# 🀄 Bakkai-Mahjong-Arena

🌐 [English](README.md) · [简体中文](README.zh-CN.md) · **日本語** · [한국어](README.ko.md)

<a href="https://aisdim.xyz/mahjong/static/theme/review-character.png"><img src="docs/images/review-character.png" width="288" alt="小さな王冠をかぶった緑髪のキャラクターが右を指している。" /></a>

**四麻・三麻のリーチ麻雀ルールエンジン。Python からボットを対戦させ、牌譜を判断時点のデータセットに変換できます。モデルは不要です。**

[クイックスタート](#quick-start) · [四麻と三麻](#features) · [5進数](#base5) · [対局プロトコル](#protocol) · [保存形式](#storage-formats) · [技術資料](docs/reference.ja.md)

</div>

<a id="quick-start"></a>

## ⚡ 同じ牌山で4体のボットが席を交代

![シード42の東南西北に ABCD、BCDA、CDAB、DABC の順でボットを配置し、各ボットがすべての開始席を一度ずつ担当する。](docs/images/duplicate-deal.svg)

同じ配牌シードを4回使い、各ボットが東南西北を一度ずつ担当します。同じ開始条件で戦略を比べられます。

<a id="installation"></a>

リポジトリのルートでインストールします（Python 3.11 以上、Rust 1.92 以上）。

```bash
pip install .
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
print(result.format_table())
```

</details>

[その他の導入方法：CPU サーバー、CUDA、Docker](docs/reference.ja.md#installation)

<a id="features"></a>

## 🀇 三麻で使わない28枚はどれ？

![四麻は全136枚。三麻は二萬から八萬を各4枚抜くため、萬子は一萬と九萬だけが残り、牌山は108枚になる。](docs/images/table-modes.svg)

三麻では二萬から八萬を4枚ずつ抜きます。筒子・索子・字牌の枚数は変わりません。 [ルールプリセット](docs/reference.ja.md#features)

<a id="base5"></a>

## 🧮 筒子4枚が表の添字になるまで

![七筒・八筒・八筒・九筒の末尾3桁は 1、2、1。桁の重みを掛けて足すと 1×25 + 2×5 + 1×1 = 36 となり、向聴表の添字は 36。](docs/images/base5-hand.svg)

同じ牌の枚数（0〜4）は5進数の1桁に収まります。八筒をもう1枚ツモると、手牌を数え直さずに筒子の添字が36から41になります。 [`encode34`](crates/arena-lut/src/lut.rs) · 字牌は7桁で、添字に `5^9` を足します。

<a id="protocol"></a>

## 🔌 一手の判断で何を送る？

![審判が BAP1 で判断を要求し、ボットが 24 B の BAPA で行動を返す。審判は 32 B の BAPR で受領を通知する。](docs/images/decision-wire.svg)

要求に含まれるのは着席者から見える情報だけです。`K` は合法手の候補数、`W` はイベントのワード数です。 [通信仕様](crates/arena-rules/src/binary_protocol.rs)

<a id="storage-formats"></a>

## 🗃️ 牌譜から判断サンプルへ

![BKR1 牌譜から、四麻なら DTB4、三麻なら DTB5 を出力する。それぞれ別の Lance 2.2 データセットに保存できる。](docs/images/replay-pipeline.svg)

対局の再生には `.bkr` を使います。判断サンプルにする場合は四麻を `DTB4`、三麻を `DTB5` に書き出します。 [出力 API](python/bakkai_arena/bkr.py)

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

<a id="license"></a>

## 📄 ライセンスと謝辞

[AGPL-3.0-or-later](LICENSE) · エンジンと牌譜処理の一部の改変元： [RiichiEnv](https://github.com/smly/RiichiEnv) (Apache-2.0)。[帰属・変更の記録](NOTICE) · [上流ライセンス](LICENSES/Apache-2.0.txt)

<div align="right">

[Issues](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues) · [Pull requests](https://github.com/sdbds/Bakkai-Mahjong-Arena/pulls) · [⬆ トップへ戻る](#top)

</div>
