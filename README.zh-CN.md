<a id="top"></a>

<div align="center">

# 🀄 Bakkai-Mahjong-Arena

🌐 [English](README.md) · **简体中文** · [日本語](README.ja.md) · [한국어](README.ko.md)

<a href="https://aisdim.xyz/mahjong/static/theme/review-character.png"><img src="docs/images/review-character.png" width="288" alt="戴着小皇冠的绿发角色指向右侧。" /></a>

**四麻、三麻共用的立直麻将裁判引擎。用 Python 让机器人对战，把牌谱变成决策样本；不绑定模型。**

[快速上手](#quick-start) · [四麻与三麻](#features) · [五进制](#base5) · [在线协议](#protocol) · [存储格式](#storage-formats) · [技术参考](docs/reference.zh-CN.md)

</div>

<a id="quick-start"></a>

## ⚡ 同一副牌山，四个机器人换座对战

![同一发牌种子 42，东南西北四个座位依次由 ABCD、BCDA、CDAB、DABC 占据；每个机器人在每个起始座位各打一次。](docs/images/duplicate-deal.svg)

同一发牌种子用四次，A、B、C、D 各坐一次东南西北。这样比较策略，不会只比到谁起手更好。

<a id="installation"></a>

在仓库根目录安装（Python 3.11+、Rust 1.92+）：

```bash
pip install .
```

<details>
<summary>运行图中这四场对局（Python）</summary>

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

<details>
<summary>双人本地对战（已冻结玩法：<code>bakkai.riichi-duel.r1</code>）</summary>

```python
from bakkai_arena import duel

res = duel.play_local(
    "bakkai.riichi-duel.r1",
    [duel.FirstLegalDuelBot(), duel.TsumogiriDuelBot()],
    seed=42,
)
print(res.preset_id, res.final_scores, res.end_reason)
```

</details>

[其他安装方式：CPU 服务端、CUDA、Docker](docs/reference.zh-CN.md#installation)

<a id="features"></a>

## 🀇 三麻少了哪 28 张牌？

![四麻有全部九种万子，共 136 张牌。三麻去掉二万到八万各四张，只留一万和九万，全副牌从 136 张变成 108 张。](docs/images/table-modes.svg)

只看万子：三麻拿走二至八万各四张；筒子、索子和字牌保留。 [查看规则预设](docs/reference.zh-CN.md#features)

<a id="base5"></a>

## 🧮 四张筒子，如何变成查表索引？

![七、八、八、九筒在末三位上的张数是 1、2、1。按位权相加，1×25 + 2×5 + 1×1 = 36，查向听表时使用索引 36。](docs/images/base5-hand.svg)

同种牌的张数是 0–4，刚好占一个五进制位。再摸一张八筒，筒子索引从 36 变成 41，不必重算整手牌。 [`encode34`](crates/arena-lut/src/lut.rs) · 字牌另用七位，索引加上 `5^9`。

<a id="protocol"></a>

## 🔌 机器人如何应答一步决策？

![裁判向机器人发 BAP1 决策请求；机器人用 24 B 的 BAPA 提交动作；裁判返回 32 B 的 BAPR 回执。](docs/images/decision-wire.svg)

请求只含该座位可见的信息：`K` 是候选动作数，`W` 是事件字数。 [协议定义](crates/arena-rules/src/binary_protocol.rs)

<a id="storage-formats"></a>

## 🗃️ 一场对局，两条数据路径

![BKR1 保留整场牌谱。四麻导出 DTB4，三麻导出 DTB5，两种包分别写入各自的 Lance 2.2 数据集。](docs/images/replay-pipeline.svg)

复盘用 `.bkr`；做数据集时，四麻导出 `DTB4`，三麻导出 `DTB5`。 [导出接口](python/bakkai_arena/bkr.py)

**三麻缓存兼容性：** 查看 DTB5 包元数据或 Lance 清单中的 `teacher_version`。`native-reader-sanma-v1.1` 修正了宣告响应期间的训练标签。旧包仍可读取，但解码不会重算已存的标签。对于 v1.0 或未标版本的旧数据，若导出时启用了响应采样，请从原始 BKR 或 XML 牌谱重新导出含加杠或拔北的分片。只采样切牌（`call_response_per_kyoku=0`）的旧数据及四麻缓存不受影响。不同标签版本应分开写入 Lance 数据集。

<details>
<summary>展开字节布局图：BKR1 牌谱与 DTB4 样本包</summary>

![BKR1 牌谱从上到下依次为：128 B 文件头、可选元数据、逐局关键帧、事件字、结算记录、可选侧车帧、含 SHA-256 的 64 B 封尾。](docs/images/bkr-replay.svg)
![DTB4 从包头开始，依次写入整批行头、风格先验、两组偏移量、覆盖计数，最后写变长数据和公开事件。](docs/images/dtb4-packet.svg)

从上往下是写入顺序，省略对齐填充。BKR1 标注的是单条记录大小，虚线段可选。DTB4 先写完 `N` 个行头，再写 `N` 份风格先验；两个偏移表分别定位每行的候选动作与标签、公开事件。

[牌谱编码](crates/arena-replay/src/bkr/codec.rs) · [缓存编码](crates/arena-cache/src/dtb4.rs)

</details>

## 📚 深入了解

<a id="highlights"></a>[体积与性能数据](docs/reference.zh-CN.md#highlights) · <a id="workspace"></a>[Rust / Python 架构图](docs/reference.zh-CN.md#workspace) · <a id="tests"></a>[运行裁判测试](docs/reference.zh-CN.md#tests)

实验边界：P2P 洗牌的完整性在局末审计；GPU 门清沙盒不替代正式裁判。 [实现与限制](docs/reference.zh-CN.md#features)

<a id="license"></a>

## 📄 许可与致谢

[AGPL-3.0-or-later](LICENSE) · 部分引擎与牌谱代码改编自 [RiichiEnv](https://github.com/smly/RiichiEnv) (Apache-2.0)。[修改与归属声明](NOTICE) · [上游许可证](LICENSES/Apache-2.0.txt)

<div align="right">

[Issues](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues) · [Pull requests](https://github.com/sdbds/Bakkai-Mahjong-Arena/pulls) · [⬆ 返回顶部](#top)

</div>
