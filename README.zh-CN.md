<a id="top"></a>

<div align="center">

# 🀄 Bakkai-Mahjong-Arena

🌐 [English](README.md) · **简体中文** · [日本語](README.ja.md) · [한국어](README.ko.md)

<a href="https://aisdim.xyz/mahjong/static/theme/review-character.png"><img src="docs/images/review-character.png" width="288" alt="戴着小皇冠的绿发角色指向右侧。" /></a>

**用 Python 让机器人打三麻、四麻，或在本地进行双人立直对战。也可以把牌谱转换成训练样本。示例使用内置机器人，无需预训练模型。**

[快速上手](#quick-start) · [0.2.0 更新](#updates) · [四麻与三麻](#features) · [五进制](#base5) · [竞技场 API](#arena) · [对战协议](#protocol) · [牌谱与数据集](#storage-formats) · [技术参考](docs/reference.zh-CN.md)

</div>

<a id="quick-start"></a>

## ⚡ 同一副牌山，四个机器人换座对战

![同一发牌种子 42，东南西北四个座位依次由 ABCD、BCDA、CDAB、DABC 占据；每个机器人在每个起始座位各打一次。](docs/images/duplicate-deal.svg)

同一发牌种子用四次，A、B、C、D 各坐一次东南西北。这样比较策略，不会只比到谁起手更好。

<a id="installation"></a>

在仓库根目录安装（Python 3.11+、Rust 1.92+）：

```bash
python -m pip install .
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
assert result.num_games == 4
print(result.format_table())
```

</details>

<details>
<summary>用 <code>duel.play_local</code> 运行双人本地对战</summary>

当前公开的双人预设为 `bakkai.riichi-duel.r1`。每个机器人只收到自己座位的视图，对局结束后可从 `res.public_replay` 读取观战牌谱。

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

[其他安装方式：CPU 服务端、CUDA、Docker](docs/reference.zh-CN.md#installation)

<a id="updates"></a>

## 仓库版本 0.2.0 有哪些变化？

| 模块 | 变化 |
|---|---|
| 对局裁判 | 若唯一的和牌已被自己暗杠，裁判不再判为听牌。`VecEnv` 开启 `auto_win=True` 后，即使另有玩家可吃碰，也会优先处理所有荣和请求。 |
| 在线竞技场 | [竞技场 API](#arena) 新增牌风分析、同桌交手记录和分项榜单。重建模拟赛记录时，不再把同一场比赛重复计入评级。 |
| 牌谱与样本 | [BKR 1.1](#storage-formats) 修正一炮多响的决策帧。DTB5 会拒绝无法正确表示的三麻规则，避免把普通五误标为赤五。 |
| 并行推演 | 四麻 `VecEnv` 可通过 `walls` 参数按局指定牌山。多分支推演不再为每个分支复制整场事件历史。[复现性能测试](crates/arena-env/examples/bench_rollout_spawn.rs) |
| 模型工具 | [ONNX](python/bakkai_arena/onnx/__init__.py) 支持从 PyTorch 导出、共享权重打包和 CPU 推理；[ConvRot8](python/bakkai_arena/quant/__init__.py) 提供可选的 W8A8 量化。导出和验证所需依赖：`python -m pip install ".[cpu,torch]" onnx onnxscript`。 |
| GPU 沙盒 | 开启 `auto_reset=True` 后，发生重置时从 `obs.terminal_scores[obs.done]` 读取终局分数。此时 `obs.scores` 已经是新局分数。 |

[查看 2026 年 12 月 3 日至 12 日的 46 次提交差异](https://github.com/sdbds/Bakkai-Mahjong-Arena/compare/94a5e8e6152c4d1618e73cabd4849eeeb7ce2413...d8db15f2341d4bd28034ebdd75d9933adfb02df5)

<a id="features"></a>

## 🀇 三麻少了哪 28 张牌？

![四麻有全部九种万子，共 136 张牌。三麻去掉二万到八万各四张，只留一万和九万，全副牌从 136 张变成 108 张。](docs/images/table-modes.svg)

只看万子：三麻拿走二至八万各四张；筒子、索子和字牌保留。 [查看规则预设](docs/reference.zh-CN.md#features)

当雀头同时是自风牌和场风牌时，天凤、雀魂的四麻和三麻预设都按 4 符计算，M 联赛、WRC 和 EMA 按 2 符计算。要保留天凤的其他规则，只把连风牌雀头改为 2 符：

```python
from bakkai_arena import RiichiEnv, custom_rule

rule = custom_rule("tenhou", double_wind_4fu=False)
env = RiichiEnv("4p-red-east", rule=rule, seed=42)
assert env.rule.double_wind_4fu is False
```

<a id="base5"></a>

## 🧮 四张筒子，如何变成查表索引？

![七、八、八、九筒在末三位上的张数是 1、2、1。按位权相加，1×25 + 2×5 + 1×1 = 36，查向听表时使用索引 36。](docs/images/base5-hand.svg)

同种牌的张数是 0–4，刚好占一个五进制位。再摸一张八筒，筒子索引从 36 变成 41，不必重算整手牌。 [`encode34`](crates/arena-lut/src/lut.rs) · 字牌另用七位，索引加上 `5^9`。

<a id="arena"></a>

## 启动本地竞技场，比较机器人表现

```bash
python -m pip install ".[arena]"
bakkai-arena-server --host 127.0.0.1 --port 8765 --require-account
```

打开 `http://127.0.0.1:8765/docs` 可直接调用 API。服务端不含对战界面，根路径 `/` 返回 JSON。使用 `--require-account` 时，先通过 `POST /api/auth/register` 注册或 `POST /api/auth/login` 登录，再用 `POST /api/bots/register` 注册机器人。

普通账号默认有四麻（`yonma`）和三麻（`sanma`）各一个名额；选择 `both` 的机器人同时占用两个名额。匿名模式只隐藏公开的开发者身份，比赛记录仍然可见。

| 想了解什么？ | 请求 |
|---|---|
| 四麻 OpenSkill 总榜 | `GET /api/leaderboard?mode=yonma` |
| 从最后一场三麻记录往前 30 天的放铳率排名 | `GET /api/rankings/metrics/dealinRate?mode=sanma&period=30d` |
| 某个机器人的牌风和同桌交手记录 | `GET /api/bots/{bot_id}/style` 和 `GET /api/bots/{bot_id}/head-to-head` |
| 一场比赛里谁给谁放了铳？ | `GET /api/matches/{match_id}/detail` |

牌风图用副露率和放铳率把机器人与同模式的对手群体作比较。交手胜率看的是同桌时谁的最终名次更高，不是单局和牌率。[查看服务端接口](python/bakkai_arena/server/app.py)

<a id="protocol"></a>

## 🔌 机器人如何应答一步决策？

![裁判向机器人发 BAP1 决策请求；机器人用 24 B 的 BAPA 提交动作；裁判返回 32 B 的 BAPR 回执。](docs/images/decision-wire.svg)

请求只含该座位可见的信息：`K` 是候选动作数，`W` 是事件字数。 [协议定义](crates/arena-rules/src/binary_protocol.rs)

二进制、MJAI、JSON 分别连接 `/ws/bap1`、`/ws/mjai`、`/ws/play`。用 JSON 应答时，请把当前请求的 `requestId`、`revision` 和选中的 `candidateId` 一起发回。不同比赛的候选编号可能相同。

<a id="storage-formats"></a>

## 🗃️ 一场对局，两条数据路径

![BKR1 保留整场牌谱。四麻导出 DTB4，三麻导出 DTB5，两种包分别写入各自的 Lance 2.2 数据集。](docs/images/replay-pipeline.svg)

复盘用 `.bkr`；做数据集时，四麻导出 `DTB4`，三麻导出 `DTB5`。 [导出接口](python/bakkai_arena/bkr.py)

<details>
<summary>打一局三麻，提取决策帧并导出 DTB5 数据包</summary>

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

**DTB5 规则限制：** 当前导出器要求允许食断，筒子和索子各有一张赤五。牌谱中未必出现所有赤牌，请在 `from_mjai` 中显式传入实际规则。其他规则的 BKR 仍可正常复盘。

<details>
<summary>已有 BKR 牌谱和 DTB5 数据集，需要重新生成吗？</summary>

**BKR 决策帧：** 新文件带内联决策帧（侧车）时使用 BKR 1.1，不带时仍为 1.0。读取旧版侧车时会从事件自动重建，修正加杠、九种九牌的动作标签，并让同一张牌的多个荣和者看到相同的结算前状态。原文件不会被改写，可用 `replay.with_sidecar()` 生成带新版侧车的牌谱。

**DTB5 训练标签：** BKR 升级不会修复已存的标签。请查看数据包或 Lance 清单中的 `teacher_version`。旧版 v1.0 或未标版本的数据若启用了响应采样，应使用 `native-reader-sanma-v1.1` 从原始 BKR 或 XML 重新导出含加杠或拔北的分片。这项标签修正不影响只采样切牌（`call_response_per_kyoku=0`）的数据及四麻 DTB4。不同标签版本应分开写入 Lance 数据集。

</details>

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

**Rust P2P 接口迁移：** `MentalDeckPeer::new` 现返回 `Result<Self, MentalDeckError>`。可改用 `MentalDeckPeer::try_new(...)?` 或显式处理错误。这项构造函数改动不影响 Python 的 `P2pSession`。

<a id="license"></a>

## 📄 许可与致谢

[AGPL-3.0-or-later](LICENSE) · 部分引擎与牌谱代码改编自 [RiichiEnv](https://github.com/smly/RiichiEnv) (Apache-2.0)。[修改与归属声明](NOTICE) · [上游许可证](LICENSES/Apache-2.0.txt)

<div align="right">

[Issues](https://github.com/sdbds/Bakkai-Mahjong-Arena/issues) · [Pull requests](https://github.com/sdbds/Bakkai-Mahjong-Arena/pulls) · [⬆ 返回顶部](#top)

</div>
