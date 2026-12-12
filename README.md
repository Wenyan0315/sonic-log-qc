# sonic-log-qc

声波测井**衰减剖面可信度归因**：一个「打分而非生成」的轻量决策层基准。

给定一张声波测井观测卡，模型判断这条衰减剖面是否可信，并在 7 个候选槽位里给出原因：
A 几何扩散 / B 井眼 / C 仪器耦合 / D 首波拾取 / E 薄层散射 / F 正常 / G 多因素或证据不足。
物理反演本身仍由传统方法完成，模型只做质量诊断与分流；一次前向同时给出异常分数
（`1 - P(F)`）和归因，单条延迟几十毫秒。

这个仓库是**多场景泛化验证**的一个实例：同一套 A–G 受限 softmax 打分骨架，只换候选语义
即可迁移到新的观测域，不需要改训练与推理代码。

> 全部指标都是**合成域**结果；数据是按公开文献讨论的物理机制生成的观测卡，不是现场数据。

## 方法要点

- **打分而非生成**：只读模型在 prompt 之后「下一个 token」位置的 logits，在候选字母上做受限
  softmax，跳过自回归解码循环。
- **单 token 字母编码**：语义描述写在 prompt 里，标签只占一个词表位置，避免多 token 长度污染
  logit 比较。
- **三层职责分离**：打分层（`engine.py`）→ 校准层（温度，只在验证集上拟合）→ 分流层
  （`1 - P(F)` + 阈值）。
- **train/serve 同源**：训练、评估、演示共用 `prompts.build_prompt()`，杜绝 prompt 偏差。
- **训练只学标签位**：`train.py` 支持 completion-only 与「只在 A–G 上算 CE」两种损失，
  后者只投影末位位置，省掉全序列词表投影。

## 目录

| 文件 | 作用 |
|---|---|
| `engine.py` | 打分层：读首个 next-token logits + 受限 softmax |
| `prompts.py` | prompt 骨架（A–G 槽位约定，语义由场景 candidates 覆盖） |
| `train.py` | LoRA SFT 训练（completion-only / restricted loss） |
| `eval.py` | 评估：分类指标 + 温度校准 + 延迟压测 |
| `ai4science/` | 声波测井场景：数据生成器、规则树基线、演示、评估记录 |
| `ai4science/CASE_STUDY.md` | 对外叙事定稿合并稿（2026-12-05 模型版，以此为准） |
| `ai4science/CASE_STUDY_PART1.md` | 合并稿派生的只读拆分版（上），不单独编辑 |
| `ai4science/CASE_STUDY_PART2.md` | 合并稿派生的只读拆分版（下），不单独编辑 |
| `ai4science/README.md` | 场景设计、物理机制、完整命令与结果解读 |
| `ai4science/PROGRESS.md` | 实验记录、消融、切分协议与已知问题 |
| `ai4science/results/` | hard_v2 逐 adapter 结果与数据配比（小文件，不含权重） |

## 安装

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

基座默认使用 `Qwen/Qwen2.5-0.5B-Instruct`，首次运行按模型名自动下载。
已知权重已缓存时可加 `HF_HUB_OFFLINE=1` 避免联网等待；Hugging Face 访问受限时，
可先用 ModelScope 等镜像把基座下载到本地目录，再把 `--model` 指向该目录。

## 快速开始

从仓库 [Releases](https://github.com/Wenyan0315/sonic-log-qc/releases/latest) 取附件并解压到对应位置。
**v0.3.1 修正解压路径与 adapter 报错行为，v0.3.2–0.3.5 同步 CASE_STUDY 正文、hard_v2 归因与成对渲染结论；
这些补丁都不改模型、数据与指标。**

| 附件 | 解压后 |
|---|---|
| `data-ai4science-v2-mixed.tar.gz` | `data/ai4science_v2_mixed/` |
| `adapter-sonic-qc-mixed-lr1e4.tar.gz` | `checkpoints/sonic-qc-mixed-lr1e4-s{42,123,2026}/` |
| `adapter-sonic-qc-mixed-lr1e4-1.5b.tar.gz` | `checkpoints/sonic-qc-mixed-lr1e4-1.5b-s42/` |

三个包都带一层顶层目录，必须先建父目录再用 `-C` 解压，否则文件会散落到仓库根目录：

```bash
mkdir -p data checkpoints

# 当前口径：mixed 切分合成数据（train/val/test/test_hard/test_ood + hard_v2）
tar -xzf data-ai4science-v2-mixed.tar.gz -C data

# 当前口径：三 seed 的 lr1e-4 adapter（seed 42 / 123 / 2026，含 hard_v2_light.json）
tar -xzf adapter-sonic-qc-mixed-lr1e4.tar.gz -C checkpoints

# 1.5B seed42 定向 adapter（C 类容量对照；seed123 仅正文引用，未随附件发布）
tar -xzf adapter-sonic-qc-mixed-lr1e4-1.5b.tar.gz -C checkpoints

# 旧口径（保留，仅作对照；结果见下方「旧配方」）
# mkdir -p data checkpoints
# tar -xzf adapter-sonic-qc-v2b.tar.gz -C checkpoints
# tar -xzf data-ai4science-v2.tar.gz -C data
```

解压后自检：

```bash
test -f data/ai4science_v2_mixed/sonic_qc_test.jsonl
test -f checkpoints/sonic-qc-mixed-lr1e4-s42/adapter_config.json
test -f checkpoints/sonic-qc-mixed-lr1e4-1.5b-s42/adapter_config.json
```

```bash
# 1) 重新生成数据（可选，用于核对生成器与规则树，不需要 Release 数据集）
python ai4science/make_data.py --out-dir data/ai4science_v2_mixed \
  --split-mode mixed --hard-test --ood-test

# 2) 只生成 hard_v2（不重写其它 split；用于核对 F/G 缺失配比与规则树）
python ai4science/make_data.py --out-dir data/ai4science_v2_mixed \
  --split-mode mixed --hard-v2

# 3) 评估当前口径 adapter：clean test（输出到独立 runs/，不写 adapter 目录）
# 首次运行需要下载基座；基座已缓存时可加 HF_HUB_OFFLINE=1
python eval.py \
  --adapter checkpoints/sonic-qc-mixed-lr1e4-s42 \
  --val data/ai4science_v2_mixed/sonic_qc_val.jsonl \
  --data data/ai4science_v2_mixed/sonic_qc_test.jsonl \
  --output runs/sonic-qc-mixed-lr1e4-s42/domain_eval.json \
  --temperature-output runs/sonic-qc-mixed-lr1e4-s42/temperature.json

# 4) 单条观测卡演示
python ai4science/demo.py --adapter checkpoints/sonic-qc-mixed-lr1e4-s42
```

`eval.py` 在 `--adapter` 目录缺失时直接报错并给出解压命令，不会静默退回基座；
`--output` / `--temperature-output` 拒绝覆盖已存在文件（包括 adapter 目录里已发布的
`eval.json`、`temperature.json`），重跑时请换一个独立的 `runs/<run-name>/`。
从头训练、hard/OOD 评估等完整命令见 `ai4science/README.md` 第 6 节。

## 结果（合成域）

**当前口径（v0.2.0 起）**：mixed 切分、0.5B、lr 1e-4 + warmup 10% + 固定 10 轮，三 seed：

**mixed 切分（训练已见全部 6 族；不是 held-out family 泛化）**

| 口径 | clean | hard | OOD |
|---|---:|---:|---:|
| seed 42 | 1.0000 | 0.9603 | 1.0000 |
| seed 123 | 0.9484 | 0.8929 | 0.9484 |
| seed 2026 | 1.0000 | 0.8730 | 0.9722 |
| **均值 ± 标准差** | **0.9828 ± 0.0298** | **0.9087 ± 0.0458** | **0.9735 ± 0.0258** |
| 规则树（数值基线，mixed） | 0.9841 | 0.8651 | 0.9365 |

同一配方按 family 切分重训（seed 42）后 clean 0.8929 / hard 0.7750 / hard_v2 0.7607，
均低于同族规则树（0.9929 / 0.8964 / 0.8964）；0.9603 只是 mixed 口径，不能当跨族泛化。

hard 均值 0.9087 高于规则树 0.8651，但这是同一 252 条 hard 上的配对点估计，最差 seed 只高约 2 条样本；
标准差降幅按指标为 clean 4.8×、hard 2.2×、OOD 5.3×。新配方两端都升：下限 0.7421→0.8730，
上限 0.9405→0.9603；但 s2026 自身仍从 0.9405 回落到 0.8730，所以是收缩分布，不是每个 seed 都变好。
逐 seed 配对、逐类召回、消融与失败分析见 `ai4science/PROGRESS.md`。

v0.2.0 的 mixed 口径 seed42 锚点（hard 0.9603、C 26/36）做过一次受控复跑：252 条预测逐条相同，
两份 `train_log.csv` 的 loss/acc/F1 逐位一致，只有墙钟列不同；未开 deterministic，
MPS kernel 仍有非确定性，只能说明这次复跑稳定，不能写成流水线完全确定。

**hard_v2（2026-12-05，测试侧配对）**：A–E 与原 hard 逐条相同，仅让 F/G 各 36 条中的 12 条也缺字段。
设计意图是堵「有未记录 ⇒ 不是 F」这条捷径；2×2 消融显示真正起作用的是 F 的 0.0 kHz 标记（见下）。
规则树在 hard_v2 上仍是 0.8651。

| 口径 | hard | hard_v2 | Δ(pp) | 新增缺失 F 中丢失 F |
|---|---:|---:|---:|---:|
| 0.5B seed 42 | 0.9603 | 0.9444 | −1.59 | 3/12 |
| 0.5B seed 123 | 0.8929 | 0.8770 | −1.59 | 4/12 |
| 0.5B seed 2026 | 0.8730 | 0.8532 | −1.98 | 3/12 |
| **0.5B 均值** | **0.9087** | **0.8915** | **−1.72** | **3.33/12** |
| 1.5B seed 42（定向；seed123 仅 hard/C，无 hard_v2） | 0.8730 | 0.8690 | −0.40 | 0/12 |

- 0.5B 三 seed 均值 0.8915 仍高于规则树 0.8651（+2.64pp），但最差 seed 0.8532 已低于规则树 1.19pp：
  **「hard 首次超过规则树」只在 mixed 均值口径成立；family 切分重训后 hard 0.7750、hard_v2 0.7607，
  均低于同族规则树 0.8964。**
- 12 条新缺失的 F 中，三个 seed 平均丢 3.33 条，F 召回从 1.000 降到 0.907；只加「未记录」、
  保留 0.0 kHz 时 F 召回仍为 1.000，只去掉 0.0 kHz 时降到 0.287。旧 hard 里约 1.2–1.6pp
  的分数由「F 始终显示 0.0 kHz」保护出来。完整字段层准确率几乎不动（0.942→0.939），配对成立。
- hard_v2 只改测试侧，训练侧缺失分布未变；逐 seed 明细与局限见 `ai4science/PROGRESS.md`，
  原始结果在 `ai4science/results/`。

**1.5B 定向验证（两 seed，非规模结论）**：bf16、bs2×accum8、max_len 560；发布版 0.5B adapter
为 fp32 配方，直接对照不是同口径。hard_v2 仅 seed42 有历史结果（0.8690）。C 类：1.5B 两 seed 为
26/36、17/36（acc 0.8730 / 0.8413，均值 21.5、最差 17，区间 17–26）；0.5B 三 seed 为 11/24/21
（均值 18.67，sd 6.81）。只换精度到 fp32 的那组补到三 seed：31/13/25（acc 0.9484 / 0.7698 / 0.9008），
均值 23.0、sd 9.17、最差 13；31 只是方差上沿，13–31 与 1.5B 的 17–26 重叠。精度与容量的效应
同量级，都被 seed 方差支配；不能从这组对照判断容量是或不是瓶颈，也不能把精度写成主要杠杆。
1.5B 不扩三 seed 是成本权衡。
该 adapter 的 `adapter_config.json` 记录了本地基座路径；外部复现时用
`--model Qwen/Qwen2.5-1.5B-Instruct` 覆盖即可。

**family hard 复核**：family hard 40 条（与 mixed hard 无文本重叠）仍是每 seed 15/23/28、
翻转 17/40，失败去向按 seed 系统复现（seed 42 退回 G、seed 123 改判 D），说明翻转面不是
单批样本的伪影。family clean 的 40 条三 seed 全对，但训练时已见过全部模板族，clean 与 hard
都不是 held-out，40/40 不能作为跨族泛化证据；按 family 切分重训（seed 42）后 clean 0.8929 /
hard 0.7750 / hard_v2 0.7607，均低于同族规则树（0.9929 / 0.8964 / 0.8964）；损失集中在 B-0
一个族（hard 2/40），剔除后 0.8958，与规则树同量级。机制候选是同族内渲染未覆盖（散文段 vs
训练集里的 bullet/方括号/markdown），不是「没见过族」本身。给这一族补 40 条同渲染的新观测、
同配方同 seed 重训后，B-0 召回从 14/40、2/40、2/40 回到 40/40、28/40、28/40（同批留出族量级），
同族渲染覆盖是可修复的；但同一次重训把 C/D/G 一起打坏（hard 上 C 28/40→0/40、D 1.000→0.075、
G 0.975→0.300），三集合反而低 23.2–29.3pp（best val macro-F1 0.6459），所以只能写「渲染覆盖缺口可补」，
不能说这是干净可用的修复。
**只改渲染不改数值的配对诊断（2026-12-12）**：训练集仍 1120 条，只把 B 族 40 行（B-1..B-4 各 10 条）
换成 B-0 散文段，base/render 各 3 seed。三 seed 均值 clean 0.7476→0.9238、hard 0.6798→0.8012、
hard_v2 0.6631→0.7917；B 召回 0.03–0.35→0.62–1.00，是唯一三集合同向受益的族；仍低于同族规则树
6.9–10.5pp。同一批 checkpoint 的逐 epoch 复评显示，hard 上 D 的 0.883→0.667 是**选中轮伪影**
（同 epoch 对比只剩 −0.8pp（ep8）/−5.0pp（ep10）；render-s123 选中 ep5 时 D=0.40，ep8 为 0.88），
G 的 32–35pp 则跨 epoch 稳定、全部来自 seed 123（三集合全 10 轮 G≤0.23；seed 42/2026 在 ep8 为
1.00/0.97）。同 seed 重跑在 epoch-1 逐位复现（loss 2.1101、两个 checkpoint sha256 相同），
所以「重复运行」不能区分那次增广的拟合盆地混杂。
**G-5 只改渲染同法对照（seed 123 单 seed）**：40 条 G 训练行（G-0..G-3 各 10 条）换成 G-5【】渲染，
观测/标签/条数不变。G 召回 0.025/0.05/0.025 → 1.000/1.000/1.000（三集合 40/40），val 上另一种写法
（G-4）也从 0.15 抬到 0.80；但 G 同时成了吸引子（G 精确率 clean 0.506、hard 0.385，C→G 27、B→G 25），
代价落在 B（val 0.925→0.000，test clean B 0.25、hard 0.025，B→G 26/25）。
总分 0.8464 / 0.6500 / 0.6357，仍差同族规则树 14.7 / 24.6 / 26.1pp。因此单族渲染覆盖是**目标族的
定向修复**（B、G 两例都成立），会整体重排类别边界（B 修好→D 让步；G 修好→B 塌缩），不是整体修复，
也不能当跨族/跨渲染泛化证据。

**旧配方（v0.1.0，family 切分，单 seed `sonic-qc-v2b`，仅作对照）**：

| 口径 | 规则树（数值基线） | LoRA 0.5B（family 切分，单 seed） |
|---|---:|---:|
| clean accuracy | 0.9929 | 0.9536 |
| clean macro-F1 | 0.9929 | 0.9540 |
| hard accuracy | 0.8964 | 0.7000 |
| hard macro-F1 | 0.9028 | 0.6704 |

mixed 切分旧配方（lr 2e-4 / 8 轮）三 seed 为 clean 0.9074 ± 0.1432、hard 0.8426 ± 0.0992；
仅换 seed 就能让 clean 在 0.74–0.99 之间摆动，所以单 seed 对比不构成结论。

## CASE_STUDY

对外叙事定稿位于 [ai4science/CASE_STUDY.md](ai4science/CASE_STUDY.md)（2026-12-05 模型版合并稿）。
它以「订单的异常识别与归因」为主线，把声波测井当作形状相同、内容不同的泛化验证；
**合并稿是唯一权威正文，v0.3.2 起与本地版本逐字一致。**
[ai4science/CASE_STUDY_PART1.md](ai4science/CASE_STUDY_PART1.md) /
[ai4science/CASE_STUDY_PART2.md](ai4science/CASE_STUDY_PART2.md) 是由合并稿派生的只读拆分版，
内容与数字口径与合并稿一致；修改时先改合并稿再重新派生，不要单独编辑拆分版。
数字口径以本 README、`ai4science/PROGRESS.md` 与 `ai4science/results/` 为准，冲突时以产物为准。
v0.3.5 之后的 CASE_STUDY 文本更正（如 C 段 fp32 三 seed 容量对照、hard_v2 归因）
直接提交 main，不单独发版；这些更正只动文档，模型与数据未变。

## 版本关系

| 版本 | 内容 | 口径 |
|---|---|---|
| v0.1.0 | `sonic-qc-v2b` + `data-ai4science-v2` | family 切分、lr 2e-4 / 8 轮、单 seed；仅作 legacy 对照 |
| v0.2.0 | mixed 数据 + 0.5B lr1e-4 三 seed adapter | mixed 切分；clean 0.9828±0.0298 / hard 0.9087±0.0458 / OOD 0.9735±0.0258 |
| v0.3.0 | 新增 hard_v2 数据与配对结果、1.5B 定向 adapter、CASE_STUDY | 沿用 v0.2.0 模型与数据；头条 clean/hard/OOD 不变 |
| v0.3.1 | 文档与可复现性补丁：修正 quickstart 解压路径、adapter 缺失显式报错、评估输出独立化 | 与 v0.3.0 相同；模型/数据/指标未变 |
| v0.3.2 | CASE_STUDY 正文同步：更新为本地 2026-12-05 合并稿，并纳入派生只读拆分版 | 与 v0.3.1 相同；模型/数据/指标未变 |
| v0.3.3 | CASE_STUDY 更正：hard_v2 的 2×2 消融否证「通用捷径」，归因改为失去 0.0 kHz 标记 | 与 v0.3.2 相同；模型/数据/指标未变 |
| v0.3.4 | ai4science/README 与 PROGRESS 同步 2×2 口径：hard_v2 的 F 下降来自失去 0.0 kHz 标记 | 与 v0.3.3 相同；模型/数据/指标未变 |
| v0.3.5 | 文档更正：成对渲染对照明确 0.9929 不是跨渲染泛化，真正留出渲染读数 1.0000→0.9679 | 与 v0.3.4 相同；模型/数据/指标未变 |

v0.3.5 不重训、不改数据与 adapter，只同步成对渲染对照结论：`0.9929` 是同分布（已见渲染）读数，
family-trained v2b 的同渲染 **1.0000** → 跨渲染 **0.9679（−3.21pp）**，原 family test 0.9536，
可支撑的跨渲染泛化约 **0.968**；mixed 模型的同/跨渲染差约 0（0.9929 vs 0.9928）。
v0.3.4 及更早的结论继续有效。

v0.3.2 不重训、不改数据与 adapter，只同步 `CASE_STUDY.md` 正文、新增 `CASE_STUDY_PART1.md` /
`CASE_STUDY_PART2.md` 两个派生只读拆分版，并更新分发说明；v0.3.1 的可复现性修正继续有效。

v0.3.1 不重训、不改数据与 adapter，只改文档、`eval.py` 与 `demo.py` 的输入校验和输出路径；
v0.3.0 的 hard_v2 读数与三 seed 头条继续有效。

v0.3.0 不重训、不改 v0.2.0 的三个 0.5B adapter；新增的是测试侧 hard_v2、对应结果文件与 1.5B 定向产物。
hard_v2 只动测试侧，训练侧的缺失分布仍未对齐，因此 0.8915 不是「重训后的新头条」，而是同一批 adapter
在更严测试集上的配对读数。

## 边界

1. **不是现场结果**：数据是物理合成基准，指标必须标注「合成域」，不能当成生产验收。
2. **不替代反演**：模型不估计 Q、不做波形反演，只判断反演结果可不可信、为什么。
3. **温度和阈值必须按场景重标定**，不能跨 adapter / 跨场景复用。
4. **单 seed 不可引用**：同配置仅换 seed 方差就很大，模型/配置对比至少 3 seed 取均值±标准差。
5. **延迟**：本场景单条约 84 ms，高于 50 ms 目标，适合离线审核或异步分流，不承诺实时。

## 许可

- 代码：Apache-2.0，见 `LICENSE`。
- 合成数据集：CC BY 4.0，见 `DATA_LICENSE.md`。
- 基座 `Qwen/Qwen2.5-0.5B-Instruct` 与 1.5B 定向对照使用的 `Qwen/Qwen2.5-1.5B-Instruct` 遵循其上游许可。

文献来源与场景调研见 `ai4science/README.md` 第 1 节。
