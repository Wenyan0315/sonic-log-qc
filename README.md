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
| `ai4science/README.md` | 场景设计、物理机制、完整命令与结果解读 |
| `ai4science/PROGRESS.md` | 实验记录、消融、切分协议与已知问题 |

## 安装

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

基座默认使用 `Qwen/Qwen2.5-0.5B-Instruct`，首次运行按模型名自动下载。
已知权重已缓存时可加 `HF_HUB_OFFLINE=1` 避免联网等待；Hugging Face 访问受限时，
可先用 ModelScope 等镜像把基座下载到本地目录，再把 `--model` 指向该目录。

## 快速开始

从仓库 Release 取附件并解压到对应位置。**v0.2.0 起发布的是当前口径（mixed 切分 + 降方差配方）**；
旧 `v0.1.0`（`sonic-qc-v2b`，family 切分旧配方）保留，但数字不能再当现口径引用。

```bash
# 当前口径：mixed 切分合成数据（train/val/test/test_hard/test_ood）
tar -xzf data-ai4science-v2-mixed.tar.gz   # -> data/ai4science_v2_mixed/
# 当前口径：三 seed 的 lr1e-4 adapter（seed 42 / 123 / 2026）
tar -xzf adapter-sonic-qc-mixed-lr1e4.tar.gz  # -> checkpoints/sonic-qc-mixed-lr1e4-s{42,123,2026}/

# 旧口径（保留，仅作对照；结果见下方「旧配方」）
# tar -xzf adapter-sonic-qc-v2b.tar.gz
# tar -xzf data-ai4science-v2.tar.gz
```

```bash
# 1) 重新生成数据（可选，用于核对生成器与规则树，不需要 Release 数据集）
python ai4science/make_data.py --out-dir data/ai4science_v2_mixed \
  --split-mode mixed --hard-test --ood-test

# 2) 评估当前口径 adapter：clean test
HF_HUB_OFFLINE=1 python eval.py \
  --adapter checkpoints/sonic-qc-mixed-lr1e4-s42 \
  --val data/ai4science_v2_mixed/sonic_qc_val.jsonl \
  --data data/ai4science_v2_mixed/sonic_qc_test.jsonl \
  --output checkpoints/sonic-qc-mixed-lr1e4-s42/domain_eval.json \
  --temperature-output checkpoints/sonic-qc-mixed-lr1e4-s42/temperature.json

# 3) 单条观测卡演示
HF_HUB_OFFLINE=1 python ai4science/demo.py --adapter checkpoints/sonic-qc-mixed-lr1e4-s42
```

`--temperature-output` 必须显式传，否则会覆盖 adapter 目录里已发布的 `temperature.json`。
从头训练、hard/OOD 评估等完整命令见 `ai4science/README.md` 第 6 节。

## 结果（合成域）

**当前口径（v0.2.0 起）**：mixed 切分、0.5B、lr 1e-4 + warmup 10% + 固定 10 轮，三 seed：

| 口径 | clean | hard | OOD |
|---|---:|---:|---:|
| seed 42 | 1.0000 | 0.9603 | 1.0000 |
| seed 123 | 0.9484 | 0.8929 | 0.9484 |
| seed 2026 | 1.0000 | 0.8730 | 0.9722 |
| **均值 ± 标准差** | **0.9828 ± 0.0298** | **0.9087 ± 0.0458** | **0.9735 ± 0.0258** |
| 规则树（数值基线，mixed） | 0.9841 | 0.8651 | 0.9365 |

hard 均值 0.9087 高于规则树 0.8651，但这是同一 252 条 hard 上的配对点估计，最差 seed 只高约 2 条样本；
标准差降幅按指标为 clean 4.8×、hard 2.2×、OOD 5.3×；新配方抬高的是下限——旧配方最好的 s2026 hard
反而从 0.9405 降到 0.8730。逐 seed 配对、逐类召回、消融与失败分析见 `ai4science/PROGRESS.md`。

**旧配方（v0.1.0，family 切分，单 seed `sonic-qc-v2b`，仅作对照）**：

| 口径 | 规则树（数值基线） | LoRA 0.5B（family 切分，单 seed） |
|---|---:|---:|
| clean accuracy | 0.9929 | 0.9536 |
| clean macro-F1 | 0.9929 | 0.9540 |
| hard accuracy | 0.8964 | 0.7000 |
| hard macro-F1 | 0.9028 | 0.6704 |

mixed 切分旧配方（lr 2e-4 / 8 轮）三 seed 为 clean 0.9074 ± 0.1432、hard 0.8426 ± 0.0992；
仅换 seed 就能让 clean 在 0.74–0.99 之间摆动，所以单 seed 对比不构成结论。

## 边界

1. **不是现场结果**：数据是物理合成基准，指标必须标注「合成域」，不能当成生产验收。
2. **不替代反演**：模型不估计 Q、不做波形反演，只判断反演结果可不可信、为什么。
3. **温度和阈值必须按场景重标定**，不能跨 adapter / 跨场景复用。
4. **单 seed 不可引用**：同配置仅换 seed 方差就很大，模型/配置对比至少 3 seed 取均值±标准差。
5. **延迟**：本场景单条约 84 ms，高于 50 ms 目标，适合离线审核或异步分流，不承诺实时。

## 许可

- 代码：Apache-2.0，见 `LICENSE`。
- 合成数据集：CC BY 4.0，见 `DATA_LICENSE.md`。
- 基座 `Qwen/Qwen2.5-0.5B-Instruct` 遵循其上游许可。

文献来源与场景调研见 `ai4science/README.md` 第 1 节。
