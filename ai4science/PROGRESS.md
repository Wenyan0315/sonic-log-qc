# 当前进度（可续跑）

- 更新时间：2026-12-03 21:45（Asia/Shanghai）
- 状态：**v2 基准有效；family 切分低分主要来自跨渲染协议。mixed 切分降方差配方（lr 1e-4 + warmup 10% + 10 轮）
  三 seed 为 clean 0.9828±0.0298、hard 0.9087±0.0458、OOD 0.9735±0.0258；hard 均值首次超过规则树 0.8651，
  但标准差降幅按指标分别为 clean 4.8×、hard 2.2×、OOD 5.3×，且旧配方最好的 seed 反而回退。
  1.5B 单 seed 定向验证（看 hard C 类）进行中，尚无 hard 产物。**
- 场景基础：1997–2000 年声波衰减/波形反演论文。

## 已完成

1. 文献调研（详见 `README.md`）：
   - 1991 中文论文《测井资料煤层分析方法的研究》；
   - 1997 GJI、1998 Geophysics、1998 SEG、1999 SEG、2000 Geophysics、2000 GRL。
2. 场景与七槽位：声波测井衰减剖面可信度归因（A 几何扩散 / B 井眼 / C 仪器耦合 / D 首波拾取 / E 薄层散射 / F 正常 / G OTHER）。
3. 合成数据（`data/ai4science/`，`data/` 已被 gitignore）：
   - `sonic_qc_train.jsonl` 840 条
   - `sonic_qc_val.jsonl` 168 条
   - `sonic_qc_test.jsonl` 336 条
   - `sonic_qc_test_hard.jsonl` 336 条
   - `stats.json`：切分统计 + 规则树基线
4. 规则树基线（只读 `meta` 数值，不是模型结果）：
   - 干净 test：accuracy 1.0000，macro-F1 1.0000（生成器逆函数，仅作标签自洽检查）
   - hard test：accuracy 0.7411，macro-F1 0.7587
5. 代码：
   - `ai4science/make_data.py`：物理合成数据 + 规则树
   - `ai4science/candidates.json`：A–G 候选
   - `ai4science/demo.py`：单条观测卡演示
6. 零样本评估：
   - 已尝试在干净 test 上运行 `eval.py`；
   - 进程结束但**没有写出** `checkpoints/sonic_qc_zero_shot.json`，未得到可用指标；
   - 数据与 adapter 未受影响，明天直接重跑即可（原因未确认，不需要排查数据）。

## 2026-11-30 评估结果（全部为合成域结果）

| 实验 | 数据 | accuracy | macro-F1 | 异常 AUROC |
|---|---|---:|---:|---:|
| 零样本（通用域 adapter / v2-restricted） | clean test | 0.1429 | 0.0483 | 1.0000 |
| 零样本（通用域 adapter / v2-restricted） | hard test | 0.1429 | 0.0485 | 0.9991 |
| 微调 sonic-qc | clean test | 1.0000 | 1.0000 | 1.0000 |
| 微调 sonic-qc | hard test | 1.0000 | 1.0000 | 1.0000 |
| 微调 sonic-qc | 去线索 clean test | 0.1429 | 0.0357 | 0.3915 |
| 微调 sonic-qc | 去线索 hard test | 0.1429 | 0.0357 | 0.3927 |
| 规则树（数值阈值） | hard test | 0.7411 | 0.7587 | — |

### 去线索消融怎么做的

用同一随机种子重新生成同一条样本，保留全部数值字段，只做三件事：

1. `spec` 换成中性句「频谱单峰，主频稳定」；
2. `extra`（补充句）换成「记录已归档」；
3. `note`（备注）换成「无。」。

即：把生成器写在文本里的**结论性机制描述**去掉，只留现场可观测的数值。样本数量与切分不变（val 168 / test 336）。

### 结论

- 干净/hard 上的 1.0 **不是**数值推理：去掉机制描述句后，模型对所有异常样本都判 F，macro-F1 0.0357；
- 异常 AUROC 从 1.0 掉到 0.39（低于随机），说明模型没有从数值里识别出「不正常」；
- 原因在数据设计：`extra` / 备注写的是「井壁附近能量泄漏明显」「首波误拾跳变」「频谱出现周期性陷波」「无法区分主因」这类**结论**，不是原始观测；模型学的是这些句子到标签的映射；
- 规则树只读 `meta` 数值，hard 仍能到 0.7587，说明数值里确有可分信号；问题在文本基准的写法，不在物理机制本身。

### 建议的下一步（未执行）

1. **重做 v2 文本基准**：`extra` 只写原始观测量（如迟到波能量比、陷波频率、缺失道号），不写「泄漏」「误拾」「无法区分」等结论词；备注只用随机干扰项；
2. 在 v2 上重跑零样本与微调，按同一口径对比规则树；预计 0.5B 会明显下降，那才是真实的能力读数；
3. 若 v2 仍失败：优先「数值特征 + 规则/小模型」或换更大模型，不做蒸馏（无可靠 teacher）；
4. 延迟：本场景 prompt 约 450–484 token，mean 71–78 ms、p99 76–88 ms，超过 50 ms 目标；要么接受该场景单独放宽，要么压缩候选语义。

### 独立评审补充（2026-11-30）

- 与去线索消融结论一致：一个只看固定短语的关键词规则在 clean test 得 0.9702、hard test 得 0.9821；
  独立评审 agent 的完整规则可达 1.0。微调后的 1.0 不是数值推理。
- 具体物理问题（v2 一并修）：
  1. D 的 6–26 us 在 10 kHz 下只有 0.06–0.25 周期，不能直接叫周波跳跃；应改成双模态（子周期误拾 + 50–150 us 真跳周）。
  2. A 的“30 m 内速度变化 <2.5%”不足以解释 Q 偏差 25–65%；应改成参考速度失配（如 Vref 与 Vs 差 5–15%）。
  3. E 的陷波间距未按 Δf≈Vs/(2h) 计算，和卡片厚度/速度脱钩。
  4. G 的样本是 A–E 的组合，候选却写“以上都不匹配”；应改为“多因素叠加、主因不可分”。
  5. B 有部分碳酸盐岩井径扩大、F 有 Qs<25 的高固有衰减；v2 需限制 B 的岩性或明示“固有衰减高低不算异常”。
- v2 修订后先让独立 agent 复评，再跑模型零样本；当前 hard 0.7587 仍只作数值规则参照。

## v2 重做状态（2026-11-30）

- 数据：`data/ai4science_v2/`，train 1120 / val 280 / test 280 / hard 280。
- 设计：固定字段卡；A–E 不再有唯一结论句；G 改为“多因素叠加、主因不可分”；D 双模态（子周期 + 真跳周）；A 用参考速度失配；E 用 Δf=Vs/(2h)；F 明示“固有衰减高低不算异常”。
- 规则树：clean test accuracy 0.9929 / macro-F1 0.9929；hard test accuracy 0.8964 / macro-F1 0.9028。
- 旧短语关键词检查：v1 的“泄漏/误拾/无法区分”等结论词在 v2 卡中 0 命中。
- 待办：零样本/微调已重跑，结论见下方「v2 微调与诊断」；该轮诊断的 2 轮 0.0 结论已被 8 轮重训更正（见下节）。
- v2 零样本（通用域 adapter，未随仓库发布）：clean accuracy 0.1429 / macro-F1 0.0419 / AUROC 0.5665；hard 0.1429 / 0.0404 / AUROC 0.5959；平均延迟 83.6 ms。模型几乎全判 F。
- v1 的 1.0 / 去线索 0.0357 只作历史泄漏证据，不再作为模型结果。

## v2 微调与诊断（2026-11-30 21:40）

> **更正（2026-11-30 22:05）**：本节“0.0 / 能力失败”的结论来自只跑 2 轮的欠训练 adapter。
> 同样配置跑满 8 轮后，val macro-F1 0.8977、clean test 0.9540、hard test 0.6704（见下节）。
> 2 轮时 loss 仍高于随机基线 ln7≈1.946，不能据此判断模型能力上限。

### 训练结果（合成域）

- 配置与 README 6.3 一致：Qwen2.5-0.5B-Instruct + LoRA r=16/α=32，lr 2e-4，bs 8×accum 2，
  `--loss restricted --balance-by label --max-len 640`，跑满 2 epoch（临时训练脚本，
  产物 `checkpoints/sonic-qc-v2-last/`）。
- train loss：epoch 1 = 1.9871，epoch 2 = 1.6174（7 类随机基线 ln7 ≈ 1.946）。
- val accuracy / macro-F1：两轮都是 **0.0**；此前 `checkpoints/sonic-qc-v2` 的 3-epoch 早停跑也是两轮 0.0。
- 最终 adapter 在 test 上的正式口径（`checkpoints/sonic-qc-v2-last/light_eval.json`，
  与 `eval.py` 同指标，温度在 val 上拟合到搜索上界 4.0）：

| 数据 | accuracy | macro-F1 | 异常 AUROC | NLL（校准后） | ECE（校准后） |
|---|---:|---:|---:|---:|---:|
| clean test | 0.0 | 0.0 | 0.2710 | 2.4141 | 0.1991 |
| test_hard | 0.0 | 0.0 | 0.2876 | 2.4302 | 0.1978 |

- 注意：val 上拟合的异常阈值 0.7075 把 280/280 条全判异常，二分类 F1=0.9231 是**退化值**；
  AUROC 0.27/0.29 低于随机，说明异常分数排序是反的。

### 为什么不是“又一个泄漏”

1. adapter 权重非零（336 个张量，lora_B 范数 0.07–0.42），不是没训练。
2. 同一 adapter 在训练族 35 条上只对 13 条（0.371），在 val 族 35 条上 0/35；
   预测是“按 gold 稳定落到某个错误字母”的置换，不是随机噪声。
3. 把卡片里的数字全部替换成 0：21 条 val 中 12 条预测改变，候选 logit margin 从约 6 降到约 1.3，
   说明模型确实在读数字，只是学到的映射不对。
4. 最小区分实验（只学 A vs F，均衡 batch、均衡 val，lr 1e-4 跑 80 步）：
   训练 loss 降到 0.5（能拟合训练族），但 val 上 40 个 A 全判 F、40 个 F 全判 A，**整体反转**。
5. 数据侧没有反转：A 的 `vref_err` 在 train/val/test 都是 6%–16%，F 都是 0%–2%；
   规则树在 val 上 0.9893。数值信号存在，0.5B 没学到可迁移的关系型阈值。

### 结论

- v2 消除了 v1 的结论词泄漏；微调后的 0.0 不是“文本线索失效”，而是**模型能力/输入格式的失败**：
  关系型阈值（Vref vs Vs、井径−钻头、偏心/增益×振幅偏差）在 530 token 的数值卡上没有学出来；
  单字段阈值（E 的陷波、F/D 的一部分）在训练族上能看到局部学会（E 5/5、F 4/5），但不能迁移到新模板族。
- 当前留出协议（每个标签留出一个没见过的模板族）是刻意的鲁棒性测试，比真实部署更严；
  但即使在这个协议下，规则树仍有 0.9028，说明基准本身没有坏，是模型不够。
- 结论与 README 第 8 节的预案一致：**不蒸馏，优先“数值特征 + 规则/小模型”**；
  若坚持用语言模型，需要压缩输入（结构化数值/短卡）或换更大模型，并补一套 in-distribution 协议。

## v2 8 轮重训结果（2026-11-30 22:05，合成域）

### 训练

```bash
HF_HUB_OFFLINE=1 .venv/bin/python train.py \
  --train data/ai4science_v2/sonic_qc_train.jsonl \
  --val data/ai4science_v2/sonic_qc_val.jsonl \
  --output-dir checkpoints/sonic-qc-v2b \
  --log checkpoints/sonic-qc-v2b/train_log.csv \
  --epochs 8 --patience 4 --batch-size 8 --grad-accum 2 \
  --max-len 640 --loss restricted --balance-by label --lr 2e-4 --seed 42
```

- 8 轮全部跑满；train loss 2.0009 → 0.0000；val macro-F1 0.0（ep1）→ 0.1517（ep2）→ 0.6433（ep3）→ 0.7582（ep4）→ 0.8779（ep5）→ 0.8868（ep6）→ 0.8941（ep7）→ **0.8977（ep8）**。
- 这说明 2 轮时的 0.0 是欠训练，不是能力上限；`sonic-qc-v2` 与 `sonic-qc-v2-last` 都停在了学习开始之前。

### 测试结果

| 口径 | 规则树 | v2b LoRA（8 轮） | 零样本 通用域 adapter |
|---|---:|---:|---:|
| clean accuracy | 0.9929 | 0.9536 | 0.1429 |
| clean macro-F1 | 0.9929 | 0.9540 | 0.0419 |
| hard accuracy | 0.8964 | 0.7000 | 0.1429 |
| hard macro-F1 | 0.9028 | 0.6704 | 0.0404 |
| hard 异常 AUROC | — | 0.9996 | 0.5959 |
| 延迟 mean（clean / hard） | — | 84.1 / 83.9 ms | 83.6 ms |

- clean 各类 F1：A 1.000 / B 0.919 / C 0.962 / D 0.988 / E 0.975 / F 0.988 / G 0.847。
- hard 各类 F1：A 0.919 / B 0.140 / C 0.625 / D 0.909 / E 0.783 / F 0.784 / G 0.533。
- hard 混淆（gold → pred，各 40 条）：B 24 判 G、13 判 F，只对 3；C 13 判 G、6 判 D；E 11 判 G；A 6 判 F；G 32 对、4 判 C、2 判 E、2 判 F。
- 主要塌缩方向是「缺失次级字段 / 近阈值 → G 或 F」：例如“井径 未记录”时，模型没有用 Qs^-1 标准差与相干度兜底，而是倾向 G。

### 结论

- v2 上 0.5B 确实学到了数值模式（clean 0.954，不是 v1 的 1.0 捷径），但仍低于规则树；
- hard 掉到 0.670：对缺失字段、近阈值、双机制不鲁棒，过度使用 G；
- 异常识别仍强（hard AUROC 0.9996），但阈值附近漏 17/240 条异常；
- 温度 1.81 在 clean test 上反而让 NLL 0.105→0.139、ECE 0.022→0.050 变差（val 0.900 低于 test 0.954）；hard 上 ECE 0.197→0.129。温度只在同分布 val 上可靠；
- hard 是分布外压力集，模型只在 clean 上训练；0.670 是当前协议读数，不是模型上限，但已足以说明“靠 0.5B 主判归因”不稳。

### 定位建议（未执行）

1. 本域主判用「数值特征 + 规则」，0.5B 只做解释/兜底；规则树 hard 0.9028 是当前最可靠的参照；
2. 若坚持模型主判：把缺失字段、近阈值、双机制样本加入训练集（而不只做测试），并压缩输入为结构化数值；
3. 跨域仍不可零样本插拔：每域需要独立 adapter、温度与阈值；通用层只保留接口、F 槽口径和评估协议；
4. 延迟 84 ms、p99 88 ms，超 50 ms 目标；需接受场景放宽或压缩候选/卡片。

## 参数消融与 train_log 说明（2026-12-01 00:50）

### train_log.csv 为什么看起来“0 / 0 / epoch 8”

- `train.py` 用 `open(args.log, "w")` 写 CSV，**每次启动都会清空**。
- `checkpoints/train_log.csv`（2 行，val 0/0）是 20:42 的 2-epoch 短跑；`checkpoints/sonic-qc-v2b/train_log.csv`
  （8 行，val 0 → 0.8977）是另一次 run，配置在 `checkpoints/sonic-qc-v2b/run_config.json`。
- 所以不是中途重启/换配置，是两条独立日志；2-epoch 日志只能说明欠训练。

### 1.5B（第 4 轮 best；第 5 轮震荡后停止）

- 配置差异：1.5B fp32+bs8 会把进程内存顶到 49G 导致系统卡死，改用
  `--dtype bf16 --amp bf16 --batch-size 2 --grad-accum 8 --max-len 560`（有效 batch 16、lr/数据/损失/seed 不变）。
- val：ep1 0.275 / ep2 0.7357 / ep3 0.7857 / ep4 0.7964；ep5 跌到 0.3964（bf16 训练震荡）。
- ep4 测试：clean 0.7250 / macro-F1 0.7008；hard 0.5786 / 0.5505。
- **hard B 召回 0.825（0.5B 0.075），但 B 精确率 0.418；C F1 0.000、G 0.250。**
- 读法：参数量确实把 B 召回拉起来，但模型把大量样本推向 B，C/G 被牺牲；且只跑到 ep4，不是收敛值。

### 3B（本轮为 family 切分，已跑完）

- `models/Qwen2.5-3B-Instruct`，`--dtype bf16 --batch-size 1 --grad-accum 16 --max-len 560 --epochs 3`。
- train loss 1.83 → 0.51 → 0.21（单调下降），val acc 0.625 → 0.554 → 0.507（单调下降）→ 过拟合训练族渲染。
- hard 测试（epoch 1 best）：acc 0.3429 / macro-F1 0.2720 / AUROC 0.8221；
  逐类 recall A 0.975 / B 0.675 / C 0.125 / D 0.625 / E 0 / F 0 / G 0。
- 混淆矩阵：40 条 F 全判 A，40 条 E 全判 G，C 有 29/40 判 A —— 塌到少数类。

### LoRA rank=64（family 切分，已跑完）

- 0.5B、r=64，其余同 v2b 配置；val 见顶于 ep4 0.7857，train loss 到 0.0002。
- clean 0.6286 / macro-F1 0.5630；hard 0.5179 / 0.4556；clean A 召回 0.0、C 召回 0.0。
- 结论：在 1120 条数据上提高 rank 只会加速记忆训练族渲染，**不作为改进方向**。

### 关键数值前置 CoT（family 切分，已跑完）

- `data/ai4science_v2_cot/`（卡片末尾追加只复述原始数字的“关键数值”行）。
- val：0.0 → 0.0357 → 0.4000 → 0.2821 → 0.3536 → 0.3214 → 0.32（8 轮早停）。
- 结论：**无效**。信息重复 + 序列变长，0.5B 反而更差。

### 3B 小学习率（lr 5e-5）

- 未完成；`checkpoints/sonic-qc-v2-3b-lr5e5/` 只有加载日志。

## 切分协议与多 seed 验证（2026-12-02 更新）

### 关键发现：family 切分把方差放大，单 seed 结论不可靠

- family 切分（每类训练 4 个模板族、val/test 各 1 个未见族）：0.5B r16 8 轮 val 0.8977，
  clean 0.9536 / hard 0.7000，hard B 召回 0.075。
- 只把切分改成 mixed（每个 split 都含全部 6 族，训练量不变），同配置 0.5B 三个 seed：

| seed | clean | hard | OOD 外推 |
|---|---:|---:|---:|
| 42 | 0.9881 | 0.8452 | 0.9841 |
| 123 | 0.7421 | 0.7421 | 0.7381 |
| 2026 | 0.9921 | 0.9405 | 0.9603 |
| **均值 ± 标准差** | **0.9074 ± 0.1432** | **0.8426 ± 0.0992** | **0.8942 ± 0.1357** |

- seed 方差（clean 跨度 0.74–0.99）远大于模型/配置差异，因此前面 1.5B/3B/rank64/CoT 的
  **单 seed 对比都不能作为结论**；唯一站得住的是 family vs mixed 切分（>0.20，seed42 两个协议都测过）。
- seed123 是坏局部解：val 停在 0.74–0.755，train loss 只到 0.43（另两个 seed 到 0.005 以下）。
  seed2026 是“要么学会要么卡死”双稳态：ep1–3 全判 F（0.1429），ep4 突然跳到 0.90。
- **OOD 与 clean 高度相关**（三个 seed 排序一致），参数外推没有暴露额外弱点。
- mixed 1.5B（单 seed）：clean 0.9127 / macro-F1 0.9036，G 召回仅 0.4722，低于 0.5B 三个 seed 的 G。

### OOD 外推生成器（`make_data.py --ood-test`）

- E 层厚 ×0.55（更薄），其余 ×2.2；井径超出量 ×1.8；道间标准差 ×1.7；相干度 −0.05；
  E 陷波按新层厚重算。规则树 OOD 0.9365（语义未坏，只是比 train 难）。
- 数据在 `data/ai4science_v2_mixed/sonic_qc_test_ood.jsonl`。

### 其他验证

- 验证 1（mixed 模型 × family 外部集）：clean 0.9929 / hard 0.8071 —— 注意 family 的 test 族在
  mixed 训练中都出现过，这不代表跨渲染泛化。
- 验证 3（早停对比，mixed 0.5B seed42，同一 seed 逐轮检查点，mixed hard 252 条）：

| 轮次 | val acc | hard acc | hard macro-F1 | hard AUROC | 备注 |
|---|---:|---:|---:|---:|---|
| ep4 | 0.5476 | 0.4325 | 0.3293 | 0.7969 | B/F 召回 0.0，A 1.0 |
| ep5 | 0.7483 | 0.6389 | 0.6394 | 0.9298 | B 0.583、F 0.556、G 0.333 |
| ep8 | 0.9864 | 0.8452 | 0.8472 | 0.9995 | B 0.694、F 1.0、G 0.917 |

  **结论：不是过拟合。** 后 4 轮在 hard 上单调上升（0.43 → 0.64 → 0.85），B/F/C/G 都是从 0 涨起来的，
  早停在第 4–5 轮会显著损失性能。与 seed123（训不动、卡在 0.74）、seed2026（ep1–3 全判 F 后 ep4 跳到 0.90）
  合起来看，0.5B 的问题是**收敛过程不稳定**，而不是容量不足或过拟合。

## 降方差组：lr 1e-4 + warmup 10% + 固定 10 轮（2026-12-03）

同一 mixed 切分、同一 3 个 seed，只改训练配方（lr 2e-4→1e-4、warmup 3%→10%、8 轮早停→固定 10 轮）：

| seed | clean | hard | OOD |
|---|---:|---:|---:|
| 42 | 1.0000 | 0.9603 | 1.0000 |
| 123 | 0.9484 | 0.8929 | 0.9484 |
| 2026 | 1.0000 | 0.8730 | 0.9722 |
| **均值 ± 标准差** | **0.9828 ± 0.0298** | **0.9087 ± 0.0458** | **0.9735 ± 0.0258** |

对照原配方（lr 2e-4 / 8 轮早停）：clean 0.9074 ± 0.1432、hard 0.8426 ± 0.0992、OOD 0.8942 ± 0.1357。

逐 seed 配对（旧配方 → 新配方，括号内为差值，单位 pp）：

| seed | clean | hard | OOD |
|---|---:|---:|---:|
| 42 | 0.9881 → 1.0000（+1.19） | 0.8452 → 0.9603（**+11.51**） | 0.9841 → 1.0000（+1.59） |
| 123 | 0.7421 → 0.9484（+20.63） | 0.7421 → 0.8929（+15.08） | 0.7381 → 0.9484（+21.03） |
| 2026 | 0.9921 → 1.0000（+0.79） | 0.9405 → 0.8730（**−6.75**） | 0.9603 → 0.9722（+1.19） |

- **新配方抬高的是下限，不是上限**：坏 seed 123 被拉起 15–21pp；但旧配方最好的 s2026 hard 0.9405
  反而降到 0.8730（−6.75pp），且高于新配方三 seed 均值 0.9087。所以「降方差」的实质是收缩分布。
- **标准差降幅按指标分别看**：clean 4.8×、hard **2.2×**、OOD 5.3×；不是所有指标都降到 1/3–1/5。
- **hard 均值 0.9087 高于规则树 hard 0.8651**，但这是同一 252 条 hard 上的配对点估计：
  最差 seed（0.8730）只高约 2 条样本，没有置信区间；规则树本身是生成器逆函数且 hard-aware，
  「超过规则树」不等于物理推理更强。
- hard 逐类召回（三 seed 均值）：A 0.963 / B 0.926 / C **0.704** / D 0.833 / E 1.0 / F 1.0 / G 0.935。
  **C（仪器耦合）是唯一明显短板**。
- 三个 seed 都是前 3–4 轮停在全判 F（val≈0.14）后突跳；**延迟突跳机制没有消除**，只是落点更高。

## 数据审计：缺失字段 × 标签（2026-12-03，只读）

统计口径：`case_text` 中出现「未记录」即记为缺失。

| split | A | B | C | D | E | F | G |
|---|---:|---:|---:|---:|---:|---:|---:|
| train（缺失/总数） | 0/162 | 0/162 | 0/162 | 0/162 | 0/162 | 0/162 | 46/162 |
| val | 0/42 | 0/42 | 0/42 | 0/42 | 0/42 | 0/42 | 11/42 |
| test | 0/36 | 0/36 | 0/36 | 0/36 | 0/36 | 0/36 | 9/36 |
| **test_hard** | 9/36 | 11/36 | 13/36 | 10/36 | 8/36 | **0/36** | 5/36 |
| test_ood | 0/36 | 0/36 | 0/36 | 0/36 | 0/36 | 0/36 | 11/36 |

- 训练集里「未记录」**只出现在 G**，hard 里 A–E 各约 1/4–1/3 有缺失、**F 仍为 0**，
  所以「有未记录 ⇒ 不是 F」在 hard 上是有效捷径，可能抬高 hard 分数，也会让 C 类归因失真。
- 下一版 hard 会让 F/G 也按同比例缺字段（缺失与标签独立），在此之前 hard 只能写成
  「含缺失-标签相关的合成压力集」。

## 1.5B 定向验证（单 seed 42，进行中）

- 目的：只回答「hard 的 C 类召回能否从 0.5B 三 seed 均值的 0.704 提上来」，不跑 3 seed、不下规模结论。
- 配置与 0.5B 不同：bf16、`bs2×accum8`、`max_len 560`（0.5B 为 fp32 / bs8×accum2 / 640），
  因此即使 C 有变化也不能归因于参数量。
- 该 run 的 epoch 3 记录 72,437.6 秒，是墙钟而非计算耗时：01:03 + 72,437.6s ≈ 21:10，正好接上 epoch 4；
  真实每轮约 850–870 秒，中途约 20 小时系统休眠把墙钟拉长。后续无人值守训练应加 `caffeinate -dimsu`。
- best checkpoint 按 clean val macro-F1 保存，与「看 hard C」目标错位；必须补跑 hard 的 `light_eval`
  才能谈 C 类。在拿到 hard 逐类召回前，任何「C 已改善」都只是待验证假设。

## 复现命令（v2）

前提：先解压仓库 Release 里的 `data-ai4science-v2.tar.gz` 到 `data/ai4science_v2/`，
并把 `adapter-sonic-qc-v2b.tar.gz` 解压到 `checkpoints/sonic-qc-v2b/`。

```bash
# 1) 重新生成数据（可选，验证生成器与规则树）
python ai4science/make_data.py --out-dir data/ai4science_v2 --hard-test

# 2) 评估已发布的 adapter：clean test
HF_HUB_OFFLINE=1 python eval.py \
  --adapter checkpoints/sonic-qc-v2b \
  --val data/ai4science_v2/sonic_qc_val.jsonl \
  --data data/ai4science_v2/sonic_qc_test.jsonl \
  --output checkpoints/sonic-qc-v2b/domain_eval.json

# 3) 评估已发布的 adapter：hard test
HF_HUB_OFFLINE=1 python eval.py \
  --adapter checkpoints/sonic-qc-v2b \
  --val data/ai4science_v2/sonic_qc_val.jsonl \
  --data data/ai4science_v2/sonic_qc_test_hard.jsonl \
  --output checkpoints/sonic-qc-v2b/hard_eval.json

# 4) 从头训练（可选，8 轮配置即发布权重）
HF_HUB_OFFLINE=1 python train.py \
  --train data/ai4science_v2/sonic_qc_train.jsonl \
  --val data/ai4science_v2/sonic_qc_val.jsonl \
  --output-dir checkpoints/sonic-qc-v2b \
  --log checkpoints/sonic-qc-v2b/train_log.csv \
  --epochs 8 --patience 4 --batch-size 8 --grad-accum 2 \
  --max-len 640 --loss restricted --balance-by label --lr 2e-4 --seed 42

# 5) 单条演示
HF_HUB_OFFLINE=1 python ai4science/demo.py --adapter checkpoints/sonic-qc-v2b
```

## 不要做

- 不要跨场景复用 `temperature.json`：温度必须在本场景 val 上重新拟合，始终显式传 `--temperature-output`。
- 不要用默认 `--max-len 512`：本场景 prompt 实测 412–532 token，会截断候选列表和 `Label:`。
- 不要把合成域指标写成现场/生产指标。

## 产物清单

| 路径 | 作用 |
|---|---|
| `ai4science/README.md` | 调研、场景设计、完整命令 |
| `ai4science/make_data.py` | 生成数据 + 规则树基线 |
| `ai4science/candidates.json` | A–G 候选定义 |
| `ai4science/demo.py` | 单条观测卡演示 |
| `data/ai4science_v2/*.jsonl` | v2 四套数据（Release 附件） |
| `data/ai4science_v2/stats.json` | 切分统计 + 规则树指标 |