# AI for Science 示例：声波测井衰减剖面可信度归因

> **校验状态（2026-12-06）**：v2 已消除 v1 的结论词泄漏；规则树 clean accuracy 0.9929 / hard accuracy 0.8964
> （hard macro-F1 0.9028；family 切分），mixed 切分下为 0.9841 / 0.8651，数值信号可分。
> family test 与 mixed train 不是独立观测：280 条 test 里 54 条 `case_text` 与 mixed train 逐字相同，
> 189 条 meta 元组命中，0.9929 只能当同族/复用观测检查；规则树只读 meta，mixed 模型也已见全部 6 族，
> 均不是跨渲染泛化。固定观测成对渲染见 §7 第 4 条。
> 原先 family 切分（每类留 1 个未见模板族）下 0.5B hard 只有 0.7000、B 召回 0.075；
> 改成每个 split 都含全部模板族的 mixed 切分后，**三个 seed 的 clean 为 0.9074±0.1432、
> hard 0.8426±0.0992**，B 召回回到 0.69–0.97。进一步把配方改成 lr 1e-4 + warmup 10% + 固定 10 轮后，
> **三 seed 为 clean 0.9828±0.0298、hard 0.9087±0.0458、OOD 0.9735±0.0258。**
> **hard 均值 0.9087 与最差 seed 0.8730 都高于规则树 0.8651；但在 hard_v2（F 也按 33% 缺字段）的测试侧配对下，
> 均值 0.8915 仍高 2.64pp，最差 seed 0.8532 则低于规则树 1.19pp——「hard 首次超过规则树」只在 mixed 均值口径成立；
> family 切分重训后 hard 0.7750、hard_v2 0.7607，均低于同族规则树 0.8964，A–E 未变。
> 2×2 消融显示 F 下降来自失去 0.0 kHz 标记，不是「有未记录 ⇒ 不是 F」；1.5B 四份 F 召回均 1.000。
> 标准差降幅按指标分别为 clean 4.8×、hard 2.2×、OOD 5.3×；旧配方最好的 s2026 hard 从 0.9405 降到 0.8730，
> 但新配方 s42 的 0.9603 高于旧配方最大值 0.9405：下限和上限都升，不是只抬下限。**
> 真正 held-out family（按 family 切分重训，seed42）clean 0.8929 / hard 0.7750 / hard_v2 0.7607，
> 均低于同族规则树；损失集中在 B-0 一个族（hard 2/40），剔除后 hard 0.8958；机制候选是同族内渲染未覆盖，
> B-0 补 40 条同渲染观测后该族召回回到 40/40、28/40、28/40（同批留出族量级），但 C/D/G 同崩、
> 三集合反而低 23.2–29.3pp：渲染覆盖缺口可补，这条增广路线整体未跑通，配对诊断仍未做。0.9603 不能当泛化头条。
> **关键教训：seed 方差（旧配方 clean 跨度 0.74–0.99）大于模型/配置差异，之前 1.5B/3B/rank64/CoT 的单 seed 对比都不构成结论。**
> 详见 `PROGRESS.md` 的「降方差组」「1.5B 定向验证」与「hard_v2 评测」三节。

这个目录把「异常识别 + 归因」的打分模型迁移到地球物理测井，作为多场景泛化验证的一部分：
输入不是通用工单，而是一张声波测井观测卡；输出不是“岩石衰减是多少”，而是
“这条衰减剖面是否可信、为什么不可信”。
物理反演仍然由传统方法完成，模型只做它擅长的那一层——**质量诊断与分流**。

---

## 1. 调研结论：找到了哪些论文

### 1.1 中文论文（1995 年前）

检索到一篇时间与方向吻合的中文论文：

- 孙新华. **测井资料煤层分析方法的研究**[J]. 中国煤田地质, 1991, 3(1): 71–77.

论文用对煤层灰分、水分反映较灵敏的**电阻率与密度测井响应方程**，建立 CWA 方法评价煤层成分，
并讨论最优化解释的数学模型与算法。它和后面的英文工作共享同一条主线：**从测井曲线反演地下参数**。
（公开检索只确认到这一篇；CNKI/中国矿业大学图书馆可能还有 1995 年前的其它中文论文。）

### 1.2 英文论文（1997–2000，夏威夷大学期间）

| 年份 | 文献 | 与本示例的关系 |
|---|---|---|
| 1997 | Frazer, L. N., Sun, X., & Wilkens, R. H. **Inversion of sonic waveforms with unknown source and receiver functions**. *Geophysical Journal International*, 129(3), 579–586. [doi](https://doi.org/10.1111/j.1365-246X.1997.tb04494.x) | 未知震源/接收器响应下的声波波形反演；井径 Rb 必须参与反演，且 sonic caliper 与机械井径不一致。对应槽位 B（井眼效应）。 |
| 1998 | Frazer, L. N., & Sun, X. **New objective functions for waveform inversion**. *Geophysics*, 63(1), 213–222. [doi](https://doi.org/10.1190/1.1444315) | fourwise / pairwise / partition 处理器；未知子波下的反演目标函数。对应“反演失败归因/处理器选择”场景。 |
| 1998 | Sun, X., Frazer, L. N., & Wilkens, R. H. **Inversion for S-wave velocity from ODP sonic logging data**. *SEG Expanded Abstracts*, 264–267. [doi](https://doi.org/10.1190/1.1820398) | ODP 软地层 S 波速度反演；对应“慢地层/低信噪比”诊断。 |
| 1999 | Sun, X., Tang, X., & Cheng, C. H. **Attenuation profiles (Qp⁻¹ & Qs⁻¹) from acoustic logging data**. *SEG Expanded Abstracts*, 25–28. [doi](https://doi.org/10.1190/1.1820995) | 衰减剖面提取的会议版。 |
| 2000 | Sun, X., Tang, X., Cheng, C. H., & Frazer, L. N. **P- and S-wave attenuation logs from monopole sonic data**. *Geophysics*, 65(3), 755–765. [doi](https://doi.org/10.1190/1.1444774) | 用无衰减合成波形校正几何扩散，从单极阵列提取 P/S 衰减；是本示例槽位 A（几何扩散）与 F（固有衰减）的直接依据。 |
| 2000 | Sun, X., & Frazer, L. N. **Shear wave attenuation profile from sonic dipole well-log data**. *Geophysical Research Letters*, 27(2), 285–288. [doi](https://doi.org/10.1029/1999GL005423) | 从偶极波形提取横波衰减；合成数据 + 现场数据，单极与偶极结果高度一致。选定示例的核心论文。 |

### 1.3 博士论文

公开索引中没有检到 2000 年夏威夷大学博士论文的独立条目；上述 1997–2000 年论文构成了
可核实的博士阶段成果链（导师 Neil Frazer，单位 University of Hawaii at Manoa, SOEST）。
如果家里保留纸质论文，补上精确题名后可以把文献链补完整。

---

## 2. 哪些论文场景适合这个模型

这个模型的强项不是解方程，而是**在 7 个语义明确的候选里做一次受限 softmax**，
同时给出“是否异常”和“异常属于哪类”。因此适合它的科学场景必须满足：

1. 有一个明确的“正常/可信”槽位（F）；
2. 失败原因可以枚举成 5 类左右（A–E）；
3. 观测可以压缩成一段短文，而不是整段波形；
4. 物理反演已经算出结果，缺的是“结果可不可信、为什么”的判断。

| 场景 | 模型输入 | 适配度 | 说明 |
|---|---|---|---|
| **声波衰减剖面可信度归因**（本目录已实现） | 井段、速度、视 Q⁻¹、八道一致性、井径、偏心、首波跳变、频谱、速度梯度 | 高 | 论文的核心困难就是“视衰减里混进了非固有衰减”；F=剖面可信，一次前向同时出异常分数与原因。 |
| 煤层成分测井解释异常归因（1991 CWA） | 煤层厚度、灰分/水分反演值、密度/电阻率曲线、反演残差、井径、夹矸 | 高 | 与 1991 年论文直接对应；下一步可按同一协议生成第二套数据。 |
| 波形反演失败归因（1997/1998） | 残差曲线、走时残差、子波未知、初始模型、道缺失、信噪比 | 中高 | 槽位可设为：周波跳跃、初始模型、子波/接收器未知、井径未反演、噪声；F=反演收敛。 |
| 反演处理器选择（1998） | 炮道配置、子波是否未知、增益是否一致、道数 | 中 | 输出是 fourwise / pairwise / partition / 不适用；没有天然的“异常”语义，需要重新定义 F。 |
| 井径/各向异性联合反演诊断 | Rb 反演值、sonic caliper、机械井径、快慢横波 | 中 | 更适合作为“参数一致性检查”，样本量也受限。 |
| 岩性—衰减相关性解释 | Q⁻¹ 与岩性/渗透率/裂缝的对应 | 低 | 这是回归/相关问题，不是 7 分类，硬套会失真。 |

结论：**声波衰减剖面可信度归因**最适合作为第一个 AI for Science 示例；煤层 CWA 场景适合作为第二个。

---

## 3. 选定示例：声波衰减剖面可信度归因

### 3.1 科学问题

论文从单极阵列提取 P/S 衰减，也从偶极波形提取横波衰减。真正影响解释的是：
这条剖面里有多少是地层固有衰减，有多少是几何扩散、井眼、仪器、拾取、薄层散射造成的假象？
传统做法靠解释员逐段看波形、看井径、看八道一致性；本示例把这一步变成一个 7 分类打分。
（示例把两类观测合并成一张通用观测卡；真实部署时可按采集模式只保留 Qp⁻¹ 或 Qs⁻¹。）

### 3.2 七个槽位

| 槽位 | 语义 |
|---|---|
| A | 几何扩散校正不足（参考速度与地层速度不一致，视衰减出现系统性偏差） |
| B | 井眼效应（井径扩大、垮塌或泥浆侵入导致能量额外泄漏） |
| C | 仪器耦合异常（仪器偏心、贴壁不良或接收器增益不一致） |
| D | 首波拾取错误（周波跳跃、子周期误拾或低信噪比导致时差跳变） |
| E | 薄层散射或层间干涉（非固有衰减，单 Q 模型无法拟合） |
| F | 正常（八道一致性良好，衰减剖面可信；固有衰减高低本身不算异常） |
| G | OTHER 多因素/证据不足（两个以上机制叠加，或关键证据缺失，主因不可分） |

**重要语义**：`anomaly_score = 1 − P(F)` 表示“这条剖面不可信”，不是“岩石衰减高”。
高固有衰减本身是 F；只有非固有因素污染了估计，才进入 A–E。

### 3.3 输入卡

一条样本就是一段现场解释员会写下的观测记录，例如：

```text
【井段与岩性】2570.4-2574.1 m，细砂岩，厚 3.74 m
【速度与梯度】Vp 3919 m/s，Vs 2464 m/s；速度梯度 0.81 (m/s)/m
【采集】八接收器，主频 10 kHz；八道数据完整
【衰减估计】视衰减 Qp^-1=0.0125，Qs^-1=0.0114；八道 Qs^-1 标准差 0.0016。
【波形质量】波形相干度 0.94；首波拾取残差均值 0.3 us，最大跳变 0.1 us。
【井眼与仪器】井径 20.8 cm（钻头 20.0 cm）；仪器偏心 0.5 mm；接收器增益偏差 2%。
【补充观测】迟到波能量比 0.41；道间振幅偏差 3%；频谱陷波间隔 0.0 kHz；分频 Qs^-1 比 0.96。
【几何扩散】几何扩散参考速度 Vref 2716 m/s（实际 Vs 2464 m/s）。
备注：该井段此前做过 VSP，但未覆盖本层。
```

这张卡没有“几何扩散有问题”之类的结论句；A 的判断来自 **Vref 与 Vs 相差 10%、道间一致性仍然很好、井径/偏心/增益正常** 这组数值模式。

真实部署时，上游的波形处理程序负责算出这些字段；模型只读这张卡，不碰原始波形。
字段名与 `ai4science/make_data.py` 的 `_make_observations` 输出一致，可直接对接。

### 3.4 为什么适合打分层

- 7 个候选语义都写在 prompt 里，模型不需要“知道”地球物理；
- 一次前向同时给出可信度（1−P(F)）和原因（argmax），不需要两次调用；
- 观测卡短，单条延迟仍在几十毫秒量级；
- 低置信度可以转人工/大模型，符合“物理反演 + 轻量分流”的工程边界。

---

## 4. 数据协议与合成方法

论文的现场数据没有公开，因此本示例**不声称使用论文原始数据**。数据由 `make_data.py` 按论文讨论的
物理机制合成：

- **固定字段卡**：每张卡都包含同一组观测量（速度/梯度、Q、道间标准差、相干度、拾取残差/跳变、井径/偏心/增益、迟到能量比、道间振幅偏差、陷波间隔、分频 Q 比、参考速度）；没有“泄漏”“误拾”“无法区分”这类结论句，备注只放中性干扰项；
- **标签由生成机制决定**，不是 LLM/teacher 标注；每个样本的 `meta` 保留真实机制与关键数值，可审计；
- 每个标签 6 套写法（模板族），按 `family_id` 做组隔离切分，避免同一写法跨 train/test；
- 7 个标签 × 6 族 × 40 条 = 1680 条；train / val / test = 1120 / 280 / 280；
- 额外生成 `sonic_qc_test_hard.jsonl`（280 条）：A–E 中约 30% 把次级字段改成“未记录”，其余用近阈值和部分冲突证据，模拟真实测井里“证据不全/互相打架”的情况；
- 额外生成 `sonic_qc_test_hard_v2.jsonl`（mixed 切分 252 条，2026-12-05）：A–E 与原 hard 逐条一致，F/G 各 36 条中的 12 条也缺字段。设计意图是堵「有未记录 ⇒ 不是 F」的捷径；2×2 消融显示实际起作用的是 F 的 0.0 kHz 标记，不是该规则（见 §7 第 5 条）；
- 备注句只放中性干扰项（开发井、泥浆、VSP、含气、取心、刻度记录等），防止模型靠关键词。

合成的是**观测卡**，不是波形。这样既保留了论文的因果结构，又避免伪造“论文原始波形”。
v1 的结论句版本保留在 `data/ai4science/`，只作为“线索泄漏”的反面教材；v2 用 `data/ai4science_v2/`，
mixed 切分与 hard_v2 在 `data/ai4science_v2_mixed/`。

---

## 5. 已生成的数据与规则基线

`data/ai4science_v2/stats.json` 里有一棵把论文诊断逻辑写死的规则树，作为数值可分性参照：

| 口径 | n | 规则树 accuracy | 规则树 macro-F1 |
|---|---:|---:|---:|
| train | 1120 | 0.9875 | 0.9875 |
| val | 280 | 0.9893 | 0.9893 |
| test | 280 | 0.9929 | 0.9929 |
| test_hard | 280 | 0.8964 | 0.9028 |

怎么读这张表：

- 干净 test 上规则树 0.9929，不是 1.0：少量 E/G/F 落在阈值边缘，说明数据不是完全可分的查表题；
- `test_hard` 是压力测试：A–E 中约 30% 缺失次级字段，其余近阈值/部分冲突，规则树降到 0.9028；
- 0.9028 是**数值规则参照**，不是模型上限；v2 的模型读数已重跑（见下），不能沿用 v1 的 1.0；
- v1 的历史指标（clean 1.0 / hard 0.7587 / 去线索 0.0357）保留在 `PROGRESS.md`，只用于说明泄漏问题。

v2 零样本（通用域 adapter，未随仓库发布）：clean accuracy 0.1429 / macro-F1 0.0419，hard 0.1429 / 0.0404；模型几乎全判 F，
跨域零样本没有可用读数。

v2 LoRA 微调（8 epoch，train loss 2.00 → 0.00，val macro-F1 0.8977）：
clean accuracy 0.9536 / macro-F1 0.9540，hard 0.7000 / 0.6704，hard 异常 AUROC 0.9996。
这些是 family 切分的单 seed 读数；在 mixed 切分下三个 seed 为 clean 0.9074±0.1432、
hard 0.8426±0.0992；再把配方改成 lr 1e-4 + warmup 10% + 固定 10 轮，三 seed 为
**clean 0.9828±0.0298、hard 0.9087±0.0458、OOD 0.9735±0.0258**（详见 `PROGRESS.md`）。
**单 seed 数字不能单独引用。** 新配方是收缩分布：坏 seed 123 被拉起，但旧配方最好的 s2026 hard
从 0.9405 降到 0.8730；逐 seed 配对与真实标准差倍数见 `PROGRESS.md`。
family 切分下 B 明显塌缩（B 召回 0.075，24/40 判 G、13/40 判 F），是“训练里没见过的模板族”所致；
mixed 切分下 B 召回回到 0.69–0.97。温度 1.81 在 clean test 上反而让 NLL/ECE 变差，温度只对同分布 val 可靠。

2026-12-05 新增 hard_v2 测试侧配对：A–E 与原 hard 逐条相同，F/G 各 12/36 缺字段，规则树仍为 0.8651。
0.5B 三 seed 为 0.9444 / 0.8770 / 0.8532，均值 **0.8915**（较 hard −1.72pp），仍高于规则树 2.64pp；
但最差 seed 0.8532 低于规则树 1.19pp——**「hard 首次超过规则树」只在 mixed 均值口径成立；
family 切分重训后 hard 0.7750 低于同族规则树 0.8964**。
12 条新缺失的 F 中，三个 seed 平均丢 3.33 条，F 召回 1.000→0.907；只加「未记录」仍为 1.000，
只去掉 0.0 kHz 降到 0.287，所以旧 hard 里约 1.2–1.6pp 由「F 始终显示 0.0 kHz」保护出来。
1.5B 两 seed 定向为 hard C 26/36、17/36（acc 0.8730 / 0.8413，均值 21.5、最差 17，区间 17–26）；
发布版 0.5B 为 fp32，匹配 bf16 三 seed 为 11/24/21，只换 fp32 的那组三 seed 为 31/13/25
（acc 0.9484 / 0.7698 / 0.9008，均值 23.0、sd 9.17、最差 13）。31 只是方差上沿，
13–31 与 1.5B 的 17–26 重叠；精度与容量的效应同量级，都被 seed 方差支配，
不能判断容量是或不是瓶颈，也不能把精度写成主要杠杆。
family hard 复核：family hard 40 条（与 mixed hard 无文本重叠）仍是每 seed 15/23/28、翻转 17/40，
失败去向按 seed 系统复现；family clean 的 40 条三 seed 全对，但训练时已见过全部模板族，
clean 与 hard 都不是 held-out，40/40 不能作为跨族泛化证据；按 family 切分重训（seed 42）后
clean 0.8929 / hard 0.7750 / hard_v2 0.7607，均低于同族规则树；损失集中在 B-0（hard 2/40），
剔除后 0.8958；机制候选是同族内渲染未覆盖，B-0 补 40 条同渲染观测重训后该族召回回到
40/40、28/40、28/40（同批留出族量级），但 C/D/G 同崩、三集合低 23.2–29.3pp（best val macro-F1 0.6459）：
渲染覆盖缺口可补，这条增广路线未跑通，配对诊断仍未做。
逐 seed 明细与局限见 `PROGRESS.md`「hard_v2 评测」，原始结果在 `results/`。

---

## 6. 跑模型

> 续跑状态与今天的完成度见 `ai4science/PROGRESS.md`。
> 运行前先确认没有训练/评估进程；所有命令都带 `HF_HUB_OFFLINE=1`，避免权重已缓存时联网等待。

### 6.1 重新生成数据

family 切分（每类留一个未见模板族，用于跨渲染压力测试）：

```bash
python ai4science/make_data.py --out-dir data/ai4science_v2 --hard-test
```

mixed 切分 + hard + OOD（仓库头条三 seed 用的就是这一套）：

```bash
python ai4science/make_data.py --out-dir data/ai4science_v2_mixed \
  --split-mode mixed --hard-test --ood-test
```

产出 `sonic_qc_{train,val,test,test_hard,test_ood}.jsonl` 与 `stats.json`（含规则树基线）。

hard_v2（只生成一份新 hard，不重写其它文件）：F/G 也按每 3 条取 1 条（36 条中 12 条）缺字段，
字段从 `{cal,ecc,jump,notch}` 抽取，A–E 与原 hard 逐条一致。设计意图是堵掉「有未记录 ⇒ 不是 F」的捷径；
2×2 消融显示实际起作用的是 F 的 0.0 kHz 标记，不是该规则（见 §7 第 5 条）：

```bash
python ai4science/make_data.py --out-dir data/ai4science_v2_mixed \
  --split-mode mixed --hard-v2
```

产出 `sonic_qc_test_hard_v2.jsonl` 与 `hard_v2_stats.json`（含逐标签缺失配比与规则树 0.8651）。
生成是确定性的；同一 seed 与 Release 附件逐字节一致。

### 6.2 零样本：基座对照（可复现）

```bash
HF_HUB_OFFLINE=1 python eval.py --base-only \
  --val data/ai4science_v2/sonic_qc_val.jsonl \
  --data data/ai4science_v2/sonic_qc_test.jsonl \
  --output runs/zero_shot/sonic_qc_v2_zero_shot.json \
  --temperature-output runs/zero_shot/sonic_qc_v2_zero_shot_temperature.json
```

`eval.py` 会在本场景 val 上重新拟合温度，因此概率口径是对的。第 5 节的零样本读数来自
一个通用域 adapter（未随仓库发布），公开仓库可用 `--base-only` 复现基座对照。
输出写到独立的 `runs/` 路径；`eval.py` 拒绝覆盖已存在的报告/温度文件，也不接受缺失的 adapter
（缺失时直接报错并给出解压命令，不会退回基座）。

### 6.3 领域适配：LoRA 微调

```bash
HF_HUB_OFFLINE=1 python train.py \
  --train data/ai4science_v2/sonic_qc_train.jsonl \
  --val data/ai4science_v2/sonic_qc_val.jsonl \
  --output-dir checkpoints/sonic-qc-v2 \
  --epochs 3 --patience 1 --batch-size 8 --grad-accum 2 \
  --max-len 640 --loss restricted --balance-by label --seed 42
```

`--max-len 640` 是必须的：v2 prompt 实测 488–545 token，默认 512 会把候选列表和 `Label:` 截断。

注意：`train.py` 每次启动都会用 `"w"` 清空 `--log` 指向的 CSV；因此 `checkpoints/train_log.csv`
只保留最后一次短跑（20:42 的 2 epoch，val 0.0），而 `checkpoints/sonic-qc-v2b/train_log.csv`
是 8 epoch 的完整曲线（val 0.0 → 0.8977）。两者是不同的 run，不是中途重启或换配置。

2 轮全 0 是欠训练：同样配置跑满 8 轮后 val macro-F1 0.8977，clean test 0.9536、hard 0.7000。
正式参考用 `checkpoints/sonic-qc-v2b/`；`sonic-qc-v2-last` 只是“跑满 2 轮”的对照产物。

### 6.4 评估：干净 test 与 hard test

```bash
HF_HUB_OFFLINE=1 python eval.py \
  --adapter checkpoints/sonic-qc-v2b \
  --val data/ai4science_v2/sonic_qc_val.jsonl \
  --data data/ai4science_v2/sonic_qc_test.jsonl \
  --output runs/sonic-qc-v2b/domain_eval.json \
  --temperature-output runs/sonic-qc-v2b/temperature.json

HF_HUB_OFFLINE=1 python eval.py \
  --adapter checkpoints/sonic-qc-v2b \
  --val data/ai4science_v2/sonic_qc_val.jsonl \
  --data data/ai4science_v2/sonic_qc_test_hard.jsonl \
  --output runs/sonic-qc-v2b/hard_eval.json \
  --temperature-output runs/sonic-qc-v2b/hard_temperature.json
```

> `sonic-qc-v2b` 是跑满 8 epoch 的正式 adapter；它的 clean/hard 指标与逐类召回已写在其目录下。

hard_v2 上单独复算 accuracy 与逐类召回（用轻量脚本，避免覆盖已发布的配对结果）：

```bash
HF_HUB_OFFLINE=1 python ai4science/light_eval.py \
  --model Qwen/Qwen2.5-0.5B-Instruct --dtype fp32 \
  --adapter checkpoints/sonic-qc-mixed-lr1e4-s42 \
  --val data/ai4science_v2_mixed/sonic_qc_val.jsonl \
  --data data/ai4science_v2_mixed/sonic_qc_test_hard_v2.jsonl \
  --output checkpoints/sonic-qc-mixed-lr1e4-s42/hard_v2_eval.json
```

已发布的 `hard_v2_light.json` 把同一 adapter 在 hard 与 hard_v2 上的两次结果按 `id` 配对；
A–E 卡片逐字相同，因此 `changed_AE=0`，分数变化只来自 F/G 新增的「未记录」。
0.5B 三个 seed 与 1.5B 的配对结果汇总在 `ai4science/results/`。

### 6.5 单条演示

```bash
HF_HUB_OFFLINE=1 python ai4science/demo.py --adapter checkpoints/sonic-qc-mixed-lr1e4-s42
```

> 当前 Release 附带的 adapter 是 mixed 口径；v2b 仅在下载旧版附件时可用。
> adapter 目录缺失时 `demo.py` 会直接报错，不会静默退回基座。

输出字段与打分层一致：`label`、`decision`、`is_anomaly`、`anomaly_score`、
`confidence`、`needs_fallback`、`probabilities`。

---

## 7. 结果解读与边界

1. **这不是现场数据结果**。数据是物理合成基准；任何指标都必须标注“合成域”，不能写成“生产验收”。
2. **模型不替代反演**。它不估计 Q、不做波形反演；它只判断反演结果可不可信、为什么。
3. **温度和阈值必须重标定**。通用域 adapter 的 4.0 不能跨场景复用；本场景的温度只在 `sonic_qc_val` 上拟合。
4. **v2 的 hard test 已经包含缺失字段、近阈值和部分冲突证据**。family 切分下 0.5B hard 0.7000、
   B 召回 0.075（B→G/F、C/E→G），模型在“井径等次级字段缺失”时不会用剩余证据兜底；
   但 mixed 切分下三 seed hard 0.8426±0.0992、B 召回 0.69–0.97；换成降方差配方后 hard 升到 0.9087±0.0458。
   这是「跨渲染协议」与「训练配方」两个因素一起变的结果；跨渲染部分已由固定观测成对渲染单独量到
   3.21pp（v2b 1.000→0.9679），配方因素仍未拆开，不能把整段差距归给单一原因。C 类（仪器耦合）仍是短板，三 seed 均值召回 0.704。
5. **hard 的「未记录」与标签相关**：训练集只有 G 有缺失字段，hard 的 A–E 约 1/4–1/3 缺失、F 永不缺失。
   所以「有未记录 ⇒ 不是 F」在 hard 上是一条候选捷径；下一版 hard 会让 F/G 也按同比例缺字段
   （细节见 `PROGRESS.md`「数据审计」）。
   **2026-12-05 已生成 `sonic_qc_test_hard_v2.jsonl`**：A–E 与原 hard 逐条一致，F/G 各 12/36 缺字段
   （字段 `{cal,ecc,jump,notch}`），原 hard 保留。配对评测：0.5B 三 seed 均值从 hard 0.9087 降到
   hard_v2 **0.8915（−1.72pp）**，F 召回 1.000→0.907——约 1.2–1.6pp 的旧分数由“F 始终显示 0.0 kHz”保护；
   1.5B 未用该标记（F 召回仍 1.000，Δ−0.40pp）。
   **2×2 消融（2026-12-06）**：只去掉 0.0 kHz 时 0.5B F 召回降到 0.287；只加「未记录」时仍 1.000；
   两者都做才是 0.907。10 次 F 翻转全部来自 4 条 notch 样本，且完全由失去 0.0 kHz 触发。
   所以不是「有未记录 ⇒ 不是 F」的通用捷径，而是 F 的 0.0 kHz 标记；1.5B 四份变体 F 召回均 1.000。
6. **G 的语义是“多因素叠加、主因不可分”**，不是“没有异常”，也不是“以上都不匹配”。
7. **v1 的 1.0 不能再用**。v1 的结论句版本已被去线索消融证伪；v2 读数见第 5 节与 `PROGRESS.md`。
8. **单 seed 数字不能单独引用**：0.5B 同配置同数据仅换 seed，clean 可在 0.74–0.99 之间摆动；
   跨模型/配置对比至少要 3 seed 取均值±标准差。

---

## 8. 下一步

1. **独立复评 v2**：让另一个 agent 重新检查固定字段卡是否还有关键词捷径、D/A/E 的物理量级是否自洽。
2. **模型读数（2026-12-05）**：零样本 clean/hard 0.1429；family 切分 0.5B 8 轮 clean 0.9536 / hard 0.7000；
   mixed 切分三个 seed clean 0.9074±0.1432、hard 0.8426±0.0992；
   **降方差配方（lr 1e-4 + warmup 10% + 10 轮）三 seed clean 0.9828±0.0298、hard 0.9087±0.0458、
   OOD 0.9735±0.0258。**
   读数：hard 均值 0.9087 与最差 seed 0.8730 都高于规则树 0.8651；但 hard_v2 测试侧配对后，
   均值 0.8915（+2.64pp）仍高、最差 seed 0.8532（−1.19pp）已低于规则树，所以「超过规则树」只在 mixed 均值口径成立；
   family 切分重训后 hard 0.7750、hard_v2 0.7607，均低于同族规则树 0.8964。
   标准差降幅 clean 4.8×、hard 2.2×、OOD 5.3×；
   新配方两端都升：下限 0.7421→0.8730（seed123 +15–21pp），上限 0.9405→0.9603；
   但 s2026 自身仍从 0.9405 回落到 0.8730，所以是收缩分布，不是每个 seed 都变好。
   因此只能说「在 mixed 协议与降方差配方下，0.5B 的 hard 均值略超数值规则基线」；按 family 切分重训后
   clean 0.8929 / hard 0.7750 / hard_v2 0.7607，均低于同族规则树，0.9603 不能当泛化头条，
   也不能说「模型已经比规则更可靠」。跨渲染（family）协议同样不能外推：真正留出渲染的 v2b 原 family test
   0.9536（不同观测）、固定观测跨渲染 0.9679，均低于 0.9929；可支撑的跨渲染泛化约 0.968。
   当前唯一明显短板是 hard 的 C 类（仪器耦合，三 seed 均值召回 0.704）。
   1.5B 两 seed 定向验证已完成：seed42 C 26/36（acc 0.8730）、seed123 C 17/36（acc 0.8413），
   均值 21.5、最差 17，区间 17–26；发布版 0.5B 为 fp32，匹配 bf16 三 seed 为 11/24/21，
   只换 fp32 的三 seed 为 31/13/25（acc 0.9484 / 0.7698 / 0.9008，均值 23.0、sd 9.17、最差 13）。
   31 只是方差上沿，13–31 与 1.5B 的 17–26 重叠；精度与容量的效应同量级，都被 seed 方差支配，
   不能判断容量是或不是瓶颈，也不能把精度写成主要杠杆。1.5B 不扩三 seed 是成本权衡。
   已做完的消融（均为 family 切分单 seed，仅作方向参考）：rank 64 更差（clean 0.6286）、
   关键数值前置无效（val≈0.32）、3B 过拟合（hard 0.3429）。
3. **第二套场景：1991 年煤层 CWA 解释异常归因**。槽位草案：
   A 灰分/水分响应方程不适用；B 井径/泥浆侵入；C 曲线刻度漂移或跳变；D 薄层/夹矸；
   F 解释可信；G 多因素叠加。前向模型可用密度/电阻率线性混合 + 最小二乘残差，标签同样由生成机制决定。
4. **接入真实数据**：如果能取得公开的现场曲线/图件，或井场提供 LAS 文件，可按第 3.3 节字段映射成观测卡。
5. **注册为正式场景**：稳定后把 `TASK`、`CANDIDATES` 和模板注册到自己的场景表，即可复用同一套打分接口。

---

## 9. 方法与文献来源

本示例的物理机制、槽位定义与观测字段来自第 1 节列出的公开文献；数据是按这些机制合成的观测卡，
不包含文献中的现场数据。模型侧只判断「反演结果是否可信、为什么不可信」，不替代任何物理反演：
Q 的估计、波形反演、几何扩散校正仍由传统方法完成，模型做的是质量诊断与分流这一层。

---

## 附录：文件清单

| 文件 | 作用 |
|---|---|
| `ai4science/make_data.py` | 物理合成数据生成器 + 规则树基线 |
| `ai4science/candidates.json` | A–G 候选语义（可作为任意接入方的候选定义） |
| `ai4science/demo.py` | 单条观测卡的模型演示 |
| `ai4science/CASE_STUDY.md` | 对外叙事定稿合并稿（2026-12-05 模型版，以此为准） |
| `ai4science/CASE_STUDY_PART1.md` | 合并稿派生的只读拆分版（上），不单独编辑 |
| `ai4science/CASE_STUDY_PART2.md` | 合并稿派生的只读拆分版（下），不单独编辑 |
| `ai4science/results/` | hard_v2 逐 adapter 结果与缺失配比 |
| `data/ai4science_v2/sonic_qc_{train,val,test,test_hard}.jsonl` | v2 固定字段数据（`data/` 已被 gitignore，随 Release 附件分发） |
| `data/ai4science_v2_mixed/sonic_qc_{train,val,test,test_hard,test_ood,test_hard_v2}.jsonl` | mixed 切分数据（含 hard_v2，随 Release 附件分发） |
| `data/ai4science_v2/stats.json` | v2 切分统计 + 规则树基线 |
| `data/ai4science/*.jsonl` | v1 结论句版本，仅作线索泄漏的反面教材 |