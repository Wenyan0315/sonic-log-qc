# 数据许可：CC BY 4.0

本仓库随 Release 附件分发的合成数据集（`data/ai4science_v2/*.jsonl` 与 `stats.json`）
采用 [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) 许可。

你可以自由共享与改编这些数据，包括商业用途，但需保留署名。

建议署名格式：

> Sonic log QC synthetic benchmark (2026), derived from the scoring framework in
> Wenyan0315/sonic-log-qc, licensed under CC BY 4.0.

## 适用范围

- 覆盖：`sonic_qc_train.jsonl`、`sonic_qc_val.jsonl`、`sonic_qc_test.jsonl`、
  `sonic_qc_test_hard.jsonl`、`stats.json`，以及用 `ai4science/make_data.py` 重新生成的同构数据。
- 不覆盖：仓库中的代码（见 `LICENSE`，Apache-2.0）；`Qwen/Qwen2.5-0.5B-Instruct` 基座权重
  （遵循其上游 Apache-2.0 许可）；LoRA adapter 权重（跟随代码许可 Apache-2.0）。

## 数据性质说明

这些数据是按公开文献讨论的物理机制**合成**的观测卡，不包含任何现场或论文原始数据，
标签由生成机制决定而非人工或模型标注。任何基于该数据的指标都应标注为「合成域」结果。
