"""打分层：把因果语言模型变成一个受限候选的打分器。

原理：模型对 prompt 之后的"下一个位置"输出词表大小的 logits 向量。
决策不需要生成——只读出候选标签 token 对应的那几个 logit，
在候选集合内做受限 softmax，一次前向得到概率分布。
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class DecisionEngine:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", compile_model: bool = True,
                 adapter: str | None = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # 先按 fp32 加载再做 LoRA 融合：融合在低精度下做会掉点
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        if adapter:
            from peft import PeftModel
            # 融合后免去 PEFT 包装层的逐调用开销，推理数学等价
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = self.model.to(self.device)
        self.model.eval()
        if compile_model:
            # 算子融合砍 kernel 启动开销（实测 51ms -> 39ms）。
            # dynamic=True 适配变长工单，避免每个新长度都触发重编译；
            # 首次调用有一次性编译成本，inductor 有磁盘缓存，之后的进程直接复用。
            self.model = torch.compile(self.model, dynamic=True)

    def label_token_id(self, label: str) -> int:
        """把标签解析成恰好一个 token 的 ID；多 token 直接拒绝。

        对应教程第 3 步：分词器常把前导空格编进 token，
        必须确认标签在该分词器下恰好占一个词表位置。
        """
        ids = self.tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"标签 {label!r} 不是单 token，被拆成 {ids}，拒绝使用")
        return ids[0]

    @torch.inference_mode()
    def decide(self, prompt: str, labels: list[str], temperature: float = 1.0) -> dict[str, float]:
        """一次前向，读第一个 next-token 的候选 logits，受限 softmax 出概率。

        对应教程第 4/5 步：找到候选 token ID -> 从词表向量读出对应
        logit -> 忽略其余 -> 对这几个值 softmax -> 映射回语义标签。
        temperature 是校准层参数：只缩放 logits，不改 argmax。
        """
        if temperature <= 0:
            raise ValueError(f"temperature 必须大于 0，当前为 {temperature}")
        label_ids = [self.label_token_id(l) for l in labels]
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        # logits_to_keep=1：LM head 只对最后一个位置做词表投影。
        # 全序列投影会物化 [1, seq_len, 152K] 的大张量（上百 MB），纯浪费——
        # 决策只要最后一个位置：下一个 token 的打分。
        logits = self.model(**inputs, logits_to_keep=1).logits  # [1, 1, vocab_size]
        next_logits = logits[0, -1, :]
        candidate_logits = next_logits[label_ids]  # 词表 -> 候选集合，其余全丢弃
        probs = torch.softmax(candidate_logits / temperature, dim=0)  # 受限归一化 + 温度校准
        return {label: float(p) for label, p in zip(labels, probs)}
