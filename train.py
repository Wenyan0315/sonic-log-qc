"""LoRA SFT 训练脚本：微调归因打分模型。

三个设计要点（与打分层架构严格对齐）：
1. completion-only loss：prompt 部分 mask 掉，只在标签 token 位置计 loss，
   模型只学「工单 -> 标签」这一个动作，不学复述 prompt。
2. 训练/推理共用 build_prompt()：杜绝 train/serve prompt 偏差。
3. 验证用 engine 同款「读首 token logits + 受限 softmax」打分，按 val macro-F1 早停，
   验收指标与线上打分姿势完全一致。

用法:
    python train.py                                  # 训练 data/train.jsonl，验证 data/val.jsonl
    python train.py --epochs 3 --model Qwen/Qwen2.5-0.5B
"""

import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from prompts import CHOICES, build_prompt

ROOT = Path(__file__).parent
CHECKPOINT_DIR = ROOT / "checkpoints" / "best"
LOG_CSV = ROOT / "checkpoints" / "train_log.csv"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


class PromptDataset(Dataset):
    """把 JSONL 样本编成「prompt + 标签 token」的训练序列。

    序列布局（p = prompt 长度）：
        input_ids:  [tok(prompt)..., label_id]
        labels:     [-100...(-100),     label_id]
    因果 LM 内部右移一位对齐后，恰好只有「最后一个 prompt 位置预测标签 token」
    这一处计 loss —— 与推理时读 logits[0, -1, label_ids] 的姿势互为镜像。
    """

    def __init__(self, path: Path, tokenizer, label_ids: dict[str, int], max_len: int):
        self.tokenizer = tokenizer
        self.label_ids = label_ids
        self.max_len = max_len
        self.samples = []
        self.encoded = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.samples.append(json.loads(line))
        # 预分词：每个 epoch 复用，避免重复 tokenizer 开销（与训练目标无数值差异）
        for row in self.samples:
            prompt = build_prompt(row["case_text"], row.get("candidates"), row.get("scenario"))
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            self.encoded.append((prompt_ids[: self.max_len - 1], self.label_ids[row["label"]]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        prompt_ids, label_id = self.encoded[idx]
        input_ids = prompt_ids + [label_id]
        labels = [-100] * len(prompt_ids) + [label_id]
        return {"input_ids": input_ids, "labels": labels,
                "teacher_probs": self.samples[idx].get("teacher_probs")}


def collate(batch: list[dict], pad_id: int) -> dict:
    """原始全词表损失：右 padding，label 只保留最后一个标签 token。"""
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        pad = max_len - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append([1] * (max_len - pad) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }


def collate_restricted(batch: list[dict], pad_id: int) -> dict:
    """七分类损失：只输入 prompt，左 padding 后一次投影末位，避免全序列词表 logits。"""
    prompts = [b["input_ids"][:-1] for b in batch]
    max_len = max(len(p) for p in prompts)
    input_ids, attn = [], []
    for prompt in prompts:
        pad = max_len - len(prompt)
        input_ids.append([pad_id] * pad + prompt)
        attn.append([0] * pad + [1] * len(prompt))
    teacher_rows = [b.get("teacher_probs") for b in batch]
    if any(p is not None for p in teacher_rows) and not all(p is not None for p in teacher_rows):
        raise ValueError("一个 batch 内部分样本缺少 teacher_probs，不能混合软蒸馏")
    teacher = None
    if all(p is not None for p in teacher_rows):
        teacher = torch.tensor([[float(p[l]) for l in CHOICES] for p in teacher_rows], dtype=torch.float32)
        teacher = teacher / teacher.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attn),
        "target_token_ids": torch.tensor([b["labels"][-1] for b in batch]),
        "teacher_probs": teacher,
    }


def build_balanced_sampler(samples: list[dict], balance_by: str):
    if balance_by == "none":
        return None
    def key(row):
        if balance_by == "label":
            return row["label"]
        return row.get("scenario", ""), row["label"]
    counts = Counter(key(row) for row in samples)
    weights = torch.tensor([1.0 / counts[key(row)] for row in samples], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(samples), replacement=True)


def restricted_losses(model, batch: dict, label_ids: dict[str, int], margin: float,
                      margin_weight: float, distill_weight: float,
                      distill_temperature: float):
    """返回总损失及 CE/margin/KL 分量；候选顺序恒为 CHOICES 的 A-G。"""
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    logits_to_keep=1)
    next_logits = outputs.logits[:, -1, :]
    token_ids = torch.tensor([label_ids[l] for l in CHOICES], device=next_logits.device)
    candidate_logits = next_logits.index_select(-1, token_ids)
    id_to_index = {token_id: i for i, token_id in enumerate(label_ids.values())}
    target = torch.tensor([id_to_index[int(t)] for t in batch["target_token_ids"]],
                          device=next_logits.device)
    ce = F.cross_entropy(candidate_logits, target)

    margin_loss = candidate_logits.new_zeros(())
    if margin_weight:
        gold = candidate_logits.gather(1, target.unsqueeze(1)).squeeze(1)
        hardest = candidate_logits.scatter(
            1, target.unsqueeze(1), torch.finfo(candidate_logits.dtype).min
        ).max(dim=1).values
        margin_loss = F.relu(margin - gold + hardest).mean()

    distill = candidate_logits.new_zeros(())
    if distill_weight:
        teacher = batch["teacher_probs"]
        if teacher is None:
            raise ValueError("--distill-weight > 0 要求每条样本含完整 teacher_probs")
        teacher = teacher.to(device=candidate_logits.device, dtype=candidate_logits.dtype)
        student_log_probs = F.log_softmax(candidate_logits / distill_temperature, dim=-1)
        distill = F.kl_div(student_log_probs, teacher, reduction="batchmean") * (distill_temperature ** 2)

    loss = (1.0 - distill_weight) * ce + distill_weight * distill + margin_weight * margin_loss
    return loss, ce, margin_loss, distill


def full_losses(model, batch: dict):
    """原全词表 CE，但只投影末位。

    原实现让 LM head 对整段 prompt 做词表投影，而 labels 只有最后一个位置非 -100，
    其余位置的 logits 全部浪费。这里只对最后一个位置投影并做全词表 CE，
    与 model(**batch).loss 的监督项数学等价（只差浮点归约顺序）。
    """
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    logits_to_keep=1)
    next_logits = outputs.logits[:, -1, :]
    ce = F.cross_entropy(next_logits, batch["target_token_ids"])
    zero = ce.new_zeros(())
    return ce, ce, zero, zero


@torch.inference_mode()
def evaluate(model, tokenizer, path: Path, label_ids: dict[str, int], device: str) -> dict:
    """逐条用 engine 同款受限 softmax 打分，算 accuracy + macro-F1 + 各标签召回。"""
    id_to_label = {v: k for k, v in label_ids.items()}
    tp, fp, fn = Counter(), Counter(), Counter()
    correct = total = 0

    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    for row in rows:
        inputs = tokenizer(build_prompt(row["case_text"], row.get("candidates"), row.get("scenario")),
                           return_tensors="pt").to(device)
        next_logits = model(**inputs, logits_to_keep=1).logits[0, -1, :]  # 与 engine 同姿势，只要末位
        # 只在该行自己的候选集内 argmax（多场景数据候选不同）；
        # argmax 返回的是候选列表内的位置，映射回 token id 再查语义标签
        row_ids = [label_ids[l] for l in (row.get("candidates") or CHOICES)]
        pred_id = row_ids[int(next_logits[row_ids].argmax())]
        pred = id_to_label[pred_id]
        gold = row["label"]
        total += 1
        if pred == gold:
            correct += 1
            tp[gold] += 1
        else:
            fp[pred] += 1
            fn[gold] += 1

    f1s = []
    recall = {}
    for label in CHOICES:
        prec = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        rec = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        recall[label] = round(rec, 4)
    return {
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "recall": recall,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT 归因模型训练")
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--val", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--log", type=Path, default=LOG_CSV, help="训练日志 CSV 路径")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--patience", type=int, default=2, help="val macro-F1 连续不提升的容忍轮数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=["full", "restricted"], default="full",
                        help="full=原全词表 CE（只投影末位）；restricted=只在 A-G 上计算 CE")
    parser.add_argument("--amp", choices=["none", "bf16"], default="none",
                        help="混合精度计算；权重精度由 --dtype 决定")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32",
                        help="权重精度；大模型在本机内存吃紧时用 bf16")
    parser.add_argument("--balance-by", choices=["none", "label", "scenario_label"], default="none",
                        help="按标签或场景×标签进行有放回均衡采样")
    parser.add_argument("--margin", type=float, default=1.0, help="困难负样本间隔 m")
    parser.add_argument("--margin-weight", type=float, default=0.0,
                        help="间隔损失权重；>0 时要求 --loss restricted")
    parser.add_argument("--distill-weight", type=float, default=0.0,
                        help="七维 teacher_probs 的 KL 权重；>0 时要求 --loss restricted")
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank；消融用")
    parser.add_argument("--lora-alpha", type=int, default=None, help="LoRA alpha；缺省为 2×rank")
    args = parser.parse_args()
    if not 0.0 <= args.distill_weight <= 1.0:
        parser.error("--distill-weight 必须在 [0,1] 内")
    if args.margin_weight < 0 or args.margin < 0:
        parser.error("--margin-weight 与 --margin 不能为负数")
    if args.distill_temperature <= 0:
        parser.error("--distill-temperature 必须大于 0")
    if args.loss != "restricted" and (args.margin_weight or args.distill_weight):
        parser.error("间隔损失和软蒸馏要求 --loss restricted")

    set_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 标签必须恰好单 token（与 engine.label_token_id 同一规则），训练前统一预检
    label_ids = {}
    for label in CHOICES:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"标签 {label!r} 不是单 token（{ids}），拒绝训练")
        label_ids[label] = ids[0]

    train_ds = PromptDataset(args.train, tokenizer, label_ids, args.max_len)
    val_path = args.val
    print(f"train={len(train_ds)} 条, val={val_path.name}")
    if args.distill_weight:
        for i, row in enumerate(train_ds.samples, 1):
            probs = row.get("teacher_probs")
            if not isinstance(probs, dict) or set(probs) != set(CHOICES):
                raise ValueError(f"训练样本 #{i} 缺少完整 A-G teacher_probs，不能软蒸馏")
            if any(float(v) < 0 for v in probs.values()) or sum(float(v) for v in probs.values()) <= 0:
                raise ValueError(f"训练样本 #{i} 的 teacher_probs 非法")

    # fp32：打分对数值精度敏感；大模型内存吃紧时显式用 bf16
    weight_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=weight_dtype).to(device)
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha or 2 * args.lora_r, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    sampler = build_balanced_sampler(train_ds.samples, args.balance_by)
    # full 与 restricted 都只输入 prompt、只投影末位；full 在末位做全词表 CE
    collate_fn = collate_restricted
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )
    steps_per_epoch = max(1, math.ceil(len(loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    run_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_config.update({
        "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(args.val.read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
    })
    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")
    best_f1, best_epoch, bad_epochs = -1.0, -1, 0

    with open(args.log, "w", newline="", encoding="utf-8") as log_f:
        log_writer = csv.writer(log_f)
        log_writer.writerow(["epoch", "train_loss", "ce_loss", "margin_loss", "distill_loss",
                             "val_accuracy", "val_macro_f1", "lr", "seconds"])

        for epoch in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            running_loss = running_ce = running_margin = running_distill = 0.0
            running_n = 0
            optimizer.zero_grad()

            for step, batch in enumerate(loader, 1):
                batch = {k: v.to(device) if v is not None else None for k, v in batch.items()}
                amp_ctx = (torch.autocast(device_type=device, dtype=torch.bfloat16)
                           if args.amp == "bf16" else nullcontext())
                with amp_ctx:
                    if args.loss == "restricted":
                        total_loss, ce_loss, margin_loss, distill_loss = restricted_losses(
                            model, batch, label_ids, args.margin, args.margin_weight,
                            args.distill_weight, args.distill_temperature)
                    else:
                        total_loss, ce_loss, margin_loss, distill_loss = full_losses(model, batch)
                loss = total_loss / args.grad_accum
                loss.backward()
                running_loss += total_loss.item()
                running_ce += ce_loss.item()
                running_margin += margin_loss.item()
                running_distill += distill_loss.item()
                running_n += 1

                if step % args.grad_accum == 0 or step == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            avg_loss = running_loss / max(1, running_n)
            metrics = evaluate(model, tokenizer, val_path, label_ids, device)
            lr_now = scheduler.get_last_lr()[0]
            elapsed = round(time.time() - t0, 1)
            log_writer.writerow([
                epoch, round(avg_loss, 4), round(running_ce / max(1, running_n), 4),
                round(running_margin / max(1, running_n), 4),
                round(running_distill / max(1, running_n), 4),
                metrics["accuracy"], metrics["macro_f1"], lr_now, elapsed,
            ])
            log_f.flush()
            print(f"[epoch {epoch}] loss={avg_loss:.4f}  val_acc={metrics['accuracy']}  "
                  f"val_macro_f1={metrics['macro_f1']}  ({elapsed}s)")

            if metrics["macro_f1"] > best_f1:
                best_f1, best_epoch, bad_epochs = metrics["macro_f1"], epoch, 0
                model.save_pretrained(args.output_dir)
                tokenizer.save_pretrained(args.output_dir)
                with open(args.output_dir / "eval.json", "w", encoding="utf-8") as f:
                    json.dump({"epoch": epoch, "metrics": metrics}, f, ensure_ascii=False, indent=2)
                print(f"  -> 新最优，adapter 已保存到 {args.output_dir}")
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    print(f"val macro-F1 连续 {args.patience} 轮未提升，早停（最优 epoch {best_epoch}）")
                    break

    print(f"\n训练完成：最优 val macro-F1={best_f1}（epoch {best_epoch}）")
    print(f"adapter: {args.output_dir}   日志: {args.log}")


if __name__ == "__main__":
    main()
