"""验证 3：早停对比——在 mixed 切分上逐轮保存 0.5B 检查点，测第 4/5/8 轮的 hard 表现。

配置与 mixed 0.5B seed42 完全一致（fp32、bs8×accum2、max-len 640、restricted、
balance-by label、lr 2e-4）。train.py 只保留 best，这里逐轮落盘以便比较“越训越好”
还是“只在记训练集”。

用法:
    python ai4science/early_stop_probe.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import train as T  # noqa: E402
from prompts import CHOICES  # noqa: E402

OUT = ROOT / "checkpoints" / "sonic-qc-mixed-0.5b-epochs"
DATA = ROOT / "data" / "ai4science_v2_mixed"


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(42)

    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    label_ids = {l: tokenizer.encode(l, add_special_tokens=False)[0] for l in CHOICES}

    train_path = DATA / "sonic_qc_train.jsonl"
    val_path = DATA / "sonic_qc_val.jsonl"
    ds = T.PromptDataset(train_path, tokenizer, label_ids, 640)
    sampler = T.build_balanced_sampler(ds.samples, "label")
    loader = DataLoader(ds, batch_size=8, shuffle=sampler is None, sampler=sampler,
                        collate_fn=lambda b: T.collate_restricted(b, tokenizer.pad_token_id))

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",
                                                 dtype=torch.float32).to(device)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM")).to(device)

    epochs, accum = 8, 2
    steps = max(1, math.ceil(len(loader) / accum))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    sched = get_cosine_schedule_with_warmup(opt, int(steps * epochs * 0.03), steps * epochs)

    log = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        opt.zero_grad()
        for step, batch in enumerate(loader, 1):
            batch = {k: (v.to(device) if v is not None else None) for k, v in batch.items()}
            loss, _, _, _ = T.restricted_losses(model, batch, label_ids, 1.0, 0.0, 0.0, 2.0)
            (loss / accum).backward()
            run += loss.item(); n += 1
            if step % accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        val = T.evaluate(model, tokenizer, val_path, label_ids, device)
        rec = {"epoch": epoch, "train_loss": round(run / n, 4),
               "seconds": round(time.time() - t0, 1), "val": val}
        log.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        ckpt = OUT / f"epoch{epoch}"
        ckpt.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt)
        tokenizer.save_pretrained(ckpt)

    (OUT / "curve.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print("EPOCH_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()