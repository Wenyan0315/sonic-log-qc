"""轻量评估：与 eval.py 同一套指标函数，但跳过 torch.compile 与延迟压测。

用途：3B/1.5B 在本机（48 GB）跑 eval.py 时，torch.compile 会把内存顶爆；
消融只需要分类质量与逐类召回，不需要延迟数字。

用法:
    python ai4science/light_eval.py --model models/Qwen2.5-3B-Instruct \
      --adapter checkpoints/sonic-qc-v2-3b --dtype bf16 \
      --data data/ai4science_v2/sonic_qc_test_hard.jsonl \
      --val data/ai4science_v2/sonic_qc_val.jsonl \
      --output checkpoints/sonic-qc-v2-3b/hard_light.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import eval as E  # noqa: E402
from prompts import CHOICES  # noqa: E402


def confusion(golds: list[str], probs: torch.Tensor) -> dict:
    """gold -> pred 的混淆计数，用来判断错法是不是“整体偏向某一类”。"""
    labels = list(CHOICES)
    preds = [labels[i] for i in probs.argmax(dim=-1).tolist()]
    table = Counter((g, p) for g, p in zip(golds, preds))
    out = {}
    for g in labels:
        row = {p: table[(g, p)] for p in labels if table[(g, p)]}
        if row:
            out[g] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="消融用轻量评估（无 torch.compile）")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--val", type=Path, default=ROOT / "data" / "ai4science_v2" / "sonic_qc_val.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
    model.eval()

    label_ids = {}
    for label in CHOICES:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"标签 {label!r} 不是单 token（{ids}）")
        label_ids[label] = ids[0]

    val_golds, val_logits = E.collect_logits(model, tokenizer, E.load_rows(args.val),
                                             label_ids, device)
    temperature = E.fit_temperature(val_golds, val_logits)

    rows = E.load_rows(args.data)
    golds, logits = E.collect_logits(model, tokenizer, rows, label_ids, device)
    raw = E.restricted_softmax(logits)
    quality = E.classification_metrics(golds, raw)
    anomaly = E.anomaly_metrics(golds, E.restricted_softmax(logits, temperature=temperature))

    report = {
        "model": args.model,
        "adapter": str(args.adapter),
        "dtype": args.dtype,
        "data": str(args.data),
        "n": len(rows),
        "temperature_from_val": temperature,
        "accuracy": quality["accuracy"],
        "macro_f1": quality["macro_f1"],
        "per_label": quality["per_label"],
        "anomaly_auroc": anomaly["auroc"],
        "confusion": confusion(golds, raw),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n", "accuracy", "macro_f1", "anomaly_auroc")},
                     ensure_ascii=False))
    print("per_label recall:", {k: v["recall"] for k, v in report["per_label"].items()})


if __name__ == "__main__":
    main()