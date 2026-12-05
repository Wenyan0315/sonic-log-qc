"""评估脚本：判定质量 + 概率校准 + 延迟压测。

一次运行产出三组验收数字（对应规划第 7 节）：
1. 判定质量：accuracy / macro-F1 / 各标签 P-R-F1（受限 softmax 打分，与线上同姿势）
2. 概率质量：温度缩放——单参数 T 在 val 集上拟合（最小化 NLL），
   在 test 集上报告 ECE / NLL 的前后对比；T 落盘供分流层使用
3. 速度：engine 同款单条打分延迟（warmup 后 mean/p50/p99），对照 < 50ms 硬目标

实现要点：先把每条样本的候选 logits 缓存成 [N, K] 矩阵，
温度扫描和指标计算都在缓存上做——拟合 T 不重复跑模型前向。

用法:
    python eval.py --adapter checkpoints/<adapter>   # 评指定 adapter；缺失时报错，不退回基座
    python eval.py --base-only                       # 只评零样本基座（对照组）
    python eval.py --data data/val.jsonl             # 换评估集

输出默认写到 runs/ 下；已有的报告/温度文件不会被覆盖，重跑请换独立路径。
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import CHOICES, build_prompt

ROOT = Path(__file__).parent
TARGET_LATENCY_MS = 50.0
N_BINS = 10  # ECE 分箱数


# ---------------------------------------------------------------------------
# 前向与打分
# ---------------------------------------------------------------------------

@torch.inference_mode()
def collect_logits(model, tokenizer, rows: list[dict], label_ids: dict[str, int],
                   device: str) -> tuple[list[str], torch.Tensor]:
    """逐条跑 engine 同款前向，缓存候选位置的 logits -> [N, K] 矩阵。

    多场景数据逐行掩码：不在该行候选集内的字母置 -inf，
    受限 softmax 物理上不可能把概率分给它们。
    """
    id_list = list(label_ids.values())
    golds, cache = [], []
    for row in rows:
        inputs = tokenizer(build_prompt(row["case_text"], row.get("candidates"), row.get("scenario")),
                           return_tensors="pt").to(device)
        # logits_to_keep=1 与 engine 生产路径一致：LM head 只投影末位
        next_logits = model(**inputs, logits_to_keep=1).logits[0, -1, :]
        # 缓存统一落 CPU：指标/温度拟合都在 CPU 上做，避免再出设备错位
        row_logits = next_logits[id_list].to(torch.float32).cpu()
        allowed = row.get("candidates")
        if allowed:
            for i, letter in enumerate(label_ids):
                if letter not in allowed:
                    row_logits[i] = float("-inf")
        cache.append(row_logits)
        golds.append(row["label"])
    return golds, torch.stack(cache)


def restricted_softmax(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """受限 softmax：只在候选集合内归一化。temperature 是校准层唯一的旋钮。"""
    return torch.softmax(logits / temperature, dim=-1)


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------

def classification_metrics(golds: list[str], probs: torch.Tensor) -> dict:
    labels = list(CHOICES)
    preds = [labels[i] for i in probs.argmax(dim=-1).tolist()]
    tp = {l: 0 for l in labels}
    fp = {l: 0 for l in labels}
    fn = {l: 0 for l in labels}
    for gold, pred in zip(golds, preds):
        if pred == gold:
            tp[gold] += 1
        else:
            fp[pred] += 1
            fn[gold] += 1

    per_label = {}
    f1s = []
    for l in labels:
        prec = tp[l] / (tp[l] + fp[l]) if tp[l] + fp[l] else 0.0
        rec = tp[l] / (tp[l] + fn[l]) if tp[l] + fn[l] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_label[l] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        f1s.append(f1)

    correct = sum(p == g for p, g in zip(preds, golds))
    return {
        "accuracy": round(correct / len(golds), 4) if golds else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "per_label": per_label,
    }


def nll(golds: list[str], probs: torch.Tensor) -> float:
    """负对数似然：概率质量的整体度量，温度拟合的目标函数。"""
    label_to_idx = {l: i for i, l in enumerate(CHOICES)}
    idx = torch.tensor([label_to_idx[g] for g in golds])
    picked = probs.gather(1, idx.unsqueeze(1)).squeeze(1).clamp_min(1e-12)
    return float(-picked.log().mean())


def ece(golds: list[str], probs: torch.Tensor, n_bins: int = N_BINS) -> float:
    """Expected Calibration Error：按置信度分箱，看「说 80% 对的那批是不是真对 80%」。"""
    labels = list(CHOICES)
    conf, correct = probs.max(dim=-1)
    pred_idx = probs.argmax(dim=-1)
    gold_idx = torch.tensor([labels.index(g) for g in golds])
    is_correct = (pred_idx == gold_idx).float()

    total = len(golds)
    ece_val = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece_val += mask.float().sum().item() / total * abs(
                is_correct[mask].mean().item() - conf[mask].mean().item()
            )
    return round(ece_val, 4)


def auroc(scores: list[float], positives: list[bool]) -> float | None:
    """AUROC（秩和公式，含并列名次平均）。用于不依赖阈值的异常识别能力度量。"""
    n_pos = sum(positives)
    n_neg = len(positives) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 并列取平均名次
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    rank_sum = sum(ranks[i] for i, pos in enumerate(positives) if pos)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def binary_f1(scores: list[float], positives: list[bool], threshold: float) -> dict:
    tp = sum(1 for s, p in zip(scores, positives) if s >= threshold and p)
    fp = sum(1 for s, p in zip(scores, positives) if s >= threshold and not p)
    fn = sum(1 for s, p in zip(scores, positives) if s < threshold and p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "threshold": round(threshold, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
    }


def fit_threshold(scores: list[float], positives: list[bool]) -> dict:
    """在 val 上扫阈值最大化异常 F1；返回的阈值原样搬到 test 使用。"""
    candidates = sorted(set(scores))
    best = None
    for thr in candidates:
        m = binary_f1(scores, positives, thr)
        if best is None or m["f1"] > best["f1"]:
            best = m
    return best or {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                    "tp": 0, "fp": 0, "fn": 0}


def anomaly_metrics(golds: list[str], probs: torch.Tensor, normal_slot: str = "F") -> dict:
    """异常识别指标：正类 = 正常槽位 F 之外的样本；分数 = 1 - P(F)。"""
    f_idx = list(CHOICES).index(normal_slot)
    scores = (1 - probs[:, f_idx]).tolist()
    positives = [g != normal_slot for g in golds]
    result = {
        "n": len(golds),
        "anomaly_rate": round(sum(positives) / len(golds), 4) if golds else 0.0,
        "auroc": None,
    }
    a = auroc(scores, positives)
    result["auroc"] = round(a, 4) if a is not None else None
    return result


# ---------------------------------------------------------------------------
# 温度缩放（校准层）
# ---------------------------------------------------------------------------

def fit_temperature(golds: list[str], logits: torch.Tensor,
                    t_min: float = 0.25, t_max: float = 4.0, step: float = 0.01) -> float:
    """在 val 缓存上搜单参数 T 最小化 NLL。不改 argmax，只把概率拉准。"""
    best_t, best_nll = 1.0, math.inf
    t = t_min
    while t <= t_max + 1e-9:
        loss = nll(golds, restricted_softmax(logits, temperature=t))
        if loss < best_nll:
            best_t, best_nll = round(t, 4), loss
        t += step
    return best_t


# ---------------------------------------------------------------------------
# 延迟压测
# ---------------------------------------------------------------------------

def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def benchmark_latency(model, tokenizer, rows: list[dict], label_ids: dict[str, int],
                      device: str, warmup: int = 10) -> dict:
    """单条打分全链路延迟：分词 -> 前向 -> 受限 softmax（与 decide() 同路径）。"""
    id_list = list(label_ids.values())
    texts = [build_prompt(r["case_text"], r.get("candidates"), r.get("scenario")) for r in rows] \
        or [build_prompt("空工单")]
    seq_lens = [len(tokenizer.encode(t, add_special_tokens=False)) for t in texts]

    def one_call(text: str) -> None:
        inputs = tokenizer(text, return_tensors="pt").to(device)
        next_logits = model(**inputs, logits_to_keep=1).logits[0, -1, :]
        torch.softmax(next_logits[id_list], dim=0)

    for i in range(warmup):
        one_call(texts[i % len(texts)])
    _sync(device)

    times = []
    for i, text in enumerate(texts):
        t0 = time.perf_counter()
        one_call(text)
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000)

    times.sort()
    mean = sum(times) / len(times)
    return {
        "unit": "ms",
        "n": len(times),
        "warmup": warmup,
        "avg_prompt_tokens": round(sum(seq_lens) / len(seq_lens), 1),
        "mean": round(mean, 2),
        "p50": round(times[len(times) // 2], 2),
        "p99": round(times[min(len(times) - 1, int(len(times) * 0.99))], 2),
        "target_ms": TARGET_LATENCY_MS,
        "pass": mean < TARGET_LATENCY_MS,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def require_adapter(path: Path) -> Path:
    """确认 adapter 可用；缺失时显式报错，不静默退回基座。"""
    if not path.is_dir() or not (path / "adapter_config.json").exists():
        raise SystemExit(
            f"[错误] 未找到可用的 LoRA adapter: {path}\n"
            "  修复：从仓库 Release 下载 adapter 附件并按 README 解压到 checkpoints/，例如：\n"
            "    mkdir -p checkpoints\n"
            "    tar -xzf adapter-sonic-qc-mixed-lr1e4.tar.gz -C checkpoints\n"
            "  然后 --adapter checkpoints/sonic-qc-mixed-lr1e4-s42。\n"
            "  仅评估零样本基座时请显式加 --base-only。"
        )
    return path


def resolve_output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    """报告与温度落在独立输出路径；拒绝以写模式覆盖已存在文件。"""
    output = args.output
    if args.temperature_output is not None:
        temperature = args.temperature_output
    else:
        temperature = output.with_name(f"{output.stem}_temperature.json")
    if temperature == output:
        raise SystemExit("[错误] --output 与 --temperature-output 不能是同一个文件")
    for kind, path in (("报告", output), ("温度文件", temperature)):
        if path.exists():
            raise SystemExit(
                f"[错误] 拒绝覆盖已存在的{kind}: {path}\n"
                "  请换用独立输出路径（例如 runs/<run-name>/...）；"
                "adapter 目录里已发布的结果与温度文件不应被写模式覆盖。"
            )
    return output, temperature


def main() -> None:
    parser = argparse.ArgumentParser(description="归因模型评估：质量 + 校准 + 延迟")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", type=Path, default=ROOT / "checkpoints" / "best",
                        help="LoRA adapter 目录；--base-only 时忽略")
    parser.add_argument("--base-only", action="store_true", help="只评零样本基座（对照组）")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32",
                        help="权重精度；大模型内存吃紧时用 bf16")
    parser.add_argument("--val", type=Path, default=ROOT / "data" / "val.jsonl",
                        help="温度拟合集（不参与报告指标）")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "test.jsonl",
                        help="报告指标所在评估集")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "eval_report.json")
    parser.add_argument("--temperature-output", type=Path, default=None,
                        help="温度落盘路径；默认与 --output 同目录，不写进 adapter 目录")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 先校验输入/输出，避免无谓加载权重；adapter 缺失时直接报错而不是退回基座
    adapter = None if args.base_only else require_adapter(args.adapter)
    output_path, temperature_path = resolve_output_paths(args)

    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    weight_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=weight_dtype).to(device)

    used_adapter = None
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        # 融合 LoRA 进基座权重：推理数学等价（fp32 下精确），但免去 PEFT 包装层
        # 的逐调用开销——延迟数字才是生产路径的真实值
        model = model.merge_and_unload()
        used_adapter = str(adapter)
    model.eval()
    # 与 engine 生产路径一致：算子融合后的延迟数字才代表线上
    model = torch.compile(model, dynamic=True)

    # 单 token 约束预检（与 engine / build_dataset 同一规则）
    label_ids = {}
    for label in CHOICES:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"标签 {label!r} 不是单 token（{ids}），拒绝评估")
        label_ids[label] = ids[0]

    # 1) 温度拟合（校准层）：只用 val 的缓存 logits
    val_rows = load_rows(args.val)
    val_golds, val_logits = collect_logits(model, tokenizer, val_rows, label_ids, device)
    best_t = fit_temperature(val_golds, val_logits)

    # 2) 报告指标：test 集，温度缩放前后各算一遍
    test_rows = load_rows(args.data)
    golds, logits = collect_logits(model, tokenizer, test_rows, label_ids, device)
    probs_raw = restricted_softmax(logits)
    probs_cal = restricted_softmax(logits, temperature=best_t)
    # 温度不改 argmax，判定指标只算一次
    quality = classification_metrics(golds, probs_raw)
    # 多场景数据按场景拆分：通用模型必须逐场景看，总分会掩盖短板场景
    by_scn: dict[str, list[int]] = {}
    for i, row in enumerate(test_rows):
        by_scn.setdefault(row.get("scenario") or "订单异常识别与归因", []).append(i)
    quality_by_scenario = {
        scn: classification_metrics([golds[i] for i in idx], probs_raw[idx])
        for scn, idx in by_scn.items()
    }

    # 异常识别：分数 = 1 - P(F)，阈值只在 val 上拟合，原样搬到 test
    f_idx = list(CHOICES).index("F")
    val_probs_cal = restricted_softmax(val_logits, temperature=best_t)
    thr_fit = fit_threshold(
        (1 - val_probs_cal[:, f_idx]).tolist(),
        [g != "F" for g in val_golds],
    )
    test_scores = (1 - probs_cal[:, f_idx]).tolist()
    test_pos = [g != "F" for g in golds]
    anomaly_by_scn = {}
    for scn, idx in by_scn.items():
        sub_golds = [golds[i] for i in idx]
        sub_probs = probs_cal[idx]
        m = anomaly_metrics(sub_golds, sub_probs)
        m.update(binary_f1((1 - sub_probs[:, f_idx]).tolist(),
                           [g != "F" for g in sub_golds], thr_fit["threshold"]))
        anomaly_by_scn[scn] = m
    anomaly = {
        "normal_slot": "F",
        "score": "1 - P(F)（温度校准后）",
        "threshold_fitted_on": str(args.val),
        "val_best": thr_fit,
        "test": {**anomaly_metrics(golds, probs_cal),
                 **binary_f1(test_scores, test_pos, thr_fit["threshold"])},
        "test_by_scenario": anomaly_by_scn,
    }

    # 3) 延迟压测：engine 同款单条路径
    latency = benchmark_latency(model, tokenizer, test_rows, label_ids, device)

    report = {
        "model": args.model,
        "adapter": used_adapter or "(base, 零样本)",
        "eval_data": str(args.data),
        "n_eval": len(golds),
        "quality": quality,
        "quality_by_scenario": quality_by_scenario,
        "anomaly_detection": anomaly,
        "calibration": {
            "fitted_on": str(args.val),
            "temperature": best_t,
            "nll_before": round(nll(golds, probs_raw), 4),
            "nll_after": round(nll(golds, probs_cal), 4),
            "ece_before": ece(golds, probs_raw),
            "ece_after": ece(golds, probs_cal),
        },
        "latency": latency,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    temperature_path.parent.mkdir(parents=True, exist_ok=True)
    with open(temperature_path, "w", encoding="utf-8") as f:
        json.dump({"temperature": best_t, "fitted_on": str(args.val),
                   "adapter": used_adapter or "(base)", "model": args.model},
                  f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n报告: {output_path}\n温度参数: {temperature_path}")


if __name__ == "__main__":
    main()
