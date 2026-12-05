"""单条演示：把一张测井观测卡送进 0.5B 打分模型。

用法:
    python ai4science/demo.py                       # 用测试集第一条做示例
    python ai4science/demo.py --text "井段 ..."      # 用自己的观测卡
    python ai4science/demo.py --adapter checkpoints/sonic-qc-mixed-lr1e4-s42

注意：默认 adapter 是仓库发布的当前口径 LoRA 权重（解压到 checkpoints/）；
缺失时直接报错，不会静默退回基座。温度必须来自本场景 val 上的拟合结果，不能跨场景复用。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import DecisionEngine  # noqa: E402
from prompts import build_prompt  # noqa: E402
from ai4science.make_data import CANDIDATES, TASK  # noqa: E402

LOW_CONFIDENCE = 0.6

FALLBACK_TEXT = (
    "【井段与岩性】2570.4-2574.1 m，细砂岩，厚 3.74 m\n"
    "【速度与梯度】Vp 3919 m/s，Vs 2464 m/s；速度梯度 0.81 (m/s)/m\n"
    "【采集】八接收器，主频 10 kHz；八道数据完整\n"
    "【衰减估计】视衰减 Qp^-1=0.0125，Qs^-1=0.0114；八道 Qs^-1 标准差 0.0016。\n"
    "【波形质量】波形相干度 0.94；首波拾取残差均值 0.3 us，最大跳变 0.1 us。\n"
    "【井眼与仪器】井径 20.8 cm（钻头 20.0 cm）；仪器偏心 0.5 mm；接收器增益偏差 2%。\n"
    "【补充观测】迟到波能量比 0.41；道间振幅偏差 3%；频谱陷波间隔 0.0 kHz；分频 Qs^-1 比 0.96。\n"
    "【几何扩散】几何扩散参考速度 Vref 2716 m/s（实际 Vs 2464 m/s）。\n"
    "备注：该井段此前做过 VSP，但未覆盖本层。"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="声波测井衰减剖面可信度归因（单条演示）")
    parser.add_argument("--text", default=None, help="观测卡文本；缺省用测试集第一条")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", type=Path,
                        default=ROOT / "checkpoints" / "sonic-qc-mixed-lr1e4-s42")
    parser.add_argument("--temperature", type=float, default=None)
    args = parser.parse_args()

    text = args.text
    if text is None:
        sample = ROOT / "data" / "ai4science_v2_mixed" / "sonic_qc_test.jsonl"
        if sample.exists():
            row = json.loads(sample.read_text(encoding="utf-8").splitlines()[0])
            text = row["case_text"]
            print(f"[示例样本] {row['id']}，生成机制参考标签 {row['label']}")
        else:
            text = FALLBACK_TEXT
            print("[示例样本] 内置卡片（未找到 data/ai4science_v2_mixed/sonic_qc_test.jsonl）")

    if not args.adapter.is_dir() or not (args.adapter / "adapter_config.json").exists():
        raise SystemExit(
            f"[错误] 未找到可用的 LoRA adapter: {args.adapter}\n"
            "  修复：从仓库 Release 下载 adapter 附件并按 README 解压到 checkpoints/，例如：\n"
            "    mkdir -p checkpoints\n"
            "    tar -xzf adapter-sonic-qc-mixed-lr1e4.tar.gz -C checkpoints\n"
            "  然后 --adapter checkpoints/sonic-qc-mixed-lr1e4-s42。"
        )
    adapter = str(args.adapter)
    temperature = args.temperature
    if temperature is None and adapter is not None:
        temp_file = args.adapter / "temperature.json"
        if temp_file.exists():
            temperature = json.loads(temp_file.read_text(encoding="utf-8"))["temperature"]
            print(f"[提示] 温度 {temperature} 来自 {args.adapter} 目录下的校准文件；"
                  "科学场景置信度需在 sonic_qc_val 上重新拟合。")
    temperature = 1.0 if temperature is None else temperature

    print(f"加载 {args.model}（adapter={adapter or '无'}，T={temperature}）...")
    engine = DecisionEngine(args.model, adapter=adapter)
    probs = engine.decide(build_prompt(text, CANDIDATES, TASK), list(CANDIDATES),
                          temperature=temperature)
    label = max(probs, key=probs.get)

    result = {
        "scenario": TASK,
        "label": label,
        "decision": CANDIDATES[label],
        "is_anomaly": label != "F",
        "anomaly_score": round(1 - probs.get("F", 0.0), 4),
        "confidence": round(probs[label], 4),
        "needs_fallback": probs[label] < LOW_CONFIDENCE,
        "probabilities": {CANDIDATES[k]: round(v, 4) for k, v in probs.items()},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()