"""为 v2 观测卡追加「关键数值」行（确定性抽取，只复述卡面原始数字）。

用途：与 train.py 现有流程完全兼容地做「先给关键数值、再给结论」的消融。
注意：这里的前置行是规则抽取的，不是模型生成的 CoT；它检验的是
「把判断所需的原始数值显式归一化到结论前」是否有助于关系型阈值的学习。

用法:
    python ai4science/make_cot_data.py --src data/ai4science_v2 --dst data/ai4science_v2_cot
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# 只抽原始观测量，不抽 caliper-bit、vref_err 这类派生关系，避免泄漏判定规则
PATTERNS = [
    ("Vp", r"Vp\s+(\d+)\s*m/s"),
    ("Vs", r"Vs\s+(\d+)\s*m/s"),
    ("梯度", r"(?:速度梯度|梯度)\s+([\d.]+)\s*\(m/s\)/m"),
    ("Qp^-1", r"Qp\^-1\s*[=：]?\s*([\d.]+)"),
    ("Qs^-1", r"Qs\^-1\s*[=：]?\s*([\d.]+)"),
    ("标准差", r"标准差\s+([\d.]+)"),
    ("相干度", r"相干度\s+([\d.]+)"),
    ("残差", r"残差均值\s+([\d.]+)\s*us"),
    ("跳变", r"最大跳变\s+([\d.]+)\s*us"),
    ("井径", r"井径\s+([\d.]+)\s*cm"),
    ("钻头", r"钻头\s+([\d.]+)\s*cm"),
    ("偏心", r"偏心\s+([\d.]+)\s*mm"),
    ("增益", r"增益偏差\s+(\d+)\s*%"),
    ("迟到", r"迟到波能量比\s+([\d.]+)"),
    ("振幅偏差", r"道间振幅偏差\s+(\d+)\s*%"),
    ("陷波", r"陷波间隔\s+([\d.]+)\s*kHz"),
    ("分频比", r"分频\s*Qs\^-1\s*比\s+([\d.]+)"),
    ("Vref", r"Vref\s+([\d.]+)\s*m/s"),
]


def extract(case_text: str) -> str:
    parts = []
    for name, pat in PATTERNS:
        m = re.search(pat, case_text)
        if m:
            parts.append(f"{name}={m.group(1)}")
    return "【关键数值】" + "，".join(parts)


def convert(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.glob("*.jsonl")):
        out = dst / path.name
        n = 0
        with open(path, encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "【关键数值】" not in row["case_text"]:
                    row["case_text"] = row["case_text"].rstrip() + "\n" + extract(row["case_text"])
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
        print(f"{path.name}: {n} 条 -> {out}")
    stats_src, stats_dst = src / "stats.json", dst / "stats.json"
    if stats_src.exists():
        stats_dst.write_text(stats_src.read_text(encoding="utf-8"), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("data/ai4science_v2"))
    parser.add_argument("--dst", type=Path, default=Path("data/ai4science_v2_cot"))
    args = parser.parse_args()
    convert(args.src, args.dst)


if __name__ == "__main__":
    main()