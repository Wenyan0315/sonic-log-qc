#!/usr/bin/env python3
"""v2：声波测井衰减剖面可信度归因（固定字段、无结论句的物理合成基准）。

v1 的问题：每类都有一句唯一的结论式描述（“井壁附近能量泄漏明显”“首波误拾”
“无法区分主因”），模型学的是关键词而不是数值。v2 改为固定字段卡：
每张卡都带同样的观测量，标签只由数值模式决定；备注只放中性干扰项。

科学依据：Sun & Frazer (2000, GRL)、Sun et al. (2000, Geophysics)、
Frazer et al. (1997, GJI)、Frazer & Sun (1998, Geophysics)。
数据仍是物理规则合成，不是论文现场数据，也不是 LLM/teacher 标注。

用法:
    python ai4science/make_data.py --out-dir data/ai4science_v2 --hard-test
    # 只生成 hard_v2（F/G 也按约 1/3 缺字段），不重写其它 split
    python ai4science/make_data.py --out-dir data/ai4science_v2_mixed --hard-v2
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LABELS = list("ABCDEFG")

TASK = "声波测井衰减剖面可信度归因（固有衰减高低不算异常）"

CANDIDATES = {
    "A": "几何扩散校正不足（参考速度与地层速度不一致，视衰减出现系统性偏差）",
    "B": "井眼效应（井径扩大、垮塌或泥浆侵入导致能量额外泄漏）",
    "C": "仪器耦合异常（仪器偏心、贴壁不良或接收器增益不一致）",
    "D": "首波拾取错误（周波跳跃、子周期误拾或低信噪比导致时差跳变）",
    "E": "薄层散射或层间干涉（非固有衰减，单 Q 模型无法拟合）",
    "F": "正常（八道一致性良好，衰减剖面可信；固有衰减高低本身不算异常）",
    "G": "OTHER 多因素/证据不足（两个以上机制叠加，或关键证据缺失，主因不可分）",
}

LITHOLOGY = {
    "细砂岩": {"vp": (3850, 4250), "vs": (2250, 2480), "qp": (55, 80), "qs": (40, 58)},
    "中砂岩": {"vp": (4000, 4400), "vs": (2350, 2600), "qp": (60, 90), "qs": (45, 65)},
    "泥岩": {"vp": (3050, 3550), "vs": (1650, 1950), "qp": (28, 45), "qs": (18, 30)},
    "灰岩": {"vp": (5200, 5900), "vs": (2900, 3200), "qp": (110, 160), "qs": (75, 115)},
    "白云岩": {"vp": (5400, 6100), "vs": (3000, 3350), "qp": (120, 180), "qs": (85, 130)},
}
CLASTICS = ["细砂岩", "中砂岩", "泥岩"]

NOTES = [
    "本井为开发井。",
    "钻井液为水基泥浆，密度 1.08 g/cm3。",
    "该井段此前做过 VSP，但未覆盖本层。",
    "录井显示含气，含气饱和度待岩心标定。",
    "本井段固井质量良好。",
    "测井前通井一次。",
    "仪器上周做过刻度。",
    "本井段取心收获率 92%。",
    "无。",
]


def _u(rng, lo, hi):
    return rng.uniform(lo, hi)


def _sample_base(rng, lith):
    p = LITHOLOGY[lith]
    return _u(rng, *p["vp"]), _u(rng, *p["vs"]), _u(rng, *p["qp"]), _u(rng, *p["qs"])


def _make_observations(label: str, rng: random.Random, hard: bool, extrap: bool = False) -> dict:
    lith = rng.choice(CLASTICS) if label == "B" else rng.choice(list(LITHOLOGY))
    vp, vs, qp, qs = _sample_base(rng, lith)
    qp_inv, qs_inv = 1.0 / qp, 1.0 / qs

    o = {
        "lith": lith, "vp": int(vp), "vs": int(vs), "vf": 1500,
        "grad": _u(rng, 0.02, 0.28),
        "qp_inv": qp_inv * _u(rng, 0.95, 1.05),
        "qs_inv": qs_inv * _u(rng, 0.95, 1.05),
        "std": qs_inv * _u(rng, 0.05, 0.15),
        "coh": _u(rng, 0.88, 0.97),
        "res": _u(rng, 0.2, 1.2),
        "jump": _u(rng, 0.0, 2.0),
        "cal": 20.0 + _u(rng, 0.2, 1.3),
        "bit": 20.0,
        "ecc": _u(rng, 0.1, 0.9),
        "gain": _u(rng, 1.0, 6.0),
        "late": _u(rng, 0.35, 0.55),
        "chan_dev": _u(rng, 2.0, 10.0),
        "notch": 0.0,
        "disp": _u(rng, 0.90, 1.10),
        "vref": vs * _u(rng, 0.98, 1.02),
        "missing_channels": 0,
        "missing_field": None,
        "g_variant": None,
        "thin_bed": False,
        "note": rng.choice(NOTES),
        "true_qp": qp,
        "true_qs": qs,
        "hard": hard,
    }

    if label == "A":
        o["vref"] = vs * rng.choice([_u(rng, 0.84, 0.94), _u(rng, 1.06, 1.16)])
        o["vref_err"] = abs(o["vref"] - vs) / vs
        bias = o["vref_err"] * _u(rng, 2.5, 4.0) * rng.choice([1.0, -1.0])
        o["qs_inv"] = qs_inv * (1.0 + bias)
        o["qp_inv"] = qp_inv * (1.0 + bias * _u(rng, 0.8, 1.2))
        o["std"] = qs_inv * _u(rng, 0.04, 0.09)
        o["coh"] = _u(rng, 0.89, 0.97)
        o["grad"] = _u(rng, 0.60, 1.50)

    elif label == "B":
        o["qs_inv"] = qs_inv * _u(rng, 1.35, 1.95)
        o["qp_inv"] = qp_inv * _u(rng, 1.25, 1.80)
        o["std"] = qs_inv * _u(rng, 0.25, 0.55)
        o["coh"] = _u(rng, 0.55, 0.78)
        o["res"] = _u(rng, 0.8, 2.0)
        o["cal"] = 20.0 + _u(rng, 3.2, 9.0)
        o["late"] = _u(rng, 0.08, 0.22)

    elif label == "C":
        o["qs_inv"] = qs_inv * _u(rng, 0.95, 1.25)
        o["qp_inv"] = qp_inv * _u(rng, 0.95, 1.25)
        o["std"] = qs_inv * _u(rng, 0.55, 1.15)
        o["coh"] = _u(rng, 0.58, 0.80)
        o["ecc"] = _u(rng, 1.8, 4.5)
        o["gain"] = _u(rng, 12.0, 30.0)
        o["chan_dev"] = _u(rng, 18.0, 42.0)

    elif label == "D":
        o["qs_inv"] = qs_inv * _u(rng, 0.85, 1.35)
        o["qp_inv"] = qp_inv * _u(rng, 0.85, 1.35)
        o["std"] = qs_inv * _u(rng, 0.45, 0.95)
        o["coh"] = _u(rng, 0.52, 0.76)
        o["res"] = _u(rng, 2.6, 8.0)
        o["jump"] = _u(rng, 10.0, 40.0) if rng.random() < 0.65 else _u(rng, 50.0, 150.0)
        o["chan_dev"] = _u(rng, 5.0, 15.0)

    elif label == "E":
        o["h"] = _u(rng, 0.25, 0.90)
        o["thin_bed"] = True
        o["notch"] = vs / (2.0 * o["h"]) / 1000.0
        o["disp"] = _u(rng, 1.5, 3.5)
        q_low = qs_inv * _u(rng, 1.2, 1.8)
        q_high = q_low / o["disp"]
        o["qs_inv"] = (q_low + q_high) / 2.0
        o["qp_inv"] = qp_inv * _u(rng, 0.90, 1.20)
        o["std"] = qs_inv * _u(rng, 0.15, 0.35)
        o["coh"] = _u(rng, 0.78, 0.90)
        o["chan_dev"] = _u(rng, 3.0, 10.0)

    elif label == "G":
        variant = rng.choice(["B+C", "C+D", "A+E", "missing+B"])
        o["g_variant"] = variant
        o["std"] = qs_inv * _u(rng, 0.45, 0.95)
        o["coh"] = _u(rng, 0.55, 0.74)
        if variant == "B+C":
            o["cal"] = 20.0 + _u(rng, 3.2, 7.0)
            o["late"] = _u(rng, 0.08, 0.20)
            o["ecc"] = _u(rng, 1.8, 3.5)
            o["gain"] = _u(rng, 12.0, 24.0)
            o["chan_dev"] = _u(rng, 15.0, 30.0)
            o["qs_inv"] = qs_inv * _u(rng, 1.30, 1.80)
        elif variant == "C+D":
            o["ecc"] = _u(rng, 1.8, 3.5)
            o["gain"] = _u(rng, 12.0, 24.0)
            o["chan_dev"] = _u(rng, 15.0, 30.0)
            o["jump"] = _u(rng, 10.0, 40.0) if rng.random() < 0.5 else _u(rng, 50.0, 120.0)
            o["res"] = _u(rng, 2.6, 6.0)
        elif variant == "A+E":
            o["vref"] = vs * rng.choice([_u(rng, 0.84, 0.93), _u(rng, 1.07, 1.16)])
            o["vref_err"] = abs(o["vref"] - vs) / vs
            o["grad"] = _u(rng, 0.60, 1.30)
            o["h"] = _u(rng, 0.30, 0.70)
            o["thin_bed"] = True
            o["notch"] = vs / (2.0 * o["h"]) / 1000.0
            o["disp"] = _u(rng, 1.5, 3.0)
            o["coh"] = _u(rng, 0.82, 0.92)
            o["std"] = qs_inv * _u(rng, 0.10, 0.25)
        else:
            o["missing_channels"] = 2
            o["cal"] = 20.0 + _u(rng, 2.4, 6.0)
            o["late"] = _u(rng, 0.12, 0.22)
            o["coh"] = _u(rng, 0.60, 0.75)
            o["std"] = qs_inv * _u(rng, 0.30, 0.70)
            o["chan_dev"] = _u(rng, 5.0, 12.0)

    # 外推测试：把噪声、层厚、井径推到训练分布之外，但保持各标签的判定方向不变。
    # E 的陷波间隔由层厚反算，因此改 h 后必须重算 notch；其余关系都是相对量，等比例缩放不改语义。

    if "vref_err" not in o:
        o["vref_err"] = abs(o["vref"] - vs) / vs

    if label in ("A", "B", "C", "D", "E") and hard:
        if label == "A":
            o["vref"] = vs * rng.choice([_u(rng, 0.94, 0.96), _u(rng, 1.04, 1.06)])
            o["vref_err"] = abs(o["vref"] - vs) / vs
            o["grad"] = _u(rng, 0.40, 0.60)
            bias = o["vref_err"] * _u(rng, 2.5, 4.0) * rng.choice([1.0, -1.0])
            o["qs_inv"] = qs_inv * (1.0 + bias)
            o["qp_inv"] = qp_inv * (1.0 + bias * _u(rng, 0.8, 1.2))
        elif label == "B":
            o["cal"] = 20.0 + _u(rng, 2.2, 3.2)
            o["late"] = _u(rng, 0.15, 0.28)
            o["coh"] = _u(rng, 0.70, 0.84)
            o["qs_inv"] = qs_inv * _u(rng, 1.15, 1.45)
            o["qp_inv"] = qp_inv * _u(rng, 1.10, 1.35)
        elif label == "C":
            o["ecc"] = _u(rng, 1.0, 1.7)
            o["gain"] = _u(rng, 8.0, 12.0)
            o["chan_dev"] = _u(rng, 12.0, 20.0)
        elif label == "D":
            o["jump"] = _u(rng, 12.0, 30.0) if rng.random() < 0.6 else _u(rng, 45.0, 60.0)
            o["res"] = _u(rng, 1.8, 2.8)
        elif label == "E":
            o["disp"] = _u(rng, 1.3, 1.7)
            o["coh"] = _u(rng, 0.72, 0.84)
        # 30% 的 hard 样本把一个次级字段改成“未记录”
        if rng.random() < 0.30:
            o["missing_field"] = {
                "A": "grad", "B": "cal", "C": "ecc", "D": "jump", "E": "notch"
            }[label]

    # 补齐 G 之外没有显式设置的字段
    o.setdefault("h", _u(rng, 0.8, 4.0))

    # 外推：把噪声、层厚、井径推到训练分布之外，但保持各标签的判定方向不变。
    # E 的陷波间隔由层厚反算，改 h 后必须重算 notch；其余关系都是相对量，等比例缩放不改语义。
    if extrap:
        is_thin = label == "E" or o.get("g_variant") == "A+E"
        o["h"] *= 0.55 if is_thin else 2.2
        o["cal"] = 20.0 + (o["cal"] - 20.0) * 1.8
        o["std"] *= 1.7
        o["coh"] = max(0.35, o["coh"] - 0.05)
        if is_thin:
            o["notch"] = vs / (2.0 * o["h"]) / 1000.0

    o.setdefault("hard", False)
    o["z0"] = round(_u(rng, 1800.0, 3200.0), 1)
    o["h"] = round(o["h"], 2)
    o["z1"] = round(o["z0"] + o["h"], 1)
    o["f0"], o["flo"], o["fhi"] = 10, 8, 14
    return o


def _val(o, key, fmt, missing_text="未记录"):
    if o.get("missing_field") == key:
        return missing_text
    return fmt.format(o[key])


def _fields(o):
    missing = "八道数据完整" if o["missing_channels"] == 0 else f"第 4、7 道未记录"
    return {
        "head": f"井段 {o['z0']:.1f}-{o['z1']:.1f} m（厚 {o['h']:.2f} m），岩性 {o['lith']}。",
        "head_short": f"{o['z0']:.1f}-{o['z1']:.1f} m，{o['lith']}，厚 {o['h']:.2f} m",
        "vel": (f"Vp {o['vp']} m/s，Vs {o['vs']} m/s，井液声速 {o['vf']} m/s，快地层；"
                f"速度梯度 {_val(o, 'grad', '{:.2f}')} (m/s)/m。"),
        "vel_short": f"Vp {o['vp']} m/s，Vs {o['vs']} m/s；速度梯度 {_val(o, 'grad', '{:.2f}')} (m/s)/m",
        "arr": f"八接收器阵列，源距 3.0-5.1 m，主频 {o['f0']} kHz，频带 {o['flo']}-{o['fhi']} kHz；{missing}。",
        "arr_short": f"八接收器，主频 {o['f0']} kHz；{missing}",
        "q": (f"视衰减 Qp^-1={_val(o, 'qp_inv', '{:.4f}')}，"
              f"Qs^-1={_val(o, 'qs_inv', '{:.4f}')}；八道 Qs^-1 标准差 {o['std']:.4f}。"),
        "quality": (f"波形相干度 {o['coh']:.2f}；首波拾取残差均值 {o['res']:.1f} us，"
                    f"最大跳变 {_val(o, 'jump', '{:.1f}')} us。"),
        "bore": (f"井径 {_val(o, 'cal', '{:.1f}')} cm（钻头 {o['bit']:.1f} cm）；"
                 f"仪器偏心 {_val(o, 'ecc', '{:.1f}')} mm；"
                 f"接收器增益偏差 {o['gain']:.0f}%。"),
        "aux": (f"迟到波能量比 {o['late']:.2f}；道间振幅偏差 {o['chan_dev']:.0f}%；"
                f"频谱陷波间隔 {_val(o, 'notch', '{:.1f}')} kHz；"
                f"分频 Qs^-1 比 {o['disp']:.2f}。"),
        "vref": (f"几何扩散参考速度 Vref {_val(o, 'vref', '{:.0f}')} m/s"
                 f"（实际 Vs {o['vs']} m/s）。"),
        "note": f"备注：{o['note']}",
    }


def render_card(o, family):
    f = _fields(o)
    if family == 0:
        return "\n".join([f["head"], f["vel"], f["arr"], f["q"], f["quality"],
                          f["bore"], f["aux"], f["vref"], f["note"]])
    if family == 1:
        return "\n".join([
            "测井段观测记录",
            f"- 井段/岩性：{f['head_short']}",
            f"- 速度：{f['vel_short']}",
            f"- 采集：{f['arr_short']}",
            f"- 衰减：{f['q']}",
            f"- 波形：{f['quality']}",
            f"- 井眼/仪器：{f['bore']}",
            f"- 补充：{f['aux']}",
            f"- 参考速度：{f['vref']}",
            f["note"],
        ])
    if family == 2:
        return "\n".join([
            f"[井段] {o['z0']:.1f}-{o['z1']:.1f} m，{o['lith']}，厚 {o['h']:.2f} m",
            f"[速度] Vp {o['vp']} m/s / Vs {o['vs']} m/s；梯度 {o['grad']:.2f} (m/s)/m",
            f"[采集] 八接收器，主频 {o['f0']} kHz，频带 {o['flo']}-{o['fhi']} kHz；"
            f"{'八道完整' if o['missing_channels'] == 0 else '第 4、7 道未记录'}",
            f"[衰减] Qp^-1 {_val(o, 'qp_inv', '{:.4f}')}，Qs^-1 {_val(o, 'qs_inv', '{:.4f}')}，"
            f"道间标准差 {o['std']:.4f}",
            f"[质量] 相干度 {o['coh']:.2f}，拾取残差 {o['res']:.1f} us，"
            f"最大跳变 {_val(o, 'jump', '{:.1f}')} us",
            f"[井眼] 井径 {_val(o, 'cal', '{:.1f}')} cm / 钻头 {o['bit']:.1f} cm，"
            f"偏心 {_val(o, 'ecc', '{:.1f}')} mm，增益偏差 {o['gain']:.0f}%",
            f"[补充] 迟到能量比 {o['late']:.2f}，道间振幅偏差 {o['chan_dev']:.0f}%，"
            f"陷波间隔 {_val(o, 'notch', '{:.1f}')} kHz，分频 Qs^-1 比 {o['disp']:.2f}",
            f"[参考] Vref {_val(o, 'vref', '{:.0f}')} m/s（Vs {o['vs']} m/s）",
            f["note"],
        ])
    if family == 3:
        return "\n".join([
            "| 项目 | 观测 |", "|---|---|",
            f"| 井段/岩性 | {f['head_short']} |",
            f"| 速度 | {f['vel_short']} |",
            f"| 采集 | {f['arr_short']} |",
            f"| 视衰减 | Qp^-1 {_val(o, 'qp_inv', '{:.4f}')}，Qs^-1 {_val(o, 'qs_inv', '{:.4f}')}，"
            f"道间标准差 {o['std']:.4f} |",
            f"| 波形 | 相干度 {o['coh']:.2f}，残差 {o['res']:.1f} us，"
            f"最大跳变 {_val(o, 'jump', '{:.1f}')} us |",
            f"| 井眼/仪器 | 井径 {_val(o, 'cal', '{:.1f}')} cm，"
            f"偏心 {_val(o, 'ecc', '{:.1f}')} mm，增益偏差 {o['gain']:.0f}% |",
            f"| 补充 | 迟到能量比 {o['late']:.2f}，道间振幅偏差 {o['chan_dev']:.0f}%，"
            f"陷波间隔 {_val(o, 'notch', '{:.1f}')} kHz，分频 Qs^-1 比 {o['disp']:.2f} |",
            f"| 参考速度 | Vref {_val(o, 'vref', '{:.0f}')} m/s（Vs {o['vs']} m/s） |",
            f["note"],
        ])
    if family == 4:
        return "\n".join([
            f"{f['head']}{f['vel']}",
            f"{f['arr']}{f['q']}",
            f"{f['quality']}{f['bore']}",
            f"{f['aux']}{f['vref']}",
            f["note"],
        ])
    return "\n".join([
        f"【井段与岩性】{f['head_short']}",
        f"【速度与梯度】{f['vel_short']}",
        f"【采集】{f['arr_short']}",
        f"【衰减估计】{f['q']}",
        f"【波形质量】{f['quality']}",
        f"【井眼与仪器】{f['bore']}",
        f"【补充观测】{f['aux']}",
        f"【几何扩散】{f['vref']}",
        f["note"],
    ])


def rule_predict(m):
    flags = set()
    a_evidence = ((m["missing_field"] != "vref" and m["vref_err"] >= 0.04)
                  or (m["missing_field"] == "vref" and m["velocity_gradient"] >= 0.40))
    if a_evidence and m["std_qs_inv"] <= 0.012 and m["coherence"] >= 0.85:
        flags.add("A")
    b_evidence = ((m["missing_field"] != "cal" and m["caliper_over_cm"] >= 2.0)
                  or (m["missing_field"] == "cal" and m["late_energy"] <= 0.28))
    if b_evidence and m["late_energy"] <= 0.28 and m["coherence"] < 0.85:
        flags.add("B")
    if ((m["missing_field"] != "ecc" and m["eccentricity_mm"] >= 1.5)
            or m["gain_dev_pct"] >= 10.0) and m["channel_dev_pct"] >= 12.0:
        flags.add("C")
    if ((m["missing_field"] != "jump" and m["pick_jump_us"] >= 8.0)
            or m["pick_res_us"] >= 2.5):
        flags.add("D")
    e_evidence = ((m["missing_field"] != "notch" and m["notch_khz"] >= 1.0)
                  or (m["missing_field"] == "notch" and m["thin_bed"]))
    if e_evidence and m["dispersion_ratio"] >= 1.4:
        flags.add("E")
    if len(flags) >= 2 or (m["missing_channels"] >= 2 and len(flags) >= 1):
        return "G"
    return flags.pop() if flags else "F"


def macro_f1(golds, preds):
    scores = []
    for label in LABELS:
        tp = sum(g == label and p == label for g, p in zip(golds, preds))
        fp = sum(g != label and p == label for g, p in zip(golds, preds))
        fn = sum(g == label and p != label for g, p in zip(golds, preds))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(scores) / len(scores)


def evaluate(rows):
    golds = [r["label"] for r in rows]
    preds = [rule_predict(r["meta"]) for r in rows]
    per_label = {}
    for label in LABELS:
        tp = sum(g == label and p == label for g, p in zip(golds, preds))
        fp = sum(g != label and p == label for g, p in zip(golds, preds))
        fn = sum(g == label and p != label for g, p in zip(golds, preds))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_label[label] = {"n": sum(g == label for g in golds), "precision": round(prec, 4),
                            "recall": round(rec, 4), "f1": round(f1, 4)}
    return {"n": len(rows),
            "accuracy": round(sum(g == p for g, p in zip(golds, preds)) / len(rows), 4),
            "macro_f1": round(macro_f1(golds, preds), 4),
            "per_label": per_label}


def make_row(label, family, rng, hard, idx, extrap=False, v2_rng=None, v2_counter=None):
    o = _make_observations(label, rng, hard, extrap=extrap)
    # hard_v2：只给 F/G 补上“未记录”。用每 3 条取 1 条的确定性配额（≈33%），
    # 让 F/G 与 A–E 的 30% 同量级且跨模板族均匀；字段从同一个池随机抽。
    # 用独立的 v2_rng/v2_counter，保证 A–E 与现有 hard 集逐条一致，不扰动主随机流。
    if v2_counter is not None and hard and label in ("F", "G"):
        k = v2_counter.get(label, 0)
        v2_counter[label] = k + 1
        if k % 3 == 0:
            # 只用所有模板族都会渲染 _val 的字段；grad 在 family 2 里是直接打印原值，
            # 放进来会出现「meta 缺了但卡片仍显示」的空缺，故排除。
            o["missing_field"] = v2_rng.choice(["cal", "ecc", "jump", "notch"])
    meta = {
        "label": label,
        "lithology": o["lith"],
        "true_qp": round(o["true_qp"], 1),
        "true_qs": round(o["true_qs"], 1),
        "hard": o.get("hard", False),
        "extrapolated": bool(extrap),
        "g_variant": o["g_variant"],
        "thin_bed": o["thin_bed"],
        "missing_field": o["missing_field"],
        "missing_channels": o["missing_channels"],
        "caliper_over_cm": round(o["cal"] - o["bit"], 2),
        "coherence": round(o["coh"], 3),
        "std_qs_inv": round(o["std"], 5),
        "pick_res_us": round(o["res"], 2),
        "pick_jump_us": round(o["jump"], 2),
        "eccentricity_mm": round(o["ecc"], 2),
        "gain_dev_pct": round(o["gain"], 1),
        "channel_dev_pct": round(o["chan_dev"], 1),
        "late_energy": round(o["late"], 3),
        "notch_khz": round(o["notch"], 2),
        "dispersion_ratio": round(o["disp"], 2),
        "vref_ms": round(o["vref"], 1),
        "vref_err": round(o["vref_err"], 3),
        "velocity_gradient": round(o["grad"], 2),
    }
    return {
        "id": f"sunsonic-v2-{'h' if o.get('hard') else 'c'}-{idx:05d}",
        "scenario": TASK,
        "case_text": render_card(o, family),
        "label": label,
        "candidates": CANDIDATES,
        "family_id": f"{label}-{family}",
        "template_id": f"{label}-{family}",
        "source": "synthetic-physics-v2",
        "meta": meta,
    }


def generate(seed, per_family, hard_test, split_mode="family", extrap=False, hard_v2=False):
    """split_mode=family：按模板族隔离（每类留 1 族给 val/test，跨渲染泛化）；
    split_mode=mixed：每个 split 都保留全部 6 个模板族（同渲染 in-distribution 协议）。

    hard_v2=True：在 hard 的基础上，让 F/G 也按约 1/3 缺字段（确定性配额，独立随机流），
    用于堵掉「有未记录 ⇒ 不是 F」的捷径；A–E 与普通 hard 完全一致。
    """
    rng = random.Random(seed)
    v2_rng = random.Random(seed + 7717) if hard_v2 else None
    v2_counter = {} if hard_v2 else None
    splits = {"train": [], "val": [], "test": []}
    idx = 0
    if split_mode == "family":
        for li, label in enumerate(LABELS):
            order = [(li + i) % 6 for i in range(6)]
            assignment = {"train": order[:4], "val": order[4:5], "test": order[5:]}
            for split, families in assignment.items():
                for family in families:
                    for _ in range(per_family):
                        idx += 1
                        row = make_row(label, family, rng, hard=(hard_test and split == "test"),
                                       idx=idx, extrap=extrap, v2_rng=v2_rng,
                                       v2_counter=v2_counter)
                        row["split"] = split
                        splits[split].append(row)
        return splits

    # mixed：每族 40 条切 27/7/6，六个族在每个 split 都出现，切分比例与 family 模式一致
    n_train = round(per_family * 0.675)
    n_val = round(per_family * 0.175)
    for label in LABELS:
        for family in range(6):
            for j in range(per_family):
                split = "train" if j < n_train else ("val" if j < n_train + n_val else "test")
                idx += 1
                row = make_row(label, family, rng, hard=(hard_test and split == "test"),
                               idx=idx, extrap=extrap, v2_rng=v2_rng,
                               v2_counter=v2_counter)
                row["split"] = split
                splits[split].append(row)
    return splits


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="生成 v2 声波测井衰减剖面可信度归因基准")
    parser.add_argument("--out-dir", type=Path, default=Path("data/ai4science_v2"))
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--per-family", type=int, default=40)
    parser.add_argument("--hard-test", action="store_true")
    parser.add_argument("--split-mode", choices=["family", "mixed"], default="family",
                        help="family=按模板族隔离；mixed=每个 split 都含全部模板族")
    parser.add_argument("--ood-test", action="store_true",
                        help="额外生成分布外测试集：噪声/层厚/井径推到训练范围之外")
    parser.add_argument("--hard-v2", action="store_true",
                        help="只生成 hard_v2：F/G 与 A–E 同比例（三成）缺字段，堵掉未记录捷径")
    args = parser.parse_args()

    if args.hard_v2:
        rows = generate(args.seed + 1, args.per_family, hard_test=True,
                        split_mode=args.split_mode, hard_v2=True)["test"]
        write_jsonl(args.out_dir / "sonic_qc_test_hard_v2.jsonl", rows)
        miss = {lab: sum(1 for r in rows if r["label"] == lab and r["meta"]["missing_field"])
                for lab in LABELS}
        total = {lab: sum(1 for r in rows if r["label"] == lab) for lab in LABELS}
        stats = {
            "version": "v2-hard-v2",
            "seed": args.seed + 1,
            "split_mode": args.split_mode,
            "note": ("A–E 与 hard 逐条一致（30% 缺各自的关键次级字段）；"
                     "F/G 按每 3 条取 1 条的配额（36 条中 12 条，约 33%）缺字段，"
                     "字段从 {cal,ecc,jump,notch} 均匀抽取（都保证在所有模板族里渲染为未记录），"
                     "且跨模板族均匀。"
                     "因此「有未记录 ⇒ 不是 F」不再成立。"),
            "missing_by_label": {lab: f"{miss[lab]}/{total[lab]}" for lab in LABELS},
            "splits": {"test_hard_v2": evaluate(rows)},
        }
        (args.out_dir / "hard_v2_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: stats[k] for k in ("version", "note", "missing_by_label")},
                         ensure_ascii=False, indent=2))
        print(json.dumps(stats["splits"]["test_hard_v2"], ensure_ascii=False))
        return

    splits = generate(args.seed, args.per_family, hard_test=False, split_mode=args.split_mode)
    stats = {"version": "v2", "task": TASK, "seed": args.seed,
             "per_family": args.per_family, "split_mode": args.split_mode, "splits": {}}
    for split, rows in splits.items():
        write_jsonl(args.out_dir / f"sonic_qc_{split}.jsonl", rows)
        stats["splits"][split] = evaluate(rows)

    if args.hard_test:
        hard_rows = generate(args.seed + 1, args.per_family, hard_test=True,
                             split_mode=args.split_mode)["test"]
        write_jsonl(args.out_dir / "sonic_qc_test_hard.jsonl", hard_rows)
        stats["splits"]["test_hard"] = evaluate(hard_rows)

    if args.ood_test:
        ood_rows = generate(args.seed + 2, args.per_family, hard_test=False,
                            split_mode=args.split_mode, extrap=True)["test"]
        write_jsonl(args.out_dir / "sonic_qc_test_ood.jsonl", ood_rows)
        stats["splits"]["test_ood"] = evaluate(ood_rows)
        stats["ood_note"] = ("外推：E 层厚 ×0.55（更薄），其余 ×2.2；井径超出量 ×1.8；"
                             "道间标准差 ×1.7；相干度 −0.05；E 陷波按新层厚重算。")

    stats["note"] = ("v2 固定字段卡：每张卡包含相同观测量，无结论句；"
                     "标签由生成机制决定；rule_baseline 只读 meta 数值。")
    (args.out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()