"""prompt 构造层：异常识别与归因的通用骨架。

槽位约定：字母 A-G 是跨场景共享的固定槽位，语义随场景换；
A-E 为该场景的异常类型，F 恒为「正常」，G 恒为「OTHER 无法归因」。
这样「异常分数 = 1 - P(F)」在任何场景都成立，一次前向同时给出
「是否异常」和「归因是什么」两级结果。

候选语义放 prompt 里给模型读，logit 只读单 token 字母的位置；
候选集必须带 OTHER 逃生通道——受限 softmax 要给所有候选分完概率，
候选覆盖不全时它会自信地分给错误选项，OTHER 是唯一的泄压阀。

实际场景的候选语义由调用方通过 choices 传入；下面的 CHOICES 只是
7 槽位骨架的缺省占位，用来固定标签枚举顺序（A-G）。
训练/推理/蒸馏的 prompt 全部出自本函数，保证 train/serve 同源。
"""

# 标签枚举顺序（A-G，固定）；语义由场景 candidates 覆盖
# 缺省占位不展开任何具体场景细节
CHOICES = {
    "A": "异常类型 A",
    "B": "异常类型 B",
    "C": "异常类型 C",
    "D": "异常类型 D",
    "E": "异常类型 E",
    "F": "正常",
    "G": "OTHER 无法归因",
}

DEFAULT_TASK = "订单异常识别与归因"


def build_prompt(case_text: str, choices: dict[str, str] | None = None,
                 task_name: str | None = None) -> str:
    choices = choices or CHOICES
    task_name = task_name or DEFAULT_TASK
    choice_lines = "\n".join(f"{k} = {v}" for k, v in choices.items())
    return f"""{task_name}

工单:
{case_text}

可选归因标签:
{choice_lines}

只返回标签。
Label:
"""
