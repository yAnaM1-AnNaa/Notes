"""家务指令、桌面图和有序动作。图片路径相对于 JSONL 文件。"""

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "dataset"
SFT_DIR = ROOT / "outputs" / "qwen35_vl" / "sft"
GRPO_DIR = SFT_DIR.parent / "grpo"
MODEL_ID = "Qwen/Qwen3.5-0.8B"


def load_examples(split):
    examples = []
    for prefix in ("subtask", "subtask_vl"):
        path = DATA_DIR / f"{prefix}_{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if "image" in row:
                row["image"] = path.parent / row["image"]
                if not row["image"].is_file():
                    raise FileNotFoundError(row["image"])
            examples.append(row)
    return examples


def numbered_steps(steps):
    return "\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1))


def step_reward(answer, example):
    """按动作覆盖率、先后约束和编号评分，范围为 0 到 1。"""
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    actions = [re.sub(r"^\d+[.、．)]\s*", "", line).rstrip("。") for line in lines]
    expected = example["steps"]
    hits = len(set(actions).intersection(expected))
    score = 2 * hits / (len(actions) + len(expected))

    for first, second in example.get("before", []):
        if first in actions and second in actions and actions.index(first) > actions.index(second):
            score *= 0.5
            break
    if any(not line.startswith(f"{i}. ") for i, line in enumerate(lines, 1)):
        score *= 0.9
    return score


def preview():
    train = load_examples("train")
    val = load_examples("val")
    print(f"训练集 {len(train)} 条，验证集 {len(val)} 条。下面显示人工标注。")
    visual = [row for row in train if "image" in row]
    for row in visual[:2]:
        print(f"\n{row['image'].name}  {row['instruction']}")
        print(numbered_steps(row["steps"]))
    print("\n把第一张图的答案用在第二张图上")
    print(f"奖励 {step_reward(numbered_steps(visual[0]['steps']), visual[1]):.2f}")
