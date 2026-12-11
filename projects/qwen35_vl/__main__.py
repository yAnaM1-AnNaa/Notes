"""命令行入口。直接运行只预览本地数据和奖励。"""

import argparse
from pathlib import Path

from .data import GRPO_DIR, MODEL_ID, preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    sft = commands.add_parser("sft", help="监督微调拆分 LoRA")
    sft.add_argument("--model", default=MODEL_ID, help="模型名或本地 Qwen3.5 权重目录")
    commands.add_parser("grpo", help="从 SFT 适配器继续后训练")
    plan = commands.add_parser("plan", help="由模型选择分支并给出规划")
    plan.add_argument("instruction")
    plan.add_argument("--image", type=Path)
    plan.add_argument("--adapter", type=Path, default=GRPO_DIR)
    args = parser.parse_args()

    if args.command == "sft":
        from .sft import train
        train(args.model)
    elif args.command == "grpo":
        from .grpo import train
        train()
    elif args.command == "plan":
        from .model import load_adapter
        from .plan import make_plan
        model, processor = load_adapter(args.adapter)
        subtasks, result = make_plan(model, processor, args.instruction, args.image)
        if subtasks is None:
            print("路由 B · 直接处理")
        else:
            print(f"路由 A · 拆分 LoRA\n{subtasks}")
        print(f"\n基础模型的回答\n{result}")
    else:
        preview()


if __name__ == "__main__":
    main()
