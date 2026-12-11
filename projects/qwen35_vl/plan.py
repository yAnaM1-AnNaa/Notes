"""由同一个 Qwen 判断是否拆分，按阶段切换适配器。"""

import torch

from .model import SPLIT_TASK, encode_prompt, generate_text


ROUTE = (
    "判断完成用户请求需要几个独立动作，结合图片判断现场还剩哪些事。"
    "如果有多个要分别完成的子任务，选 A。如果只有一个动作或能直接回答，选 B。只选 A 或 B。"
)
PLAN = (
    "请根据用户指令和现场给出简短、具体的做法。"
    "如果提供了候选子任务，结合原指令逐项安排如何完成。如果用户在提问，直接回答。"
)


def needs_split(model, processor, instruction, image):
    prompt = encode_prompt(processor, ROUTE, instruction, image).to(model.device)
    scores = model(**prompt, use_cache=False, logits_to_keep=1).logits[0, -1]
    split_id, direct_id = processor.tokenizer.convert_tokens_to_ids(["A", "B"])
    return scores[split_id].item() > scores[direct_id].item()


@torch.inference_mode()
def make_plan(model, processor, instruction, image=None):
    model.eval()
    with model.disable_adapter():
        split = needs_split(model, processor, instruction, image)

    subtasks = None
    request = instruction
    if split:
        subtasks = generate_text(model, processor, SPLIT_TASK, instruction, image)
        request = f"原指令：{instruction}\n候选子任务：\n{subtasks}"

    with model.disable_adapter():
        plan = generate_text(model, processor, PLAN, request, image)
    return subtasks, plan
