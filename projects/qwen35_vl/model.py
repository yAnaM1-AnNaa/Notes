"""SFT、GRPO 和推理共用同一种图文输入。"""

from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


SPLIT_TASK = (
    "把家务指令拆成可执行的子任务。结合图片和用户的要求，跳过已经完成的动作。"
    "没有图片且只说收拾桌子时，按饭后餐桌处理。每行写一个简短动作，格式为「1. 动作」。"
)


def load_base(model_id):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16 if bf16 else torch.float32,
    )
    return model.to(device), processor


def load_adapter(directory, trainable=False):
    directory = Path(directory)
    if not (directory / "adapter_config.json").is_file():
        raise FileNotFoundError(f"需要已保存的 LoRA 目录：{directory}")
    config = PeftConfig.from_pretrained(directory)
    base, processor = load_base(config.base_model_name_or_path)
    return PeftModel.from_pretrained(base, directory, is_trainable=trainable), processor


def encode_prompt(processor, system, instruction, image=None, copies=1):
    content = []
    if image is not None:
        content.append({"type": "image", "image": str(image)})
    content.append({"type": "text", "text": instruction})
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    return processor.apply_chat_template(
        [messages] * copies, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=True, return_tensors="pt",
    )


def append_answer(prompt, answer_ids, answer_mask):
    """保留图像张量，在序列末尾接上回答。新增 token 的模态都是文本（0）。"""
    batch = dict(prompt)
    batch["input_ids"] = torch.cat([prompt["input_ids"], answer_ids], dim=1)
    batch["attention_mask"] = torch.cat([prompt["attention_mask"], answer_mask], dim=1)
    if "mm_token_type_ids" in prompt:
        types = prompt["mm_token_type_ids"]
        batch["mm_token_type_ids"] = torch.cat([types, types.new_zeros(answer_ids.shape)], dim=1)
    return batch


@torch.no_grad()
def generate_text(model, processor, system, instruction, image=None):
    prompt = encode_prompt(processor, system, instruction, image).to(model.device)
    ids = model.generate(**prompt, do_sample=False, max_new_tokens=192)
    answer_ids = ids[0, prompt["input_ids"].size(1):]
    return processor.tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
