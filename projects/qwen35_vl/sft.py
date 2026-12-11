"""第一阶段，让拆分 LoRA 模仿标注的动作列表。"""

import random

import torch

from LoRA.LoRA_Qwen import add_lora
from .data import MODEL_ID, SFT_DIR, load_examples, numbered_steps
from .model import SPLIT_TASK, append_answer, encode_prompt, load_base


def supervised_batch(processor, row):
    prompt = encode_prompt(processor, SPLIT_TASK, row["instruction"], row.get("image"))
    tokenizer = processor.tokenizer
    tokens = tokenizer.encode(numbered_steps(row["steps"]), add_special_tokens=False)
    answer_ids = torch.tensor([tokens + [tokenizer.eos_token_id]])
    batch = append_answer(prompt, answer_ids, torch.ones_like(answer_ids))
    labels = batch["input_ids"].clone()
    labels[:, :prompt["input_ids"].size(1)] = -100   # 图片和指令只作上下文
    batch["labels"] = labels
    return batch


def example_loss(model, processor, row):
    batch = supervised_batch(processor, row)
    batch = {key: value.to(model.device) for key, value in batch.items()}
    return model(**batch, use_cache=False).loss


def train(model_id=MODEL_ID, output=SFT_DIR):
    torch.manual_seed(42)
    rng = random.Random(42)
    base, processor = load_base(model_id)
    model = add_lora(base)
    trainable = (p for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    train_rows, val_rows = load_examples("train"), load_examples("val")

    for epoch in range(3):
        model.train()
        rng.shuffle(train_rows)
        for row in train_rows:
            optimizer.zero_grad()
            loss = example_loss(model, processor, row)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            losses = [example_loss(model, processor, row).item() for row in val_rows]
        print(f"第 {epoch + 1} 轮，验证集平均损失 {sum(losses) / len(losses):.3f}")
    model.save_pretrained(output)
