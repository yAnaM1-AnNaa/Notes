# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "torch==2.10.0", "torchvision==0.25.0", "transformers==5.3.0",
#     "peft==0.18.1", "datasets>=4.6,<5", "accelerate>=1.10,<2", "pillow>=11",
# ]
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32' and platform_machine == 'AMD64'" }]
# torchvision = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32' and platform_machine == 'AMD64'" }]
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""用 ChartQA 微调 Qwen3.5 的图表问答能力。

uv run --managed-python --python 3.11 LoRA/train_qwen35_chartqa.py
"""

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoProcessor,
    Qwen3_5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)


MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATASET_ID = "HuggingFaceM4/ChartQA"


class ChartQACollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, examples):
        prompts, images, answers = [], [], []
        for row in examples:
            question = row["query"] + "\nAnswer with just the value or short phrase."
            messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": question},
            ]}]
            prompts.append(self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ))
            images.append(row["image"].convert("RGB"))
            answers.append(row["label"][0] + self.processor.tokenizer.eos_token)

        # 问题左侧补齐，答案右侧补齐，拼接后问题和答案之间没有 padding。
        batch = self.processor(
            text=prompts, images=images, padding=True, padding_side="left",
            return_mm_token_type_ids=True, add_special_tokens=False, return_tensors="pt",
        )
        targets = self.processor.tokenizer(
            answers, padding=True, padding_side="right", add_special_tokens=False, return_tensors="pt",
        )
        prompt_ids = batch["input_ids"]
        batch["input_ids"] = torch.cat([prompt_ids, targets.input_ids], dim=1)
        batch["attention_mask"] = torch.cat([batch["attention_mask"], targets.attention_mask], dim=1)
        batch["mm_token_type_ids"] = torch.cat(
            [batch["mm_token_type_ids"], torch.zeros_like(targets.input_ids)], dim=1,
        )
        # 只监督答案和结束符。图像、问题、模板前缀和 padding 的标签都是 -100。
        answer_labels = targets.input_ids.masked_fill(targets.attention_mask == 0, -100)
        batch["labels"] = torch.cat([torch.full_like(prompt_ids, -100), answer_labels], dim=1)
        return batch


def load_lora_model(model_id, dtype):
    base = Qwen3_5ForConditionalGeneration.from_pretrained(model_id, dtype=dtype)
    base.config.text_config.use_cache = False
    # Qwen3.5 的语言骨干混用两种注意力。这里给标准自注意力层的 Q、V 加 LoRA。
    config = LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, bias="none",
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
    )
    model = get_peft_model(base, config)
    model.print_trainable_parameters()
    return model


def load_split(split, limit):
    data = load_dataset(DATASET_ID, split=split)
    if limit is not None:
        data = data.shuffle(seed=42).select(range(min(limit, len(data))))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--output-dir", default="outputs/qwen35-chartqa")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--val-samples", type=int)
    parser.add_argument("--resume-from-checkpoint", metavar="PATH")
    args = parser.parse_args()
    if any(n is not None and n < 1 for n in (args.epochs, args.grad_accum, args.train_samples, args.val_samples)):
        parser.error("epochs、grad-accum 和样本数必须为正整数")

    set_seed(42)
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32
    processor = AutoProcessor.from_pretrained(args.model)
    # 控制每张图的视觉 token 数。此模型一个合并后的 token 对应 32×32 像素。
    processor.image_processor.size["longest_edge"] = 512 * 32 * 32
    model = load_lora_model(args.model, dtype)

    train_data = load_split("train", args.train_samples)
    val_data = load_split("val", args.val_samples)
    training = TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=args.epochs,
        learning_rate=args.learning_rate, gradient_accumulation_steps=args.grad_accum,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        bf16=bf16, fp16=cuda and not bf16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch", prediction_loss_only=True,
        save_strategy="steps", save_steps=250, save_total_limit=2,
        logging_steps=10, logging_first_step=True, report_to="none",
        remove_unused_columns=False, label_names=["labels"], use_cpu=not cuda,
    )
    trainer = Trainer(
        model=model, args=training, processing_class=processor,
        train_dataset=train_data, eval_dataset=val_data, data_collator=ChartQACollator(processor),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(Path(args.output_dir) / "adapter"))


if __name__ == "__main__":
    main()
