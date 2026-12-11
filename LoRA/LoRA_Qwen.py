"""用指令和有序子任务做 LoRA 监督微调。用 --predict 对同一条指令比较训练前后的输出。"""

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Qwen3_5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)


MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATA_DIR = Path(__file__).resolve().parent.parent / "dataset"
SYSTEM_PROMPT = (
    "把家务指令拆成可执行的子任务。只说“收拾桌子”时，默认是饭后的餐桌。"
    "按用户描述的现场和要求调整步骤，跳过已经完成的动作。"
    "每行写一个带序号的简短动作，按执行顺序排列。"
)


def prompt_ids(tokenizer, instruction):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
    ]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )


def encode_plan(row, tokenizer):
    instruction, steps = row["instruction"], row["steps"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction 需要是非空字符串")
    if not isinstance(steps, list) or not steps or not all(isinstance(s, str) and s.strip() for s in steps):
        raise ValueError(f"指令 {instruction!r} 的 steps 需要是有序的非空动作列表")
    prompt = prompt_ids(tokenizer, instruction)
    plan = "\n".join(f"{i}. {step.strip()}" for i, step in enumerate(steps, 1))
    answer = tokenizer.encode(plan, add_special_tokens=False) + [tokenizer.eos_token_id]
    # 因果语言模型内部会移位。只用步骤和结束符计算损失。
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


def add_lora(base):
    base.config.text_config.use_cache = False
    # Qwen3.5 的语言骨干混用两种注意力。这里给标准自注意力层的 Q、V 加 LoRA。
    config = LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
    )
    model = get_peft_model(base, config)
    model.print_trainable_parameters()
    return model


def load_plans(path, tokenizer, limit):
    data = load_dataset("json", data_files=str(path), split="train")
    if limit is not None:
        data = data.shuffle(seed=42).select(range(min(limit, len(data))))
    return data.map(encode_plan, fn_kwargs={"tokenizer": tokenizer}, remove_columns=data.column_names)


@torch.inference_mode()
def predict(model, tokenizer, instruction):
    model.eval()
    ids = torch.tensor([prompt_ids(tokenizer, instruction)], device=model.device)
    result = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
        max_new_tokens=160, pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(result[0, ids.size(1):], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--train-file", type=Path, default=DATA_DIR / "subtask_train.jsonl")
    parser.add_argument("--val-file", type=Path, default=DATA_DIR / "subtask_val.jsonl")
    parser.add_argument("--predict", metavar="指令", help="生成一份子任务清单")
    parser.add_argument("--adapter", metavar="PATH", help="预测时加载的 LoRA 目录，省略时使用基础模型")
    parser.add_argument("--output-dir", default="outputs/qwen35-subtasks")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--val-samples", type=int)
    parser.add_argument("--resume-from-checkpoint", metavar="PATH")
    args = parser.parse_args()
    if args.adapter and args.predict is None:
        parser.error("--adapter 与 --predict 一起使用")
    if any(n is not None and n < 1 for n in (args.epochs, args.grad_accum, args.train_samples, args.val_samples)):
        parser.error("epochs、grad-accum 和样本数必须为正整数")

    set_seed(42)
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="right")
    base = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, dtype=dtype)
    if args.predict is not None:
        model = PeftModel.from_pretrained(base, args.adapter) if args.adapter else base
        model.to("cuda" if cuda else "cpu")
        print(predict(model, tokenizer, args.predict))
        return

    model = add_lora(base)
    train_data = load_plans(args.train_file, tokenizer, args.train_samples)
    val_data = load_plans(args.val_file, tokenizer, args.val_samples)
    training = TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=args.epochs,
        learning_rate=args.learning_rate, gradient_accumulation_steps=args.grad_accum,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        bf16=bf16, fp16=cuda and not bf16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch", prediction_loss_only=True,
        save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=1, report_to="none",
        remove_unused_columns=False, label_names=["labels"], use_cpu=not cuda,
    )
    trainer = Trainer(
        model=model, args=training, processing_class=tokenizer,
        train_dataset=train_data, eval_dataset=val_data,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(Path(args.output_dir) / "adapter"))


if __name__ == "__main__":
    main()
