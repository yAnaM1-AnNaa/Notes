"""第二阶段，对同一现场采样四份拆分结果，用组内奖励继续更新 SFT 学到的 LoRA。"""

import torch

from RL_posttrain.GRPO_Qwen import group_advantages, grpo_loss
from .data import GRPO_DIR, SFT_DIR, load_examples, step_reward
from .model import SPLIT_TASK, append_answer, encode_prompt, generate_text, load_adapter


def completion_mask(answer_ids, eos_ids):
    """第一个结束符也参与计分，其后为补齐位置。"""
    ended = torch.isin(answer_ids, answer_ids.new_tensor(eos_ids))
    mask = torch.ones_like(answer_ids, dtype=torch.bool)
    mask[:, 1:] = ended[:, :-1].cumsum(dim=1) == 0
    return mask


def token_logps(model, batch, answer_ids):
    # 回答的第一个 token 由提示词的最后一个位置预测。
    logits = model(**batch, use_cache=False, logits_to_keep=answer_ids.size(1) + 1).logits
    logps = logits[:, :-1].float().log_softmax(dim=-1)
    return logps.gather(-1, answer_ids.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def sample_answers(model, processor, row, max_new_tokens=96):
    prompt = encode_prompt(processor, SPLIT_TASK, row["instruction"], row.get("image"), copies=4)
    prompt = prompt.to(model.device)
    # 直接从模型的 softmax 采样，使采样分布与下面重算 log 概率时一致。
    ids = model.generate(
        **prompt, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
        repetition_penalty=1.0, max_new_tokens=max_new_tokens,
    )
    answer_ids = ids[:, prompt["input_ids"].size(1):]
    mask = completion_mask(answer_ids, model.generation_config.eos_token_id)
    batch = append_answer(prompt, answer_ids, mask)
    answers = processor.tokenizer.batch_decode(answer_ids, skip_special_tokens=True)
    rewards = torch.tensor([step_reward(text, row) for text in answers], device=model.device)
    return batch, answer_ids, mask, rewards


def train_group(model, processor, optimizer, row):
    batch, answer_ids, mask, rewards = sample_answers(model, processor, row)
    advantages = group_advantages(rewards)
    with torch.no_grad():
        old_logps = token_logps(model, batch, answer_ids)
        model.set_adapter("sft_reference", inference_mode=True)
        try:
            ref_logps = token_logps(model, batch, answer_ids)
        finally:
            model.set_adapter("default")

    # 在同一批回答上更新两次。采样时的概率和 SFT 参考概率都固定。
    for _ in range(2):
        optimizer.zero_grad()
        logps = token_logps(model, batch, answer_ids)
        loss = grpo_loss(logps, old_logps, ref_logps, advantages, mask)
        loss.backward()
        optimizer.step()
    return rewards.mean().item()


def train(sft_dir=SFT_DIR, output=GRPO_DIR):
    torch.manual_seed(42)
    model, processor = load_adapter(sft_dir, trainable=True)
    model.load_adapter(sft_dir, adapter_name="sft_reference", is_trainable=False)
    model.set_adapter("default")
    model.eval()   # 关闭 dropout，让采样和重新计算的 token 概率可比。梯度仍然可用。
    trainable = (p for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=0.0)
    for row in load_examples("train"):
        reward = train_group(model, processor, optimizer, row)
        print(f"{row['instruction']}  组内平均奖励 {reward:.2f}")

    val_scores = []
    for row in load_examples("val"):
        answer = generate_text(model, processor, SPLIT_TASK, row["instruction"], row.get("image"))
        val_scores.append(step_reward(answer, row))
    print(f"验证集平均拆分奖励 {sum(val_scores) / len(val_scores):.2f}")
    model.save_pretrained(output, selected_adapters=["default"])
