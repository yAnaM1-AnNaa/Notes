import argparse
import re

import torch


MODEL_ID = "Qwen/Qwen3.5-0.8B"
SYSTEM = (
    "把餐后收桌子的指令拆成动作。可选动作有：收碗筷、收盘子、擦桌子。"
    "每行只写一个动作，跳过已完成的动作，遵守用户要求。"
)
# 左边是给 Qwen 的题目，右边是打分时才用的参考动作。
TASKS = [
    ("收拾桌子。", ["收碗筷", "收盘子", "擦桌子"]),
    ("盘子已经收走了，帮我收拾桌子。", ["收碗筷", "擦桌子"]),
    ("收走餐具就好，先别擦桌子。", ["收碗筷", "收盘子"]),
]


def plan_reward(text, expected):
    """读完一整条回答，返回一个 0 到 1 的分数。这个函数由人写规则，无需训练。"""
    # 第一步：把回答拆成动作行。允许写“1. 收碗筷”或“收碗筷”，空行跳过。
    # 这里的动作词表很小，按名称精确匹配；例如“拿走餐盘”不会自动匹配“收盘子”。
    actions = [re.sub(r"^\d+[.、．)]\s*", "", line.strip())
               for line in text.splitlines() if line.strip()]

    # 第二步：看做对了几个不同的动作。set 只在计算命中数时去重。
    # 分数 = 2 × 命中数 / (写出的动作数 + 应做的动作数)。
    # 例如应该做三项，只写对两项，得 2×2/(2+3) = 0.8。
    # 三项都写对但多写一行，得 2×3/(4+3) ≈ 0.857。重复同一项也算多写一行。
    hits = len(set(actions).intersection(expected))
    score = 2 * hits / (len(actions) + len(expected))

    # 第三步：检查先后关系。碗筷和盘子谁先收都行；擦完又收餐具，分数减半。
    if "擦桌子" in actions:
        after_wiping = actions[actions.index("擦桌子") + 1:]
        if "收碗筷" in after_wiping or "收盘子" in after_wiping:
            score *= 0.5
    return score


def group_advantages(rewards):
    # 一道题采样 G 个回答，只在这 G 个分数之间比较。全部同分时优势都是 0。
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)


def show_rewards(answers, expected, device="cpu"):
    rewards = torch.tensor([plan_reward(text, expected) for text in answers], device=device)
    advantages = group_advantages(rewards)
    for i, text in enumerate(answers):
        print(f"回答 {i+1}: {text!r}  reward={rewards[i].item():.3f}  "
              f"advantage={advantages[i].item():+.3f}")
    if (advantages == 0).all():
        print("本组回答同分，奖励项没有提供偏向某个回答的学习信号。")
    return advantages


@torch.no_grad()
def sample_group(model, tokenizer, prompt, group_size, max_tokens):
    # 同一个 prompt 复制 G 份，每次从词表里抽一个 token，拼回去后再预测下一个。
    ids = prompt.repeat(group_size, 1)
    eos = model.generation_config.eos_token_id
    eos = torch.as_tensor(eos if eos is not None else tokenizer.eos_token_id, device=ids.device)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    active = torch.ones(group_size, dtype=torch.bool, device=ids.device)
    old_logps, masks = [], []
    for _ in range(max_tokens):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        # logp 是概率的自然对数。例如概率 0.5 对应 logp 约 -0.693；越接近 0，概率越高。
        log_probs = logits.log_softmax(dim=-1)                 # (G, 词表大小)
        token = torch.multinomial(log_probs.exp(), 1)          # (G, 1)
        token = torch.where(active[:, None], token, pad)
        old_logps.append(log_probs.gather(1, token).squeeze(1))
        masks.append(active)                                  # 第一个结束符 EOS 也算回答的一部分
        ids = torch.cat([ids, token], dim=1)
        active = active & ~torch.isin(token[:, 0], eos)
        if not active.any():
            break
    return ids, torch.stack(old_logps, dim=1), torch.stack(masks, dim=1)


def token_logps(model, ids, prompt_len, mask):
    # 例：输入 [题, A, B, EOS]，取“题”处的分布给 A 打分，取 A 处的分布给 B 打分。
    # 一次前向能算完整个回答，各位置的因果注意力只看得到自己及之前的 token。
    answer_ids = ids[:, prompt_len:]                          # (G, T)
    prompt_mask = torch.ones_like(ids[:, :prompt_len], dtype=torch.bool)
    attention_mask = torch.cat([prompt_mask, mask], dim=1)
    logits = model(input_ids=ids, attention_mask=attention_mask, use_cache=False,
                   logits_to_keep=answer_ids.size(1) + 1).logits
    log_probs = logits[:, :-1].float().log_softmax(dim=-1)     # (G, T, 词表大小)
    return log_probs.gather(-1, answer_ids.unsqueeze(-1)).squeeze(-1)


def grpo_loss(logp, old_logp, ref_logp, advantage, mask, eps=0.2, beta=0.04):
    # GRPO.py 中每个回答只有一次选择。这里每个回答有 T 次选 token，logp 形状为 (G, T)。
    # 一条回答只收到一个 reward。它的 advantage 扩成 (G, 1)，广播到这条回答的有效 token。
    # 每个 token 共用这个优势，但选中它的概率、概率比和梯度都可以不同。
    ratio = (logp - old_logp).exp()
    clipped = ratio.clamp(1 - eps, 1 + eps)
    gain = torch.minimum(ratio * advantage[:, None], clipped * advantage[:, None])
    delta = ref_logp - logp
    kl = delta.exp() - 1 - delta
    token_loss = -gain + beta * kl
    # 每条回答先按自己的有效长度取平均，再对 G 条回答取平均。补齐位置不参与训练。
    return ((token_loss * mask).sum(dim=1) / mask.sum(dim=1)).mean()


def train(args):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, dtype=dtype)
    config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)")
    model = get_peft_model(base, config).to(device)
    model.eval()  # 关闭 dropout 以便比较概率；下方的 loss.backward() 仍会更新 LoRA 的梯度。
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)

    for step in range(args.rounds):
        question, expected = TASKS[step % len(TASKS)]
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                               return_tensors="pt", return_dict=False).to(device)
        ids, old_logp, mask = sample_group(model, tokenizer, prompt, group_size=4, max_tokens=args.max_tokens)
        answer_ids = ids[:, prompt.size(1):]
        answers = tokenizer.batch_decode(answer_ids, skip_special_tokens=True)
        print(f"\n第 {step+1} 轮：{question}  参考动作：{expected}")
        advantage = show_rewards(answers, expected, device)

        # old_logp 来自本轮采样时的策略。关掉 LoRA 得到固定的基础模型，算出 ref_logp。
        with torch.no_grad(), model.disable_adapter():
            ref_logp = token_logps(model, ids, prompt.size(1), mask)
        for update in range(2):
            logp = token_logps(model, ids, prompt.size(1), mask)
            loss = grpo_loss(logp, old_logp, ref_logp, advantage, mask)
            if step == 0 and update == 1:
                # 已更新一次，回头看同一条回答里各 token 的概率变了多少。
                i = advantage.abs().argmax().item()
                print(f"回答 {i+1} 的有效 token，共享优势 {advantage[i].item():+.3f}")
                print("token_id   单个 token 解码    采样时 logp    更新后 logp")
                for j in range(mask[i].sum().item()):
                    token_id = answer_ids[i, j].item()
                    # 有些中文字拆成多个字节 token，单独解码时可能显示为替换符 �。
                    print(f"{token_id:8}   {tokenizer.decode([token_id])!r:14} "
                          f"{old_logp[i, j].item():9.4f}    {logp[i, j].item():9.4f}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.save_pretrained(args.output_dir)
    print(f"LoRA 已保存到 {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward-demo", action="store_true", help="用四条手写回答演示 reward 和优势")
    parser.add_argument("--model", default=MODEL_ID, help="Qwen3.5 模型名或本地权重目录")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--output-dir", default="outputs/grpo-qwen-subtasks")
    args = parser.parse_args()
    if args.reward_demo:
        print("题目：收拾桌子。下面四条回答是打分示例。")
        show_rewards(["收碗筷\n收盘子\n擦桌子", "收碗筷\n擦桌子", "擦桌子\n收盘子\n收碗筷", "整理书架"],
                     TASKS[0][1])
    elif args.rounds < 1 or args.max_tokens < 1:
        parser.error("--rounds 和 --max-tokens 必须是正整数")
    else:
        train(args)
