import torch
import torch.nn as nn
import torch.nn.functional as F

class GRPOLoss(nn.Module):
    def __init__(self, eps=0.2, beta=0.04):
        super().__init__()
        self.eps = eps      # 策略概率比的裁剪范围
        self.beta = beta    # KL 惩罚的权重

    def forward(self, logp, old_logp, ref_logp, rewards):
        # 输入形状均为 (B, G)，B 是题目数，G 是每题采样的回答数
        mean = rewards.mean(dim=1, keepdim=True)
        std = rewards.std(dim=1, keepdim=True, unbiased=False)
        advantage = (rewards - mean) / (std + 1e-6)

        # 当前策略与采样时策略，对同一个回答给出的概率之比
        ratio = (logp - old_logp).exp() # 新旧策略的概率比
        clipped_ratio = ratio.clamp(1 - self.eps, 1 + self.eps) # 裁剪后的概率比
        gain = torch.minimum(ratio * advantage, clipped_ratio * advantage) # 保守估计的策略收益
        
        # 用采样到的回答估计当前策略与参考策略之间的 KL 散度
        delta = ref_logp - logp
        kl = delta.exp() - 1 - delta

        return (-gain + self.beta * kl).mean()


if __name__ == "__main__":
    torch.manual_seed(0)

    prompts = torch.arange(4)                  # 题目：[0, 1, 2, 3]
    targets = prompts % 2                      # 答案：[0, 1, 0, 1]
    policy = nn.Embedding(4, 2)                # 每道题对应两个答案的 logits
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.1)

    # 先做 5 步监督微调，得到 GRPO 的起始模型
    for _ in range(5):
        loss = F.cross_entropy(policy(prompts), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 只有 4 道题，可以直接缓存参考模型在所有题上的输出
    with torch.no_grad():
        ref = policy(prompts).log_softmax(dim=-1)  # (4, 2)

    criterion = GRPOLoss()
    for _ in range(20):
        with torch.no_grad():
            old = policy(prompts).log_softmax(dim=-1)
            answers = torch.multinomial(old.exp(), 8, replacement=True)  # (4, 8)
            rewards = (answers == targets[:, None]).float()

            # 取出每个实际采样答案的 log 概率
            old_logp = old.gather(1, answers)
            ref_logp = ref.gather(1, answers)

        # 同一批回答更新两次，old_logp 在这两次更新中保持固定
        for _ in range(2):
            logp = policy(prompts).log_softmax(dim=-1).gather(1, answers)
            loss = criterion(logp, old_logp, ref_logp, rewards)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        final = policy(prompts).softmax(dim=-1)
        print("GRPO 前：", ref.exp().gather(1, targets[:, None]).mean().item())
        print("GRPO 后：", final.gather(1, targets[:, None]).mean().item())