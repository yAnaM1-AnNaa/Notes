import torch.nn.functional as F


def gpt3_pretraining_loss(model, token_ids):
    """token_ids 是 (B, T) 的整数张量。B 为文本条数，T 为每条文本的 token 数。"""
    # 1. 用同一条文本切出两份，目标比输入向后错开一格。
    # 原文 [我, 爱, 猫] → 输入 [我, 爱]，目标 [爱, 猫]。
    input_ids = token_ids[:, :-1]                        # shape (B, T-1)
    targets = token_ids[:, 1:]                           # (B, T-1)

    # 2. 模型给每个位置的所有候选 token 打分。V 是词表大小。
    # logits[b, t, v] 是文本 b 在位置 t 给候选词 v 的原始分数，可以为负，也不要求加起来等于 1。
    logits = model(input_ids)                            # (B, T-1, V)

    # 3. 把文本和位置两维合并，每一行代表一次预测，保留完整的 V 列候选分数。
    # targets 对应行只存正确 token 的编号，交叉熵用它找到正确答案所在的列。
    vocab_size = logits.size(-1)
    scores = logits.reshape(-1, vocab_size)              # (B*(T-1), V)
    correct_ids = targets.reshape(-1)                    # (B*(T-1),)

    # 4. cross_entropy 内部用 log_softmax 稳定地计算对数概率，直接传 logits 即可。
    # 单个位置的损失 = -ln(正确 token 的概率)。模型给正确答案的概率越高，损失越接近 0。
    # 例如词表顺序为 [我, 爱, 猫]，假设两个位置的 softmax 概率分别是：
    #   看到「我」   → [0.25, 0.50, 0.25]，取「爱」的 0.50，损失约 0.693。
    #   看到「我爱」 → [0.10, 0.15, 0.75]，取「猫」的 0.75，损失约 0.288。
    per_token_loss = F.cross_entropy(scores, correct_ids, reduction="none")

    # 5. 所有文本、所有预测位置一起取平均。上例得到 (0.693 + 0.288) / 2 ≈ 0.490。
    # 返回的是保留计算图的标量；训练时 loss.backward() 会计算各参数的梯度。
    return per_token_loss.mean()


if __name__ == "__main__":
    # 从 Notes 根目录用 python -m train.gpt3_loss 可查看一次前向计算。
    import torch
    from classic_models.GPT3 import GPT3

    model = GPT3(vocab_size=3, embed_dim=32, depth=2, num_heads=4)
    tokens = torch.tensor([[0, 1, 2]])                   # 一条文本「我 爱 猫」
    loss = gpt3_pretraining_loss(model, tokens)
    print(loss.item())                                   # 随机初始化的模型会给出自己的概率
