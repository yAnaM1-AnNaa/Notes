"""经典 VLN 入门：Room-to-Room（R2R，CVPR 2018）Seq2Seq 基线的训练 loss。

GPT-3 给词表里的每个 token 打分；这个导航模型根据指令、当前图像和之前的动作，
给六个动作打分：左转、右转、抬头、低头、前进、停止。两者都用交叉熵。

正确动作从哪里来？训练环境知道导航图和目标视点。它从机器人当前的位置找通向
目标的最短路，再根据相机朝向决定该转动还是前进。到达目标视点时，专家给出 STOP。
teacher forcing 让机器人执行专家动作；student forcing 可以按模型给出的概率采样。
两种情况下，每一步的监督标签都取自机器人实际所在的位置。

对照作者源码：
  生成专家动作：https://github.com/peteanderson80/Matterport3DSimulator/blob/master/tasks/R2R/env.py#L157
  动作编号、标签与 loss：https://github.com/peteanderson80/Matterport3DSimulator/blob/master/tasks/R2R/agent.py#L128
  完整路线的评测入口：https://github.com/peteanderson80/Matterport3DSimulator/blob/master/tasks/R2R/eval.py#L47
"""

import torch
import torch.nn.functional as F


# 输出列：0 左转、1 右转、2 抬头、3 低头、4 前进、5 停止。
# 原项目还用 6 表示解码器的初始输入 <start>，用 7 标记无需监督的位置 <ignore>。
FORWARD = 4
STOP = 5
IGNORE = 7


def r2r_action_loss(action_logits, teacher_actions, can_move_forward):
    """把一次导航中各时刻收集的张量按时间堆叠，计算原项目用于反向传播的标量。

    action_logits:    (T, B, 6) 浮点数，每一步、每个机器人对六个动作的原始分数。
    teacher_actions:  (T, B) 整数，每个位置的专家动作编号；已标为 IGNORE 的位置跳过。
    can_move_forward: (T, B) 布尔值，当前观测中是否有能向前走到的相邻视点。
    """
    if action_logits.ndim != 3 or action_logits.size(-1) != 6 or action_logits.size(0) == 0:
        raise ValueError("action_logits 的形状应为 (T, B, 6)，且至少有一个时间步")
    if teacher_actions.shape != action_logits.shape[:2] or can_move_forward.shape != teacher_actions.shape:
        raise ValueError("专家动作和前进标记都应与 logits 的时间维、批次维对齐")
    if can_move_forward.dtype != torch.bool:
        raise TypeError("can_move_forward 要用布尔值 True / False")

    step_losses = []
    for t in range(action_logits.size(0)):
        # 1. 先屏蔽走不了的动作。分数设为负无穷后，softmax 给它的概率恰好是 0。
        scores = action_logits[t].clone()                 # (B, 6)，每行对应一个机器人
        scores[~can_move_forward[t], FORWARD] = -torch.inf

        # 2. 每行用专家动作编号选中正确列。单个动作的交叉熵 = -ln(模型给正确动作的概率)。
        # cross_entropy 内部会做 log_softmax，所以直接传原始分数。
        # STOP 是要学会的第 5 号动作，正常计分。IGNORE 是占位标签，该行 loss 为 0。
        targets = teacher_actions[t]                      # (B,)
        per_robot = F.cross_entropy(scores, targets, ignore_index=IGNORE, reduction="none")

        # 3. 同一时刻，只对有监督标签的机器人取平均。例如有两台机器人，其中一台
        # 已在终点停下且标签为 IGNORE，这一步就只除以 1。纯补齐的时间步贡献 0。
        valid_count = (targets != IGNORE).sum()
        step_losses.append(per_robot.sum() / valid_count.clamp_min(1))

    # 4. 原项目对各步的均值求和，再调用 backward()。日志另外除以配置的最大步数
    # episode_len。读训练曲线时，日志值和这里返回的反向传播标量有这个倍数差。
    return torch.stack(step_losses).sum()


if __name__ == "__main__":
    # 两条路线的最后两步，假设执行专家动作。机器人 B 比 A 早一步到达终点。
    #          机器人 A                     机器人 B
    # t=0      向前走到终点                 在终点，应当 STOP
    # t=1      在终点，应当 STOP            已在终点停下，填 IGNORE
    targets = torch.tensor([[FORWARD, STOP], [STOP, IGNORE]])
    can_move = torch.tensor([[True, False], [True, False]])

    # 为了能手算，这里先选相对权重 w，再用 ln(w) 构造 logits。
    # softmax(ln(w)) 会将可选动作的权重除以它们的总和。真实训练直接使用模型输出。
    weights = torch.tensor([
        [[1, 1, 1, 1, 5, 1], [1, 1, 1, 1, 99, 12]],  # t=0，B 的前进权重 99 会被屏蔽
        [[1, 1, 1, 1, 1, 20], [1, 1, 1, 1, 1, 1]],   # t=1，B 的整行由 IGNORE 忽略
    ], dtype=torch.float32)
    loss = r2r_action_loss(weights.log(), targets, can_move)

    # t=0：A 给前进的概率是 5/10，B 给 STOP 的概率是 12/16。
    #      两个有效动作的平均损失 = (-ln(0.50) - ln(0.75)) / 2 ≈ 0.490415。
    # t=1：只有 A 给 STOP 的概率参与计算，平均损失 = -ln(20/25) ≈ 0.223144。
    print(f"R2R 训练 loss = {loss.item():.6f}")           # 两步相加 ≈ 0.713558
