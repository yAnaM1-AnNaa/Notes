# 让 Qwen3.5 看现场、拆任务、做规划

同一句“看图收走桌上的餐具，最后擦桌子”，在第一张图里要收盘子、收杯子、擦桌子，在第二张图里只要收盘子、擦桌子。示例用支持图文输入的 `Qwen/Qwen3.5-0.8B` 和一份专门学习拆分动作的 LoRA。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.5-0.8B)

| 图一 | 图二 |
| --- | --- |
| ![桌上有盘子和杯子](../../dataset/table_scenes/table_01.png) | ![同一张桌子上只剩盘子](../../dataset/table_scenes/table_02.png) |

## 先看模型怎样选分支

从 [plan.py](plan.py) 的 `make_plan` 读起。简单请求经过判断和规划两次调用，复杂请求在中间多一次拆分。

| 阶段 | 输入和输出 | 拆分 LoRA |
| --- | --- | --- |
| 判断 | 读原指令和可选图片，比较下一个 token 为 A（需要拆分）和 B（直接处理）的分数 | 关闭 |
| 拆分 | 选 A 时生成有序子任务。选 B 时跳过这一步 | 打开 |
| 规划 | 再看原指令和图片，结合已有子任务说明具体做法，或直接回答简单请求 | 关闭 |

模型决定走哪条路，Python 用 `with model.disable_adapter()` 控制开关。离开这个代码块就恢复拆分 LoRA。路由判断依赖原模型读提示的能力，两阶段训练都只教拆分。这个例子逐条处理请求，每个阶段都重新编码输入。[PEFT 适配器接口](https://huggingface.co/docs/peft/package_reference/peft_model#peft.PeftModel.disable_adapter)

验证集有一对相同指令的图，可以检查模型是否看图选路。第四张图还有杯盘，预期选 A。第五张图只剩碎屑，只需擦桌子，预期选 B。[第四张图](../../dataset/table_scenes/table_04.png) · [第五张图](../../dataset/table_scenes/table_05.png)

## 两阶段怎样训练

1. **监督微调（SFT）**。[sft.py](sft.py) 把标注的动作和结束符接在图文提示后，只有这些回答 token 参与交叉熵损失。复用仓库里 [Q、V 的 LoRA 配置](../../LoRA/LoRA_Qwen.py)，更新语言骨干标准自注意力层的两个投影，视觉编码器和原模型权重冻结。
2. **GRPO 后训练**。[grpo.py](grpo.py) 把 SFT 适配器载入为可训练策略。对每条指令和同一张图采样四份回答，用组内相对奖励和[裁剪损失](../../RL_posttrain/GRPO_Qwen.py)更新策略。每组采样时的概率用于计算新旧策略比值，另一份冻结的 SFT 适配器提供 KL 参考。两份适配器共用一个基座，最终只保存更新后的那份。

[data.py](data.py) 给每份回答打分。动作按标注名称匹配，缺漏、重复和多余动作都会降低得分。`before` 列出必须满足的先后关系，所以先收杯子或先收盘子都能得满分，先擦桌子会扣分。编号格式占少量分值。这个分数适合检查示例中的有限动作，同义改写也可能丢分。

训练集和验证集分别读取各自的文字 JSONL 和新增的 `subtask_vl_*.jsonl`。图文记录通过 `image` 引用 `dataset/table_scenes/` 中的 PNG。[model.py](model.py) 用处理器把图片变成像素张量和视觉占位 token。SFT、GRPO、路由与规划共用这条输入路径。[Transformers 图文模型接口](https://huggingface.co/docs/transformers/model_doc/qwen3_5#transformers.Qwen3_5ForConditionalGeneration)

## 从仓库根目录运行

**只看示例**。这条命令只用 Python 标准库，会显示两条人工标注，并算出把第一张图的答案套到第二张图上会得多少分。

```console
python -m projects.qwen35_vl
```

**训练与推理入口**。有算力时先激活项目的 `.venv`，再按下面的顺序安装依赖和运行。`sft` 也接受 `--model 本地模型目录`。

```console
uv pip install "transformers[torch,vision]==5.27.0" "peft==0.22.0" datasets
python -m projects.qwen35_vl sft
python -m projects.qwen35_vl grpo
python -m projects.qwen35_vl plan "把图中剩下的餐具拿走，再把桌面擦干净。" --image dataset/table_scenes/table_04.png
```

两阶段分别写入 `outputs/qwen35_vl/sft` 和 `outputs/qwen35_vl/grpo`。`plan` 默认用后者，也可用 `--adapter outputs/qwen35_vl/sft` 查看监督微调阶段的结果。SFT 输出验证集损失，GRPO 输出验证集的平均拆分奖励。16 条训练样本和 6 条验证样本用来演示数据流，实际拆分能力和路由准确率需要训练后检验。
