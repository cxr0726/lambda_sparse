# L-9 冻结 VLM 的 P1-A 训练

[新配置](sparse5_midtrain100k_freezevlm_p1a.train.json) 从原始 `lambda0-midtrain-100k` 权重开始，训练动作专家和 Sparse5 动作头 40,000 步。学习率为 `1e-4`，开启 95% 随机裁切、±5° 旋转和颜色增强。保留 50 帧预测、4 份流噪声和非 RTC 训练。

## 启动

从仓库根目录执行。默认 `data/l9_v2_new/` 下包含 `l9_v2/`、`l9_v2_p1a/` 和 `l9_v2_p1a_stage3_bundle/`。数据在别处时给两条命令同时加上 `--data-root "$root" --data "$root/l9_v2_p1a_stage3_bundle"`。

```bash
config=configs/lambda0/posttrain/partymimic_l9/sparse5_midtrain100k_freezevlm_p1a.train.json
.venv/bin/lambda0 train --config "$config" --check-only
.venv/bin/lambda0 train --config "$config"
```

- 单卡默认每批 8 条，累积 4 次，每次更新共 32 条。VLM 和动作专家均关闭梯度检查点，与 [冻结 VLM 基线](sparse5_midtrain100k.train.json) 一致。多卡时需保证卡数、每批样本数和累积次数的乘积为 32。
- 输出到 `outputs/l9_v2_p1a_sparse5_posttrain_freeze_vlm`，每 10,000 步保存一次，自动续训。实测含训练状态的单个检查点约 9.6 GiB，四份约 38 GiB。对照实验请用独立的 `--output`，避免续训上一组权重。
- 无需重新执行 `prepare`。沿用按母布局划分的 197 条训练数据和 3 条验证数据。完整轨迹与操作片段使用训练集合并计算的同一套归一化统计量。

## 训练时的两项调整

1. `training.proprio_augmentation.phase = "apple_pregrasp"` 选取阶段 4 开始至右手首次闭合指令达到 0.5 前的观测。逐个块起点以 15% 概率选中，仅给归一化本体 `[29:36]` 七个右臂关节独立叠加标准差 0.03 的高斯噪声。在生成干净的离散 VLM 状态后加噪，同一观测的动作序列和 4 份流噪声共用同一份扰动。阶段和闭手时间仅用于训练样本筛选。将 `phase` 设为 `"all"` 可测试整条轨迹，设 `enabled = false` 可单独关闭扰动。
2. `training.sparse5_static_tail_weight = 0.25` 只降低静止尾段作为训练块起点的权重。在阶段 5 从末帧向前找六个关键点位姿及两手指令逐值相同的连续区间，保留首次到达该姿态的帧为原权重。每个重复帧的权重为普通帧的 1/4，再对全训练集一起归一化。设为 1 可恢复原来的均匀采样。所有跨入尾段的动作标签、有效掩码、验证集和推理保持原样。

## 当前数据核对

预检输出中的 `sparse5_sampling` 根据训练集的有效起点计算。当前 99 条完整轨迹和 98 条操作片段合计 161,031 个起点，27,483 个处于伸手窗口。191 条末尾有 50 个重复帧，6 条因起身回正只有 9 个。指令保持相同期间，实测机器人仍可能在调整。

| 统计口径 | 原均匀采样 | 尾段权重 0.25 |
| --- | ---: | ---: |
| 阶段 5 全部起点，含撤手和回正 | 11.38% | 7.23% |
| 其中重复静止起点占全部起点比例 | 5.96% | 1.56% |
| 重复静止行占所有有效动作行比例，含跨入尾段的窗口 | 6.15% | 3.90% |
| 苹果伸手和预抓取起点 | 17.07% | 17.87% |

按新分布约 2.68% 的全部训练观测会被扰动。设置主要针对伸手时对本体姿态的依赖。数据和训练流程检查无法预测闭环成功率。建议保持数据、训练步数和尾段权重相同，以关闭扰动的配置为对照，分开比较到桌、抬果、重复闭手、投递和末段站稳。

## 保存检查点后同步运行 MuJoCo

这份配置默认开启 `training.l9_checkpoint_eval`。训练机使用本仓库的 `dev` 和 [PartyMimic 的 remote_deploy 部署说明](https://github.com/cxr0726/partymimic_sparse/blob/remote_deploy/docs/l9_checkpoint_eval.md)。先按该说明解包运行资产并预检 EGL、Sparse5 和 75 个起点。两个仓库建议同级，模拟器目录名为 `PartyMimic`，也可设置 `L9_PARTYMIMIC_ROOT`。两套 Python 环境相互独立。

每次保存完成，训练同步等待 50 条完整训练布局和 25 条放篮后 P1-A 训练片段闭环评估，再继续原有验证和训练。抽样固定种子 297，全部检查点复用同一组和顺序。P1-A 每个母布局只随机选一个变体，从真实首帧接管，不执行示范后缀。训练集的分组成功率只用于跟踪拟合和执行，独立验证仍按原有流程运行。

```bash
out=outputs/l9_v2_p1a_sparse5_posttrain_freeze_vlm
tail -F "$out/vla_eval/eval.log"
```

逐局日志实时追加，分组统计写入 `vla_eval/ckpt-*/summary.json`。评估进程额外占用推理显存，默认使用主进程所在 GPU，可设置 `L9_EVAL_DEVICE`。异常或两小时超时会标记未完成并继续训练，检查 `vla_eval/ckpt-*/runner.log`。恢复同一检查点时会跳过已完成局。只想训练时，在训练命令加 `--no-l9-checkpoint-eval`。
