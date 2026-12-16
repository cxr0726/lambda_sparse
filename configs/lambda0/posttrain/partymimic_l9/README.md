# L-9 P1-A 训练

## 模块三恢复混训

直接修改仓库中的 [Round 1 训练 JSON](sparse5_lora32_recovery_round1.train.json)。[启动脚本](../../../../scripts/l9_round1/run.sh) 负责环境和启动，训练时只传 `--config`。`STEPS` 和 `BATCH_SIZE` 不再覆盖配置。相对路径从 JSON 所在目录解析，`model` 默认接续[原 LoRA32 实验](sparse5_midtrain100k_lora_r32_p1a.train.json)的 `outputs/l9_v2_p1a_sparse5_posttrain_lora_r32/ckpt-30000`。若本机目录名为 `lora32`，改 `model` 或给此检查点建软链接即可。

从合并后的完整 30k 权重保留 Sparse5 动作头，重新初始化增量适配器和优化器。冻结视觉端和 merger，训练语言 LoRA、动作专家及对应条件和动作头。沿用有效动作标量等权 MSE，`training.sparse5_block_weights=false`，非 RTC。

| 要修改的设置 | JSON 字段 | 默认值 |
| --- | --- | --- |
| 微批与全局批量 | `batch_size`、`global_batch_size` | 2、32，单卡累积 16 次。把微批改成 8 则累积 4 次 |
| 步数与学习率 | `training.iters`、`training.learning_rate` | 5,000、3e-5 |
| 离线验证与保存间隔 | `training.validation_interval`、`training.save_interval` | 500、1,000 |
| 保存后同步运行仿真 | `training.l9_checkpoint_eval` | true |
| 新实验目录 | `output` | `../../../../outputs/l9_recovery_round1_lora32` |

在 `data/l9_v2_new` 下并列放置 `l9_v2`、`l9_v2_p1a` 和 `l9_recovery_round1`。使用恢复导出器产生的 70/30 混合清单和基座统计量，无需重新计算。仿真用 [PartyMimic remote_deploy 部署说明](https://github.com/cxr0726/partymimic_sparse/tree/remote_deploy/tools/deploy/l9_round1) 中的代码和资产，原评估资产可复用。每次保存后默认无教师介入，严格 50/25 分组评估 val15、train50、p1a25。旧 P1-A 实验的 50/15 协议仅供单独复测。

```bash
# 在本仓库根目录进行数据、配置和模拟器检查
export L9_EVAL_PROTOCOL=strict25
export L9_GROUPS=val15,train50,p1a25
bash scripts/l9_round1/run.sh check
bash scripts/l9_round1/run.sh smoke
# 从 30k 启动本轮训练
bash scripts/l9_round1/run.sh train
# 同一实验中断后才使用
# bash scripts/l9_round1/run.sh resume
```

也可以沿用以前的 CLI，以下两行分别为参数预检和训练，无须与上面的训练命令重复执行。开始独立实验前改 `output`，保持新输出目录为空。

```bash
config=configs/lambda0/posttrain/partymimic_l9/sparse5_lora32_recovery_round1.train.json
.venv/bin/lambda0 train --config "$config" --check-only
.venv/bin/lambda0 train --config "$config"
```

### 原示范保留自然帧比例，恢复数据按轨迹均匀抽取

旧 LoRA32 30k 的 `training_config.json` 记录 `frame_uniform`。它的训练清单共有 161,031 个合法动作块起点，全部等概率。完整示范比 P1-A 片段长，原有两组的概率由起点数决定。下表是设计概率，单批抽样会波动。

| 训练来源 | 轨迹数 | 旧版可采起点 | 旧版起点概率 | 混训起点概率 |
| --- | ---: | ---: | ---: | ---: |
| 完整示范 | 99 | 124,673 | 77.4217% | 54.1952% |
| P1-A 片段 | 98 | 36,358 | 22.5783% | 15.8048% |
| 恢复轨迹 | 50 | — | — | 30% |

新清单的 `hierarchical_iid` 首先以 70% 和 30% 选择原示范组或恢复组。原示范组设置 `episode.mode=valid_frames`，两数据集权重分别取 124,673 和 36,358，集内每条轨迹的权重取其合法起点数，再从该轨迹均匀选起点。每个原起点概率为 `0.70 / 161031`。审计命令逐一核对原起点、条件概率和冻结的归一化统计量。

恢复组使用 `episode.mode=uniform`。每条恢复轨迹概率为 `0.30 / 50 = 0.60%`，相当于混训中原 197 条平均概率的 `(0.30 / 50) / (0.70 / 197) ≈ 1.69` 倍。相对完整示范或 P1-A 各自的组内单轨平均值，分别为 1.10 和 3.72 倍。

恢复轨的采样和截断按 `repair_spans` 在原时间轴上执行。跳过首个接管前缀、中间失败的学生段、末尾预览，教师段末尾只允许至少 5 拍有效的起点。FM 仅供诊断。恢复配置明确设置 `sparse5_block_weights=false`，与原 LoRA32 30k 一样对 53 维中的有效标量做等权均方误差。手腕和手指保留分组诊断指标。因有效动作块长度不同，30% 的起点概率不保证 30% 的有效监督行或梯度贡献。

## 冻结 ViT，语言主干 LoRA，最多 30k 步

[r32 配置](sparse5_midtrain100k_lora_r32_p1a.train.json) 和 [r16 对照](sparse5_midtrain100k_lora_p1a.train.json) 从原始 `lambda0-midtrain-100k` 开始。单卡每批 4 条，累积 8 次，有效批量 32。沿用 P1-A 全量 20k 实验的种子 297、197 条训练数据、全局均匀帧采样、颜色增强和 4 份流噪声。关闭空间裁切、旋转、本体扰动和 RTC。VLM 梯度检查点关闭，动作专家梯度检查点开启。

```bash
config=configs/lambda0/posttrain/partymimic_l9/sparse5_midtrain100k_lora_r32_p1a.train.json
.venv/bin/lambda0 train --config "$config" --check-only
.venv/bin/lambda0 train --config "$config"
```

从仓库根目录执行，两条命令可以同时加 `--batch-size 1 --gradient-accumulation-steps 32` 降低单卡显存需求。r32 检查点和日志写入 `outputs/l9_v2_p1a_sparse5_posttrain_lora_r32`。沿用下文的 50 条完整轨迹和 25 条 P1-A 同步评估，每 5,000 步保存和评估一次。30k 余弦日程下，第 20k 步的 LoRA 学习率约为 `2.65e-5`，到 30k 降到 `1e-6`。对照旧 20k 实验时要计入日程的变化。

| 组件 | 更新方式 | 可训练参数 | 峰值学习率 | 预热步数 |
| --- | --- | ---: | ---: | ---: |
| 视觉主干 ViT | 冻结并保持 eval 模式 | 0 | — | — |
| `visual.merger` | 全量更新 | 25,174,016 | `1e-5` | 500 |
| 语言主干 | 全部 186 个 Linear 的 LoRA，r=32、alpha=64 | 33,638,400 | `1e-4` | 500 |
| 动作专家、条件参数、动作空间 6 的编解码器 | 全量更新 | 174,363,981 | `1e-4` | 100 |

- `training.vlm_lora` 启用分模块训练。保留 `freeze_vlm=false`，否则整个 VLM 前向会禁用梯度。原始语言主干的权重、嵌入、归一化和卷积均冻结。适配器保留 FP32 参数，混合精度计算。配置中的 `lr_coef` 只控制适配器，`vlm_lr_coef` 控制全量更新的 merger。将 `merger` 改为 `frozen` 可以冻结整个视觉端，改为 `lora` 可给 merger 的两个 Linear 也加适配器。
- 启动后查看 `train.log` 和 `lora_modules.json`。系统按模块类型遍历，`expected_language_linears=186` 只检查总数。架构变化引起数量不符时训练会停止。r32 总可训练量应为 233,176,397。首次反向时 B 为零初始化，所以 A 的梯度为零。确认 B 的非零梯度覆盖 186/186。
- r16 对照只改动 `rank=16`、`alpha=32` 和输出目录 `..._lora_r16`。语言适配器有 16,819,200 个参数，总可训练量为 216,357,197。两档缩放均为 2。切换 rank、alpha 或 merger 等设置不能续训原实验。
- 检查点根目录使用标准 Lambda0 权重。验证和导出均以 FP32 计算 `W + (alpha/r) BA` 并转回基座精度，原评估程序可直接加载。两份 LoRA 配置都关闭 `cudnn_benchmark`，与评估进程的卷积设置对齐。不同设备、批量和快速注意力内核仍可能产生数值差异。
- 续训读取 `training_state/` 中未合并的基座、适配器、优化器及随机状态。单卡实测每份完整检查点 r32 约 10.04 GiB，r16 约 9.86 GiB。r32 保存六份预计需要约 60.3 GiB，另留评估与日志空间。

## 冻结整个 VLM，最多 40k 步

[冻结配置](sparse5_midtrain100k_freezevlm_p1a.train.json) 从原始 `lambda0-midtrain-100k` 权重开始，训练动作专家和 Sparse5 动作头 40,000 步。学习率为 `1e-4`，开启 95% 随机裁切、±5° 旋转和颜色增强。保留 50 帧预测、4 份流噪声和非 RTC 训练。

### 启动

从仓库根目录执行。默认 `data/l9_v2_new/` 下包含 `l9_v2/`、`l9_v2_p1a/` 和 `l9_v2_p1a_stage3_bundle/`。数据在别处时给两条命令同时加上 `--data-root "$root" --data "$root/l9_v2_p1a_stage3_bundle"`。

```bash
config=configs/lambda0/posttrain/partymimic_l9/sparse5_midtrain100k_freezevlm_p1a.train.json
.venv/bin/lambda0 train --config "$config" --check-only
.venv/bin/lambda0 train --config "$config"
```

- 单卡默认每批 8 条，累积 4 次，每次更新共 32 条。VLM 和动作专家均关闭梯度检查点，与 [冻结 VLM 基线](sparse5_midtrain100k.train.json) 一致。多卡时需保证卡数、每批样本数和累积次数的乘积为 32。
- 输出到 `outputs/l9_v2_p1a_sparse5_posttrain_freeze_vlm`，每 10,000 步保存一次，自动续训。实测含训练状态的单个检查点约 9.6 GiB，四份约 38 GiB。对照实验请用独立的 `--output`，避免续训上一组权重。
- 无需重新执行 `prepare`。沿用按母布局划分的 197 条训练数据和 3 条验证数据。完整轨迹与操作片段使用训练集合并计算的同一套归一化统计量。

### 冻结整个 VLM 时的两项调整

1. `training.proprio_augmentation.phase = "apple_pregrasp"` 选取阶段 4 开始至右手首次闭合指令达到 0.5 前的观测。逐个块起点以 15% 概率选中，仅给归一化本体 `[29:36]` 七个右臂关节独立叠加标准差 0.03 的高斯噪声。在生成干净的离散 VLM 状态后加噪，同一观测的动作序列和 4 份流噪声共用同一份扰动。阶段和闭手时间仅用于训练样本筛选。将 `phase` 设为 `"all"` 可测试整条轨迹，设 `enabled = false` 可单独关闭扰动。
2. `training.sparse5_static_tail_weight = 0.25` 只降低静止尾段作为训练块起点的权重。在阶段 5 从末帧向前找六个关键点位姿及两手指令逐值相同的连续区间，保留首次到达该姿态的帧为原权重。每个重复帧的权重为普通帧的 1/4，再对全训练集一起归一化。设为 1 可恢复原来的均匀采样。所有跨入尾段的动作标签、有效掩码、验证集和推理保持原样。

### 冻结配置的数据核对

预检输出中的 `sparse5_sampling` 根据训练集的有效起点计算。当前 99 条完整轨迹和 98 条操作片段合计 161,031 个起点，27,483 个处于伸手窗口。191 条末尾有 50 个重复帧，6 条因起身回正只有 9 个。指令保持相同期间，实测机器人仍可能在调整。

| 统计口径 | 原均匀采样 | 尾段权重 0.25 |
| --- | ---: | ---: |
| 阶段 5 全部起点，含撤手和回正 | 11.38% | 7.23% |
| 其中重复静止起点占全部起点比例 | 5.96% | 1.56% |
| 重复静止行占所有有效动作行比例，含跨入尾段的窗口 | 6.15% | 3.90% |
| 苹果伸手和预抓取起点 | 17.07% | 17.87% |

按新分布约 2.68% 的全部训练观测会被扰动。设置主要针对伸手时对本体姿态的依赖。数据和训练流程检查无法预测闭环成功率。建议保持数据、训练步数和尾段权重相同，以关闭扰动的配置为对照，分开比较到桌、抬果、重复闭手、投递和末段站稳。

## 原 P1-A 实验保存检查点后同步运行 MuJoCo

仅在复现历史 50/15 结果时，在独立终端执行 `export L9_EVAL_PROTOCOL=legacy15`，并使用原两组数据。训练结束后执行 `unset L9_EVAL_PROTOCOL`。新版评估器默认使用严格 50/25，恢复混训和对应的 30k 基座对照均使用新版协议。不同协议须使用独立的输出目录。

两份 P1-A 配置都默认开启 `training.l9_checkpoint_eval`。训练机使用本仓库的 `dev` 和 [PartyMimic 的 remote_deploy 部署说明](https://github.com/cxr0726/partymimic_sparse/blob/remote_deploy/docs/l9_checkpoint_eval.md)。先按该说明解包运行资产并预检 EGL、Sparse5 和 75 个起点。两个仓库建议同级，模拟器目录名为 `PartyMimic`，也可设置 `L9_PARTYMIMIC_ROOT`。两套 Python 环境相互独立。

每次保存完成，训练同步等待 50 条完整训练布局和 25 条放篮后 P1-A 训练片段闭环评估，再继续原有验证和训练。抽样固定种子 297，全部检查点复用同一组和顺序。P1-A 每个母布局只随机选一个变体，从真实首帧接管，不执行示范后缀。训练集的分组成功率只用于跟踪拟合和执行，独立验证仍按原有流程运行。

```bash
out=outputs/l9_v2_p1a_sparse5_posttrain_lora_r32
# out=outputs/l9_v2_p1a_sparse5_posttrain_lora_r16
# out=outputs/l9_v2_p1a_sparse5_posttrain_freeze_vlm
tail -F "$out/vla_eval/eval.log"
```

逐局日志实时追加，分组统计写入 `vla_eval/ckpt-*/summary.json`。评估进程额外占用推理显存，默认使用主进程所在 GPU，可设置 `L9_EVAL_DEVICE`。异常或两小时超时会标记未完成并继续训练，检查 `vla_eval/ckpt-*/runner.log`。恢复同一检查点时会跳过已完成局。只想训练时，在训练命令加 `--no-l9-checkpoint-eval`。
