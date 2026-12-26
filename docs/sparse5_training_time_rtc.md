# L-9 Training-Time RTC 首轮训练

OpenLambda 用 `dev` 分支，PartyMimic 用 `remote_deploy`。采用[独立的 30k 配置](../configs/lambda0/posttrain/partymimic_l9/sparse5_midtrain100k_lora_r32_p1a_rtc18.train.json)，保留[原非 RTC 配方](../configs/lambda0/posttrain/partymimic_l9/sparse5_midtrain100k_lora_r32_p1a.train.json)。两个配置读取同一份 200 条数据及原统计量。99 条完整示范与 98 条 P1-A 片段参与训练，3 条按母布局留出验证。第一轮不纳入恢复数据，也不修改已导出的标签。

## 从原始 midtrain 100k 训练 LoRA32

从本仓库根目录执行。以下命令假定服务器模拟仓库位于 `$HOME/Workspace/partymimic_sparse`，本地可将该变量改为 `$HOME/workspace/PartyMimic`。复用两侧的虚拟环境及仿真资产。检查 `lambda0-midtrain-100k`、`data/l9_v2_new/l9_v2_p1a_stage3_bundle` 和同目录视频、Parquet 已就位。

```bash
export PYTHONHASHSEED=297
export L9_PARTYMIMIC_ROOT="$HOME/Workspace/partymimic_sparse"
export L9_OPENLAMBDA_ROOT="$PWD"
export L9_OPENLAMBDA_PYTHON="$PWD/.venv/bin/python"
export L9_EVAL_PROTOCOL=rtc_sync L9_ACTION_BACKEND=combined
export L9_RTC_REPLAN_PERIOD=25 L9_RTC_LOCK_BUFFER=10 L9_RTC_SEAM_BLEND=0
export L9_RTC_SIM_DELAY=0 L9_RTC_DELAY_MODE=fixed L9_RTC_ODE_STEPS=10
export L9_GROUPS=val15,train50,p1a25
cfg=configs/lambda0/posttrain/partymimic_l9/sparse5_midtrain100k_lora_r32_p1a_rtc18.train.json
.venv/bin/python -m lambda0 train --config "$cfg" --check-only
PYTHONPATH="$L9_PARTYMIMIC_ROOT/src" MUJOCO_GL=egl \
  "$L9_PARTYMIMIC_ROOT/.venv/bin/python" "$L9_PARTYMIMIC_ROOT/tools/eval/eval_l9_checkpoint.py" \
  --check-bundle "$PWD/data/l9_v2_new/l9_v2_p1a_stage3_bundle" --protocol rtc_sync
.venv/bin/python -m lambda0 train --config "$cfg"
```

检查 `rtc_checkpoint_eval` 的协议和后端，避免沿用旧 shell 中的 `L9_EVAL_PROTOCOL=strict25`。训练输出为 `outputs/l9_v2_p1a_sparse5_posttrain_lora_r32_fp32_rtc18`。`resume=auto` 在本目录内续训。变更采样规则或做新对照时另选 `--output`。不要把 `--no-rtc` 对照写入 RTC 目录。

- 初始化取 raw midtrain 权重，新建语言侧 rank 32、alpha 64 的 LoRA。冻结 ViT，完整训练 merger。对齐 T2 的 l9norm 配方，动作专家、动作头和条件模块峰值学习率为 5e-5，语言 LoRA 与 merger 的倍率分别为 0.6 和 0.2，实际峰值仍为 3e-5 和 1e-5。两组 warmup 均为 500 步。与原 L-9 非 RTC 结果比较时，学习率和预热也发生了变化。如需单独验证 RTC 收益，用相同 JSON 加 `--no-rtc` 并另设输出目录和评估协议。可训练主权重 FP32，混合精度 BF16，动作分组加权关闭。
- 单卡微批 8，梯度累积 4，全局批量 32，每条观测复用 VLM 编码，动作侧采样 4 份独立噪声和前缀。多卡时按世界大小重算累积次数。
- 每 1,000 步离线验证 Cold、P10、P12。在 10k、20k、30k 保存检查点并暂停训练，默认用 combined 在 90 个起点运行同步严格一维 50/25 闭环。冷启动 P=0，随后 P=10，保护全部十拍前瞻，不额外混合。断点续训时检查该步闭环并补评未完成的部分。监看 `vla_eval/eval.log`、`vla_eval/ckpt-*/runner.log` 和 `summary.json`。回调遇到基础设施错误会记录 INCOMPLETE 并继续训练，需补评该检查点。
- 模型、训练配置及状态写入 RTC 元数据。续训检查 M、分布及冷启动概率。旧训练配方和非 RTC 权重继续按原协议执行。

## 训练分布和有效监督

M 是可采样前缀上限。每块长度为 50。各区间内部等概率，包含两个边界。`training.rtc_delay_schedule=sparse5_banded`、`rtc_max_delay=18`、`rtc_no_prefix_probability=0.2` 共同启用下表。默认通用 RTC 仍为最大 8 帧、50% 冷启动。

| 前缀 P | 目标概率 | 20 万次完整块实测 | 主要目的 |
|---|---:|---:|---|
| 0 | 20% | 19.947% | 首块和无前缀独立预测 |
| 1–8 | 20% | 19.985% | 短锁和低延迟 |
| 9–12 | 40% | 40.043% | 同步全锁、异步短锁 |
| 13–18 | 20% | 20.026% | 严格异步和较高延迟 |

完整块的 P 期望为 8.2，单独抽中 18 的概率约 3.33%。若仅有 T 个有效动作，保留 P≤T−1 的正前缀并按比例重新分配正概率。仅一帧有效时 P=0。按当前 197 条训练轨迹的 161,031 个合法起点和 `frame_uniform` 折算，平均有效 48.50 帧，预计条件 8.12 帧、监督 40.39 帧，保留约 83.27% 有效帧。训练只使用对应观测原有坐标系中的未来动作。无需把不同 P 写成多份数据。

前缀设为干净动作，流时间 t=0，注意力可见，损失只覆盖有效后缀。右侧补齐帧既不作为前缀也不计损失。现有 `sparse5_regrasp_entry_share>0` 生成的左侧掩码需要独立的条件掩码与监督掩码，当前主动拒绝与 RTC 共用。首轮没有这个采样项。

`validation/holdout/action_chunk_mse` 仍是冷启动整块分数。另记 `rtc_p10`、`rtc_p12`。P17 仍可在异步闭环测试时使用。每档的 `action_chunk_mse` 和 `cold_suffix_mse` 用同一个观测、相同噪声和相同有效后缀，`suffix_elements` 给出分母。不拿包含已知前缀的整块 MSE 和冷启动比较。验证时使用示范前缀，闭环使用模型自己产生并经过 FK 的队列。重点对比抓取、接触和换块时的分布差异。

## 推理接口

独立 worker 可设置 `L9_ACTION_BACKEND=combined`。保持 10 步 ODE、单个 640×360 视角和单请求即可进入已有加速路径。RTC 使用固定大小的缓冲区，前缀长度是图的动态输入，首块 P=0 和后续不同 P 共用图。每步 Euler 后重置已知行。预热分别检查无前缀和最长前缀，未通过时降级并记录。人工指定其他 ODE 步数时使用 eager。

PartyMimic 将实际 FK 参考以查询时刻的指令骨盆 XY 和实测偏航重新编码，发物理量 `[P,53]`。worker 只归一化一次，输出前验证归一化前缀未变，再恢复原物理行。无前缀保留原包格式。客户端禁止向未训练的权重发送非空前缀。详细的换块参数、诊断和复验命令见 PartyMimic 的 `docs/sparse5_rtc_eval.md`。

2026-12-26 的集成验证包括实际单步训练、配对验证、发布和 MuJoCo 闭环。没有执行正式 30k 训练。现有 30k 或 Run 7 权重的接口测试不能作为新训练配方的成功率。

### 发布前复验

在学习率和验证频率调整后，OpenLambda 全套 128 项测试通过。用正式 JSON 做 `--check-only` 得到全局批量 32、单卡累积 4、`rtc_sync` 和 `combined`。调用实际学习率调度器验证第 500 步的动作专家、语言 LoRA、merger 学习率分别为 5e-5、3e-5、1e-5。原单步集成测试先于这次改参，只用于验证链路。正式训练保存的三组结果在 `vla_eval/ckpt-10000`、`vla_eval/ckpt-20000`、`vla_eval/ckpt-30000`，每组看 `summary.json` 中的分组成功率与 `rtc_audit.strict_1d_violations`，后者应为零。
