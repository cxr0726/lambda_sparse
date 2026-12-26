# L-9 单机器人推理延迟与 RTC 前缀预算

2026-12-26。OpenLambda dev 基线 22779d7。当前交付是可选的非 RTC 推理加速。训练、50/25 调度、前瞻锁定和手指阈值都保持原样。以下延迟仅适用于这次测试的硬件和负载。

## 使用与验证

在启动原 PartyMimic 评估进程的同一个 shell 设置环境变量，确保它调用包含本次修改的 OpenLambda。直接运行 worker 也可以传 `--action-backend cudagraph`。默认值为 `eager`。

```bash
export L9_ACTION_BACKEND=cudagraph
# 按原来的命令启动 L-9 评估，重启已运行的常驻 worker 才会生效
# 恢复原版时执行 unset L9_ACTION_BACKEND 并重启
```

读取 worker 的 ready 包检查 `action_backend` 和 `action_backend_fallback`。每次响应的 `action_backend` 报告该请求实际使用的路径。CUDA、单请求、10 步 velocity ODE、50 帧、Sparse5 id=6、embodiment=1、有效的 46 维 proprio、无辅助相机，且输入张量签名与预热一致时才使用图。预热用两组不同观测和种子与 eager 逐元素比较。预热不一致或捕获报错时禁用图。批量请求、不同步数、不同输入签名均走原路径。模拟器在无模型测试时仍使用 mock。只支持独占模型权重的串行推理进程。

```bash
cd ~/workspace/openlambda
OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -p 'test_sparse5*.py'
```

本机 GPU 34 项通过，CPU 33 项通过、1 项仅 CUDA 的测试跳过。另用真实模型验证了步数 2、batch 2、长指令的回退结果。

## 测量口径

- Run 7 `l9_recovery_round1_lora32_fp32_70recovery_v2/ckpt-3750` 和随附统计量。RTX 4070 SUPER，PyTorch 2.6.0+cu124，BF16，FLA 开启，原生模式，无 repeatable。单 GPU 串行，排除加载与预热，时间均为毫秒。
- 取 Run 7 未见布局 17、25、30、01、08、11 的 50/25 历史状态各 20 帧。MuJoCo 重建第一视角和 46 维观测。相同 RGB、指令、种子逐请求配对。640×360 RGB 经处理后的视觉网格为 1×22×40，VLM 输入补齐至 448 token。指令和离散状态文本有变化时长度可变，不能只用相机分辨率作为图缓存键。
- 原实现每次查询运行一次 VLM，在 10 步 ODE 内反复运行动作编解码和专家。18 次剖析约 6 ms 用于输入准备、44 ms 用于 VLM、102 ms 用于其余动作生成。图内只运行动作采样，保持原版的随机噪声抽取形状和每层 token 轴长度。24 层视觉语言上下文的归一化及投影在每次观测内只算一次，下一次请求全部刷新。
- 原始 `action_expert.forward` 直接使用 `torch.compile(mode="reduce-overhead", fullgraph=True, dynamic=False)` 在 `bool((embodiment_id < 0).any())` 处失败。下表的编译实验已把固定 ID 的合法性检查移到图外。它只编译动作专家。CUDA Graph 方案则覆盖完整的 10 步动作循环，并固定动作空间，比较中包含这些改动的综合收益。

| 同进程对照，120 组 | P50 | P95 | P99 | 50×53 完全一致 | 跨过 0.5 的手指输出数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| eager | 151.16 | 159.67 | 160.84 | 120 | 0 |
| 单独编译专家 | 122.54 | 132.12 | 133.82 | 0 | 2 |
| 静态动作采样 + CUDA Graph | 119.32 | 120.68 | 122.53 | 120 | 0 |
| 上项 + 每帧复用上下文投影，采用 | 108.35 | 109.56 | 111.05 | 120 | 0 |
| 另测逐层缓存 K/V，保留原 MLP 矩阵尺寸 | 101.41 | 103.02 | 104.13 | 120 | 0 |
| 另测缓存 K/V 并缩短 MLP 输入 | 87.52 | 88.95 | 90.78 | 0 | 5 |
| eager 末尾复测 | 150.96 | 159.60 | 161.53 | 120 | 0 |

编译方案右腕预测位置与原版距离的 P99 为 2.18 mm，最大 3.52 mm。跨阈值统计覆盖全部预测帧，包括最终可能被舍弃的帧，不能直接推断任务失败。K/V 两个原型需要重写注意力和 MLP 的调用，当前保留现有 block 实现。更换 GPU、驱动或权重后需重新验算。

## 实际 worker 和严格一维闭环

| 路径 | P50 | P95 | P99 | 最大 |
| --- | ---: | ---: | ---: | ---: |
| 原 worker，固定输入 120 次 | 152.70 | 160.39 | 162.18 | 171.49 |
| 新 worker，固定输入 120 次 | 108.56 | 110.22 | 111.81 | 113.38 |
| 原版，仿真观测到队列，358 次 | 167.84 | 174.44 | 177.71 | 193.53 |
| 新版，仿真观测到队列，358 次 | 116.49 | 121.56 | 124.76 | 133.68 |

worker 计时含预处理、归一化、VLM、采样、同步、输出回传 CPU 和反归一化。固定输入峰值已分配显存从 4.603 增至 4.650 GiB。一次冷启动到 ready 从 14.14 s 增至 15.86 s。闭环计时另含仿真渲染、观测读取、IPC、解码、拼接和运动学投影，排除物理执行、真实相机曝光和传输、网络、调度等待等。两组测量为不同运行，不能直接相减估算系统开销。闭环内新版 worker 和投影中位数分别为 102.03、11.44 ms。

沿用 Run 7 的 PartyMimic 快照版本。先在新后端运行 03、04、05、17、25、30，再将同一组 RGB 送入原版，独立推进物理仿真，每拍查询核对本体状态和种子。358 次预测、8943 拍下发关键点、手指、实测关键点和苹果位置均逐元素相同。04、05 成功，其余 4 条都失败。该对照用于定位后端差异，不估计泛化成功率，也不衡量独立重新渲染带来的变化。

## 前缀与部署

以观测对应的控制拍为 0。Sparse5 读取当前拍和未来 10 拍。若安装时已过 d 拍，已被读取的最大索引为 d+9，因此最短前缀 P=d+10。以控制周期 20 ms 估算 d=ceil(延迟/20 ms)，部署以实际控制计数和已承诺队列为准。50/25 旧计划剩余 25 拍，若保持现有 4 拍过渡，还要满足 P+4≤25。同步仿真暂停步进时 P=10，首次无旧计划 P=0。

| P | 可容纳延迟 | 原版超预算 / 358 | 新版超预算 / 358 |
| ---: | ---: | ---: | ---: |
| 16 | 120 ms | 358 | 43 |
| 17 | 140 ms | 358 | 0 |
| 18 | 160 ms | 355 | 0 |
| 19 | 180 ms | 2 | 0 |
| 20 | 200 ms | 0 | 0 |

按本机 P99 并留一拍余量，原版 20 拍，新版 18 拍。建议先用 18 做异步回放，并比较 17。超时不得重写 tracker 已读取的参考。若训练有余量，保留少量 19、20 拍样本覆盖长尾。训练最大长度与每次实际锁定长度可以不同。首轮可以试 20% 无前缀、40% 固定 10、30% 分布在 16–18、10% 分布在 19–20，具体比例需按目标设备延迟和闭环成功率调整。

离线原型将前缀容器固定为 [1,20,53]，实际长度作为 GPU 张量，使用同一张图。按当前指令骨盆 XY 和实测偏航重新编码参考，用检查点统计量归一化，已知行的流时间为零，每步积分恢复已知行。P 取 0、10、15、16、17、18、19、20，各 14 次。原版带前缀采样与原型 112/112 一致，中位数分别为 150.26 与 108.47 ms。P=10 和 P=20 的图路径分别为 108.29 和 108.44 ms。使用历史已完成轨迹重建前缀只验证时延和计算一致性。在线只能用请求时已排定的参考，不能读未来实际结果。

本次未训练 RTC。当前训练入口启用 RTC 时仍将上限写为 8，还限制启用 PartyMimic checkpoint 评估，现有 worker 也不传前缀。后续需分别接入训练采样、标签掩码、评估和异步队列。现有通用 RtcSessionStore 按 H−S 复用旧归一化动作，不能直接满足 Sparse5 的前瞻长度和块首锚定契约。

## 参考实现

- [GR00T N1.7 基准](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/scripts/deployment/benchmark_inference.py#L674-L706) 对动作头的 DiT 提供编译选项。[标准服务](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/gr00t/eval/run_gr00t_server.py#L100-L110) 与 [部署优化](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/scripts/deployment/README.md#L148-L201) 需要区分。
- [OpenHLM 的 PyTorch Pi0](https://github.com/OpenHLM-project/OpenHLM/blob/4a8d4cd0ecd8313bb8dbb10d2afac2c2ec9ed1b4/src/openpi4OpenHLM/src/openpi/models_pytorch/pi0_pytorch.py#L239-L267) 用 max-autotune 编译 sample_actions，并在[采样循环](https://github.com/OpenHLM-project/OpenHLM/blob/4a8d4cd0ecd8313bb8dbb10d2afac2c2ec9ed1b4/src/openpi4OpenHLM/src/openpi/models_pytorch/pi0_pytorch.py#L691-L743)复用前缀 K/V。
