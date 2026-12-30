# 从初态开始的四物体 Pick-and-Hold 训练与闭环评估

[训练配置](sparse5_midtrain100k_lora_r32.train.json)从 Lambda0 midtrain 100k 原始权重启动。沿用 T2 的 LoRA 秩 32、全局批量 32、每卡 8、500 步预热、主学习率 5e-5、BF16 计算和 FP32 可训练权重。单卡累积 4 次梯度。训练 30,000 步，关闭 RTC，每 1,000 步离线验证，每 5,000 步保存且串行闭环评估一次。

## 数据与环境

服务器默认使用同级的 `$HOME/Workspace/lambda_sparse` 和 `$HOME/Workspace/partymimic_sparse`。分别使用 OpenLambda 的 `dev` 和 PartyMimic 的 `remote_deploy` 代码，各自保留独立的 `.venv`。OpenLambda 需要可编辑安装的 `lambda0`、快速线性注意力、TensorBoard 和仓库根目录下的 `lambda0-midtrain-100k/`。PartyMimic 需要评估用的物体、机器人、Sparse5 ONNX 控制器及 YAML、MuJoCo、Node.js、Chrome 或 Chromium。三维渲染依赖由 PartyMimic 的 `tools/pick_hold_render/package-lock.json` 固定。

代码通过 Git 更新。单独上传训练数据，保留下列目录层级。训练与验证均只采样 `pick_and_hold_sparse5`，服务器无需另备 L9 和 T2 的训练集。

```text
lambda_sparse/data/pick_and_hold_480/
├── pick_hold_480/
│   ├── data/
│   ├── videos/
│   └── meta/
└── pick_hold_480_bundle/
    ├── manifest.json
    ├── train/
    ├── validation/
    └── stats/pick_and_hold_sparse5.json
```

物理轨迹按四个物体及近、远站位分成八组，每组 57 条训练、3 条离线验证。每条的三种外观固定放在同一侧，训练共 456 个布局、1,368 个视频，离线验证共 24 个布局、72 个视频。

**S1 从第 0 拍接管。** 监督区间为 `[0, ready + 50)`，覆盖远距补步、起势、接近、闭合、提起与保持。补步和伸手之间的窗口连续监督。训练先均匀抽取视频，再在该视频的合法起点中均匀采样。最后一个起点是 `ready + 45`，对应 5 拍有效动作和 45 拍掩码。Parquet 文件中保留的后续帧不计入损失。

**联合归一化。** 归一化组为 `pick_hold_480_reset0_t2_v1_l9_v2_p0_p1a`。每个 Pick 训练布局只统计一次，新增补步与过渡共 44,044 个起点，累计 154,163 个起点和 7,236,190 行有效动作。汇入 T2 的 118 条、L9 P0 的 99 条与 P1-A 的 98 条训练轨迹后，按通道拟合 455,893 行本体和 21,936,815 行有效动作的 q01 和 q99。

踝部旋转分量按动作零基索引 40、41、49、50 检查训练峰值。只将第 49 通道的归一化半宽扩大为 4 倍，保留原中心，使目标峰值上限为 2.5。用原半宽 `s` 计算 `q01′ = q01 − 3s`、`q99′ = q99 + 3s` 和 `scale′ = 4s`。归一化与逆变换共用这组参数，不裁剪标签。原始分位与倍率保存在 `calibration.ankle_scale_policy` 中。续训前逐项核对检查点内的统计。

## 服务器检查

服务器从原有 PartyMimic 的 `remote_deploy` 分支拉取评测代码。参照该仓库的 `docs/pick_hold_server.md` 将物体资产解压到 PartyMimic 根目录，运行 `sha256sum --quiet -c manifests/pick_hold_assets.sha256` 核对所需的 39 项资产。使用可选的离线渲染依赖包时，评测入口会自动从 PartyMimic 的 `tools/deploy/pick_hold_480/runtime` 读取 Node.js 与 Chrome。完成后执行以下命令。

```bash
cd "$HOME/Workspace/lambda_sparse"
export CUDA_VISIBLE_DEVICES=0
bash scripts/pick_hold/run.sh check
```

自行搭建环境时，在 PartyMimic 根目录执行 `npm ci --prefix tools/pick_hold_render --ignore-scripts --no-audit --no-fund` 安装渲染依赖。需要 Node.js 18 及以上版本和 Chrome 或 Chromium。

检查命令验证配置、联合统计与四个踝部通道，逐条比对采样分布和每拍 Parquet 有效掩码。训练和离线验证各取八组的首尾样本，并抽查远距补步到达前 25 拍的跨阶段动作窗，共解码 40 个样本。随后调用 PartyMimic 预检。该命令不会启动训练。其他目录可用 `PICK_HOLD_DATA_ROOT`、`PICK_HOLD_PARTYMIMIC_ROOT`、`PICK_HOLD_RUNTIME_ROOT`、`PICK_HOLD_OUTPUT` 覆盖。额外的解释器路径可用 `PICK_HOLD_OPENLAMBDA_PYTHON` 和 `PICK_HOLD_PARTYMIMIC_PYTHON` 指定，浏览器路径可通过 `CHROME_BIN` 指定。

## 训练、续训和补评

首次启动使用新的 `outputs/pick_hold_480_reset0_sparse5_lora32_30k_fp32` 空目录。旧版从补步后开始训练，其标签与归一化参数不同，请单独保留原始检查点。

```bash
bash scripts/pick_hold/run.sh train
```

中断后运行下列命令。默认读取同一输出目录中 `last` 指向的完整训练状态，恢复后重新调用对应检查点的评估程序。

```bash
bash scripts/pick_hold/run.sh resume
```

每次保存完成后，训练进程同步等待，由主进程启动独立的 PartyMimic 环境。评估按 `strict25` 执行，每次生成 50 拍，执行 25 拍后更新。PartyMimic 从 `manifests/pick_hold_eval.json` 加载另外 50 个初态，近、远各 25 个。每局从复位状态开始，策略自行完成补步和抓取，全程最多 650 拍，即 50 Hz 下的 13 秒。评测不读取示范中的程序前缀。闭环成功率和 24 个留出布局的离线损失分开报告。评估设备可由 `PICK_HOLD_EVAL_DEVICE` 指定，编号按 `CUDA_VISIBLE_DEVICES` 中的可见顺序解释。训练进程在等待期间仍占用显存。

手动补评已保存的检查点时使用同一个输出目录。

```bash
out=outputs/pick_hold_480_reset0_sparse5_lora32_30k_fp32
bash scripts/pick_hold/run.sh eval "$out/ckpt-5000"
cat "$out/vla_eval/ckpt-5000/summary.json"
```

评估子进程超时或异常退出时，训练继续，检查点保留。查看 `vla_eval/eval.log` 和相应检查点下的 `runner.log`，排除环境问题后再补评。需要仅验证 OpenLambda 链路时可给 `check` 传入 `--no-pick-hold-checkpoint-eval`。该开关用于训练时会关闭自动闭环评估，离线验证照常运行。
