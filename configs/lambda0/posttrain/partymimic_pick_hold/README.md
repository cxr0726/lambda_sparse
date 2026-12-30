# 共享四物体 Pick-and-Hold 训练与闭环评估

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
│       └── eval/        # manifest.json 和 24 份重置及程序前缀
└── pick_hold_480_bundle/
    ├── manifest.json
    ├── train/
    ├── validation/
    └── stats/pick_and_hold_sparse5.json
```

物理轨迹按四个物体及近、远站位分成八组，每组 57 条训练、3 条验证。每条的三种外观固定放在同一侧，训练共 1,368 个视频，离线验证共 72 个。程序先执行补步和过渡，S1 的监督区间按控制拍取 `[walk_ticks + 20, ready + 50)`，可采样起点至少保留 5 拍有效标签。先采样 episode，再在该区间内采样，50 拍动作窗的末端按有效掩码计算损失。

归一化采用 `pick_hold_480_t2_v1_l9_v2_p0_p1a`。按通道合并训练原始行，再拟合 q01 和 q99。每个 Pick 训练布局只计一次，另含 T2 118 条、L9 P0 99 条、P1-A 98 条。合并后共 411,849 行本体和 19,734,615 行有效动作。检查点内保留训练时的统计，续训会逐项核对，统计变动时应使用新的输出目录。

## 服务器检查

服务器从原有 PartyMimic 的 `remote_deploy` 分支拉取评测代码。参照该仓库的 `docs/pick_hold_server.md` 将物体资产解压到 PartyMimic 根目录，运行 `sha256sum --quiet -c manifests/pick_hold_assets.sha256` 核对所需的 39 项资产。使用可选的离线渲染依赖包时，评测入口会自动从 PartyMimic 的 `tools/deploy/pick_hold_480/runtime` 读取 Node.js 与 Chrome。完成后执行以下命令。

```bash
cd "$HOME/Workspace/lambda_sparse"
export CUDA_VISIBLE_DEVICES=0
bash scripts/pick_hold/run.sh check
```

自行搭建环境时，在 PartyMimic 根目录执行 `npm ci --prefix tools/pick_hold_render --ignore-scripts --no-audit --no-fund` 安装渲染依赖。需要 Node.js 18 及以上版本和 Chrome 或 Chromium。

检查命令验证配置、联合统计、视频路径和 Parquet 行数。训练和验证各取八组的首尾样本，解码图像并检查动作掩码，最后调用 PartyMimic 预检。它不会启动训练。其他目录可用 `PICK_HOLD_DATA_ROOT`、`PICK_HOLD_PARTYMIMIC_ROOT`、`PICK_HOLD_RUNTIME_ROOT`、`PICK_HOLD_OUTPUT` 覆盖。额外的解释器路径可用 `PICK_HOLD_OPENLAMBDA_PYTHON` 和 `PICK_HOLD_PARTYMIMIC_PYTHON` 指定，浏览器路径可通过 `CHROME_BIN` 指定。

## 训练、续训和补评

首次启动使用空输出目录。

```bash
bash scripts/pick_hold/run.sh train
```

中断后运行下列命令。默认读取同一输出目录中 `last` 指向的完整训练状态，恢复后重新调用对应检查点的评估程序。

```bash
bash scripts/pick_hold/run.sh resume
```

每次保存完成后，训练进程同步等待，由主进程启动独立的 PartyMimic 环境。评估按 `strict25` 执行，每次生成 50 拍，执行 25 拍后更新。默认在 24 个独立验证布局上评估。闭环结果以物理布局为单位，离线损失使用含三种外观的视频。评估设备可由 `PICK_HOLD_EVAL_DEVICE` 指定，编号按 `CUDA_VISIBLE_DEVICES` 中的可见顺序解释。训练进程在等待期间仍占用显存。

手动补评已保存的检查点时使用同一个输出目录。

```bash
out=outputs/pick_hold_480_sparse5_lora32_30k_fp32
bash scripts/pick_hold/run.sh eval "$out/ckpt-5000"
cat "$out/vla_eval/ckpt-5000/summary.json"
```

评估子进程超时或异常退出时，训练继续，检查点保留。查看 `vla_eval/eval.log` 和相应检查点下的 `runner.log`，排除环境问题后再补评。需要仅验证 OpenLambda 链路时可给 `check` 传入 `--no-pick-hold-checkpoint-eval`。该开关用于训练时会关闭自动闭环评估，离线验证照常运行。
