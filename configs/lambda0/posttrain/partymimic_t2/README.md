# 用 T2 v1 训练，用 T2 与 L9 共同估计归一化参数

本次对照复用 T2 v1 的 120 条示范，训练集 118 条，验证集为 41、95。训练和验证均只读取 T2。46 维实测状态和 53 维参考动作分别按维度估计第 1、99 百分位数。合并原始有效行后统计，长轨迹贡献更多行。统计来源包括 T2 训练集以及 L9 v2 P0 的 99 条和 P1a 的 98 条训练轨迹。排除 P0 的 71、P1a 的 98 和 99 以及所有恢复数据。

## 已部署 T2 v1 的服务器

先更新两个 Git 分支。沿用服务器已有的两个虚拟环境、原始中训权重、场景和控制器。统计量已随 Git 发布，服务器可以没有 L9 训练数据。

```bash
(
set -e
pm="$HOME/Workspace/partymimic_sparse"
cd "$pm"
git switch remote_deploy
git pull --ff-only
cd "$HOME/Workspace/lambda_sparse"
git switch dev
git pull --ff-only

export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYTHONHASHSEED=297
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset T2_RUNTIME_ROOT T2_PARTYMIMIC_ROOT T2_PARTYMIMIC_PYTHON T2_OPENLAMBDA_ROOT T2_OPENLAMBDA_PYTHON T2_MANIFEST L9_OPENLAMBDA_PYTHON
cfg=configs/lambda0/posttrain/partymimic_t2/sparse5_midtrain100k_lora_r32_l9norm.train.json
.venv/bin/python scripts/t2/prepare_l9norm.py
.venv/bin/python -m lambda0 train --config "$cfg" --resume auto --check-only
PYTHONPATH="$pm/src" "$pm/.venv/bin/python" "$pm/tools/eval/eval_t2_vla.py" \
    --openlambda-root "$PWD" --check-bundle "$PWD/data/t2_v1/t2_120_l9norm_bundle"
.venv/bin/python -m lambda0 train --config "$cfg" --resume auto
)
```

准备程序核对原始 `data/t2_v1/t2_120_bundle` 的四个文件，在同级创建 `t2_120_l9norm_bundle`。仅更改 `manifest.json` 中的归一化组和 `stats/huscale_t2_sparse5.json`。训练和验证清单逐字节相同，仍指向 `t2_120/`。程序可重复执行，若旧文件不匹配会停止。请保留原始目录及已训练的检查点。

新配置沿用旧 20k 检查点实际的训练参数，包括主学习率 5e-5、LoRA 秩 32、全局批量 32、500 步预热和总计 30k 步。输出目录为 `outputs/t2_120_l9norm_sparse5_lora32_30k_fp32`。首次从 `lambda0-midtrain-100k` 原始权重启动。中断后重复命令只会续接新目录，加载时校验归一化参数。每 10k 步用检查点内的统计做 T2 闭环评测，每次验证 12 局、训练 12 局。保持原推理方法，以便单独检验统计量变化对成功率、跌倒率和左手闭合误差的影响。

```bash
tail -F "$HOME/Workspace/lambda_sparse/outputs/t2_120_l9norm_sparse5_lora32_30k_fp32/vla_eval/eval.log"
```

## 可选的离线复算

在同时有两套原始数据的 OpenLambda 仓库根目录运行下列命令。程序逐列核对各自原来的统计量，再拟合合并后的 301,730 行状态和 14,700,625 行有效动作。动作来自 50 帧窗口，去除补齐帧。临时文件需要约 3 GiB 空间。

```bash
(
set -e
dest=$(mktemp -d)
.venv/bin/python scripts/t2/fit_l9norm.py --output "$dest/stats.json"
cmp "$dest/stats.json" configs/lambda0/posttrain/partymimic_t2/t2_v1_l9norm.stats.json
)
```
