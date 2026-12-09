#!/usr/bin/env python3
"""Forward-only (no-grad) Stage III post-training smoke test on real lambda0-midtrain-100k.

Verifies the complete Stage III pipeline end-to-end without backward/optimizer updates
so it fits comfortably on a single 12 GB GPU:
  1. Official `runner.resolve_experiment` config/bundle/checkpoint validation.
  2. Real `Lambda0.from_pretrained_or_vlm` weight loading from `lambda0-midtrain-100k`
     with automatic `extend_specs()` adding `id=6: robot_partymimic_sparse5` (46D/53D).
  3. Trainable parameter partitioning (`trainable_action_space_ids=[6]`).
  4. Real `InfiniteDataReader` + `HeterogeneousActionCollator` + `prepare_inputs`
     (Qwen3.5 vision tokens + 256-bin discrete 46D HUMANO state tokens).
  5. Real `model(**inputs)` forward pass + flow-matching loss computation on normal
     and tail-padded batches, including strict proof of tail-mask loss invariance.
  6. Real `model.generate_actions(...)` ODE rollout + `DatasetNormalizer` denormalization.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lambda0.data.dataset import InfiniteDataReader
from lambda0.data.heterogeneous_collator import HeterogeneousActionCollator
from lambda0.data.normalization import DatasetNormalizer
from lambda0.models.action_specs import ROBOT_PARTYMIMIC_SPARSE5, ROBOT_SONIC_DEX3
from lambda0.training.engine import (
    configure_trainable_action_spaces,
    get_args_parser,
    load_model_and_processor,
    prepare_inputs,
)
from lambda0.training.runner import resolve_experiment


def _build_engine_args(resolved: dict) -> argparse.Namespace:
    t = resolved["training"]
    parser = get_args_parser()
    args = parser.parse_args(
        ["--models", str(t["models"]), "--train_metas_path", str(t["train_metas_path"])]
    )
    for k, v in t.items():
        if hasattr(args, k):
            setattr(args, k, v)
    args.models = t["models"]
    args.model_revision = t.get("model_revision")
    args.processor_path = t.get("processor_path")
    args.dtype = "bfloat16" if torch.cuda.is_available() else "float32"
    args.require_fast_linear_attention = False
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/lambda0/posttrain/partymimic_l9/sparse5_midtrain100k.train.json"),
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ode-steps", type=int, default=4)
    args_cli = parser.parse_args()

    t0 = time.monotonic()
    device = torch.device(args_cli.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 1. Official Stage III config + bundle + checkpoint preflight
    cli_ns = SimpleNamespace(
        config=str(args_cli.config.resolve()),
        stage=None,
        data=args_cli.data,
        data_root=args_cli.data_root,
        model=args_cli.model,
        model_revision=None,
        output="/tmp/l9_sparse5_smoke_out_check",
        resume="none",
        batch_size=None,
        global_batch_size=None,
        gradient_accumulation_steps=None,
        seed=None,
        num_workers=0,
        rtc=None,
        prediction_type=None,
        initialization=None,
    )
    resolved = resolve_experiment(cli_ns)
    tcfg = resolved["training"]
    print("=== [1/6] Official Stage III Preflight PASSED ===")
    print(f"  stage={resolved['stage']} init={tcfg['initialization']} prediction_type={tcfg['prediction_type']}")
    print(f"  model={tcfg['models']}")
    print(f"  train_metas={tcfg['train_metas_path']} | data_root={tcfg['data_root']}")
    print(f"  state_conditioning_mode={tcfg['state_conditioning_mode']} bins={tcfg['state_discrete_bins']} rtc_max_delay={tcfg['rtc_max_delay']}")

    # 2. Load real lambda0-midtrain-100k checkpoint and verify extend_specs(id=6)
    engine_args = _build_engine_args(resolved)
    model, processor = load_model_and_processor(engine_args)
    selected_ids = configure_trainable_action_spaces(
        model, tcfg.get("trainable_action_space_ids")
    )
    if tcfg.get("freeze_vlm", False):
        model.freeze_vlm_backbone()
        assert not any(p.requires_grad for p in model.vlm.parameters())
    assert selected_ids == (6,), f"Expected trainable_action_space_ids=(6,), got {selected_ids}"
    spec6 = model.action_space.specs[6]
    assert spec6 == ROBOT_PARTYMIMIC_SPARSE5
    assert spec6.proprio_dim == ROBOT_SONIC_DEX3.proprio_dim == 46
    assert spec6.action_dim == 53
    assert "6" in model.action_space.action_encoders
    assert "6" in model.action_space.action_decoders
    expected_in = 53 + 2 * 46 + int(model.config.dim_time)
    assert model.action_space.action_encoders["6"].in_features == expected_in
    assert model.action_space.action_decoders["6"].out_features == 53
    # Verify id=0..4 heads are frozen while id=6 is trainable
    for sid in (0, 1, 2, 3, 4, 5):
        assert not any(p.requires_grad for p in model.action_space.action_encoders[str(sid)].parameters())
    assert all(p.requires_grad for p in model.action_space.action_encoders["6"].parameters())
    assert all(p.requires_grad for p in model.action_space.action_decoders["6"].parameters())

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    id6_params = sum(
        p.numel() for p in model.action_space.action_encoders["6"].parameters()
    ) + sum(p.numel() for p in model.action_space.action_decoders["6"].parameters())

    model = model.to(device=device)
    model.eval()
    print("=== [2/6] Real lambda0-midtrain-100k Loaded & Extended PASSED ===")
    print(f"  action_spaces={sorted(model.action_space.specs.keys())} | id=6 proprio={spec6.proprio_dim}D action={spec6.action_dim}D")
    print(f"  total_params={total_params/1e6:.1f}M | trainable_params={trainable_params/1e6:.1f}M | id6_head_params={id6_params/1e3:.1f}K")

    # 3. Real DataLoader batches from prepared l9_stage3_bundle (train + explicit tail val)
    bundle_dir = Path(tcfg["train_metas_path"]).parent
    train_meta_path = next((bundle_dir / "train").glob("*.json"))
    val_meta_path = next((bundle_dir / "validation").glob("*.json"))
    stats_path = next((bundle_dir / "stats").glob("*.json"))
    train_meta = json.loads(train_meta_path.read_text(encoding="utf-8"))
    val_meta = json.loads(val_meta_path.read_text(encoding="utf-8"))

    normalizer = DatasetNormalizer(
        stats_path,
        train_meta["dataset_name"],
        expected_action_space=train_meta["action_space"],
        expected_coordinate_contract=train_meta["coordinate_contract"],
        expected_normalization_contract=train_meta["normalization_contract"],
        action_dim=53,
        proprio_dim=46,
    )

    collator = HeterogeneousActionCollator(
        max_action_dim=model.max_action_dim,
        max_proprio_dim=model.max_proprio_dim,
    )
    train_reader = InfiniteDataReader(
        metas_path=str(train_meta_path),
        data_root=tcfg["data_root"],
        num_actions=50,
        num_views=1,
        training=True,
    )
    train_samples = [next(iter(train_reader)) for _ in range(args_cli.batch_size)]
    train_batch = collator(train_samples)

    # Also build an explicit tail batch from validation episode (T-15 and T-1)
    val_reader = InfiniteDataReader(
        metas_path=str(val_meta_path),
        data_root=tcfg["data_root"],
        num_actions=50,
        num_views=1,
        training=False,
    )
    val_ep_len = int(val_meta["datalist"][0]["length"])
    tail_samples = []
    for idx, sample in enumerate(val_reader):
        if idx in (val_ep_len - 15, val_ep_len - 1):
            tail_samples.append(sample)
            if len(tail_samples) == 2:
                break
    assert len(tail_samples) == 2, f"Expected 2 tail samples, got {len(tail_samples)}"
    tail_batch = collator(tail_samples)

    # Audit state/action/obs contracts before model forward
    for label, b in (("train_batch", train_batch), ("tail_batch", tail_batch)):
        imgs = b["image_input"]
        assert isinstance(imgs, list) and len(imgs) == len(b["action"])
        for img in imgs:
            assert tuple(img.shape) == (1, 3, 360, 640), img.shape
            assert torch.isfinite(img).all()
            assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0
        assert tuple(b["proprio"].shape[1:]) == (model.max_proprio_dim,)
        assert tuple(b["action"].shape[1:]) == (50, model.max_action_dim)
        assert torch.all(b["action_space_id"] == 6)
        assert torch.all(b["proprio_valid_mask"].sum(dim=-1) == 46)
        assert torch.all(b["proprio"][:, 46:] == 0.0)
        assert torch.all(b["action"][:, :, 53:] == 0.0)
        # Check denormalized chunk-start pelvis XY == 0.0
        for bi in range(len(b["action"])):
            denorm_a = normalizer.denormalize_action(b["action"][bi, :, :53].numpy())
            xy0_err = float(np.max(np.abs(denorm_a[0, :2])))
            assert xy0_err < 1e-5, f"{label}[{bi}] xy0_err={xy0_err}"
            denorm_p = normalizer.denormalize_proprio(b["proprio"][bi, :46].numpy())
            # Gravity norm in [43:46] must be ~1.0!
            g_norm = float(np.linalg.norm(denorm_p[43:46]))
            assert 0.95 <= g_norm <= 1.05, f"Unexpected proj_grav norm: {g_norm}"

    assert int(tail_batch["action_valid_mask"][0, :, 0].sum().item()) == 15
    assert int(tail_batch["action_valid_mask"][1, :, 0].sum().item()) == 1
    assert int(tail_batch["action_valid_mask"][1, 1:, :].sum().item()) == 0

    print("=== [3/6] Real Bundle DataLoader & State/Action/Obs Contract Audit PASSED ===")
    img0 = train_batch["image_input"][0]
    print(f"  image_input=list[{len(train_batch['image_input'])}] x {tuple(img0.shape)} range=[{img0.min():.3f}, {img0.max():.3f}]")
    print(f"  proprio={tuple(train_batch['proprio'].shape)} valid_dims=46 (HUMANO id=5 order) | proj_grav_norm~1.0 OK")
    print(f"  action={tuple(train_batch['action'].shape)} valid_dims=53 | denorm_xy0==0.0 OK")
    print(f"  tail_batch valid rows: sample0(T-15)={int(tail_batch['action_valid_mask'][0, :, 0].sum())}, sample1(T-1)={int(tail_batch['action_valid_mask'][1, :, 0].sum())}")

    # 4. Prepare real Qwen3.5 VLM + discrete 46D state inputs
    train_inputs = prepare_inputs(train_batch, processor, device, model)
    tail_inputs = prepare_inputs(tail_batch, processor, device, model)
    tok = getattr(processor, "tokenizer", None) or processor.processor.tokenizer
    prompt_preview = tok.decode(
        train_inputs["input_ids"][0].detach().cpu().tolist(), skip_special_tokens=False
    )
    # Trim image pad tokens for readability
    compact_prompt = prompt_preview.replace("<|image_pad|>", "")
    print("=== [4/6] Qwen3.5 VLM + 256-bin Discrete 46D State Tokenization PASSED ===")
    print(f"  input_ids={tuple(train_inputs['input_ids'].shape)} pixel_values={tuple(train_inputs['pixel_values'].shape)} grid_thw={train_inputs['image_grid_thw'].tolist()}")
    print(f"  prompt_preview (image_pad stripped): {compact_prompt[:360]!r}")

    # 5. Real no-grad forward pass + flow-matching loss + tail-mask invariance proof
    forward_keys = (
        "input_ids",
        "attention_mask",
        "pixel_values",
        "image_grid_thw",
        "mm_token_type_ids",
        "proprio",
        "action",
        "action_space_id",
        "embodiment_id",
        "action_valid_mask",
        "proprio_valid_mask",
    )
    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.amp.autocast("cpu", enabled=False)
    )
    with torch.no_grad(), autocast_ctx:
        out_train = model(
            **{k: train_inputs[k] for k in forward_keys if k in train_inputs},
            rtc_max_delay=0,
            action_expert_noise_samples=4,
            noise_seed=1234,
        )
        # Verify id=6 dual-path continuous proprio is live under discrete_vlm + freeze_vlm
        perturbed_proprio_inputs = {k: train_inputs[k] for k in forward_keys if k in train_inputs}
        p_alt = perturbed_proprio_inputs["proprio"].clone()
        p_alt[:, :46] = -p_alt[:, :46]
        perturbed_proprio_inputs["proprio"] = p_alt
        out_train_alt_proprio = model(
            **perturbed_proprio_inputs,
            rtc_max_delay=0,
            action_expert_noise_samples=4,
            noise_seed=1234,
        )
        out_tail_clean = model(
            **{k: tail_inputs[k] for k in forward_keys if k in tail_inputs},
            rtc_max_delay=0,
            action_expert_noise_samples=4,
            noise_seed=5678,
        )
        # Corrupt padded tail rows with huge garbage; loss MUST stay bit-identical!
        corrupt_tail_inputs = {k: tail_inputs[k] for k in forward_keys if k in tail_inputs}
        corrupt_action = corrupt_tail_inputs["action"].clone()
        corrupt_action[0, 15:, :53] = 1e5
        corrupt_action[1, 1:, :53] = -1e5
        corrupt_tail_inputs["action"] = corrupt_action
        out_tail_corrupt = model(
            **corrupt_tail_inputs,
            rtc_max_delay=0,
            action_expert_noise_samples=4,
            noise_seed=5678,
        )

    loss_train = float(out_train["loss"].item())
    loss_train_alt = float(out_train_alt_proprio["loss"].item())
    dual_path_delta = abs(loss_train - loss_train_alt)
    loss_tail_clean = float(out_tail_clean["loss"].item())
    loss_tail_corrupt = float(out_tail_corrupt["loss"].item())
    tail_diff = abs(loss_tail_clean - loss_tail_corrupt)
    assert np.isfinite(loss_train) and loss_train > 0.0
    assert dual_path_delta > 1e-6, f"Expected id=6 dual-path continuous proprio to affect loss, got delta={dual_path_delta}"
    assert np.isfinite(loss_tail_clean) and loss_tail_clean > 0.0
    assert tail_diff == 0.0, f"Tail mask leaked into loss: diff={tail_diff}"

    print("=== [5/6] Real No-Grad Forward Pass & Flow-Matching Loss PASSED ===")
    print(f"  train_batch velocity loss (4 noise samples): {loss_train:.6f} (dual-path proprio delta={dual_path_delta:.6f} > 0 OK)")
    print(f"  tail_batch  velocity loss (clean vs +1e5 padded tail): {loss_tail_clean:.6f} vs {loss_tail_corrupt:.6f} (diff={tail_diff:.1e})")

    # 6. Real ODE action generation + denormalization check
    gen_keys = (
        "input_ids",
        "attention_mask",
        "pixel_values",
        "image_grid_thw",
        "mm_token_type_ids",
        "proprio",
        "action_space_id",
        "proprio_valid_mask",
        "embodiment_id",
    )
    gen = torch.Generator(device=device)
    gen.manual_seed(42)
    with torch.no_grad(), autocast_ctx:
        pred = model.generate_actions(
            **{k: train_inputs[k] for k in gen_keys if k in train_inputs},
            steps=args_cli.ode_steps,
            num_samples=1,
            generator=gen,
        )
    pred_np = pred[:, :, :53].detach().float().cpu().numpy()
    assert pred_np.shape == (args_cli.batch_size, 50, 53)
    assert np.isfinite(pred_np).all()
    pred_phys = normalizer.denormalize_action(pred_np[0])
    assert np.isfinite(pred_phys).all()

    peak_mem_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    elapsed = time.monotonic() - t0
    print("=== [6/6] Real ODE Action Generation & Denormalization PASSED ===")
    print(f"  pred_action shape={tuple(pred.shape)} sliced=(B,50,53) | finite=True")
    print(f"  pred_phys[0] pelvis_z range=[{pred_phys[:, 2].min():.3f}, {pred_phys[:, 2].max():.3f}] m | hand range=[{pred_phys[:, 51:].min():.3f}, {pred_phys[:, 51:].max():.3f}]")
    print(f"  peak_cuda_vram={peak_mem_gb:.2f} GiB | total_elapsed={elapsed:.1f}s")
    print("ALL STAGE III SMOKE TEST CHECKS PASSED!")


if __name__ == "__main__":
    main()
