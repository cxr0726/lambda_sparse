"""Language LoRA for Lambda0. Resume unmerged, publish a standard dense checkpoint."""

from __future__ import annotations

import math

import torch
from torch import nn


def validate_lora_settings(settings: dict) -> None:
    if "vlm_lora" not in settings:
        return
    cfg = settings["vlm_lora"]
    required = {"rank", "alpha", "lr_coef", "merger"}
    if not isinstance(cfg, dict) or not required <= cfg.keys() or cfg.keys() - required - {
        "dropout", "expected_language_linears"
    }:
        raise ValueError("training.vlm_lora needs rank, alpha, lr_coef and merger. Check for unknown keys.")
    if settings.get("freeze_vlm"):
        raise ValueError("freeze_vlm disables all VLM autograd and cannot be combined with vlm_lora.")
    for key in ("rank", "expected_language_linears"):
        if key in cfg and (type(cfg[key]) is not int or cfg[key] <= 0):
            raise ValueError(f"vlm_lora.{key} must be a positive integer.")
    for key in ("alpha", "lr_coef"):
        if type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"vlm_lora.{key} must be positive and finite.")
    dropout = cfg.get("dropout", 0.0)
    if type(dropout) not in (int, float) or not 0 <= dropout < 1:
        raise ValueError("vlm_lora.dropout must be in [0, 1).")
    if cfg["merger"] not in ("frozen", "full", "lora"):
        raise ValueError("vlm_lora.merger must be frozen, full or lora.")
    if cfg["merger"] == "full" and settings.get("vlm_lr_coef") == 0:
        raise ValueError("Full merger training requires a positive vlm_lr_coef.")


class LoRALinear(nn.Module):
    """Keep FP32 adapter parameters even with a BF16 base and mixed-precision forward."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        kwargs = dict(bias=False, device=base.weight.device, dtype=torch.float32)
        self.lora_a = nn.Linear(base.in_features, rank, **kwargs)
        self.lora_b = nn.Linear(rank, base.out_features, **kwargs)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # A BF16 residual sum and a BF16 folded projection round differently.
        # Use the published calculation during validation, without changing any
        # parameter or retaining a second dense model on the GPU.
        if not self.training and not torch.is_grad_enabled():
            return nn.functional.linear(x, self.merged_weight(), self.base.bias)
        result = self.base(x)
        if not torch.is_autocast_enabled(x.device.type):
            x = x.to(self.lora_a.weight.dtype)
        delta = self.lora_b(self.lora_a(self.dropout(x)))
        return result + (delta * self.scale).to(result.dtype)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        weight = self.base.weight
        with torch.autocast(weight.device.type, enabled=False):
            merged = torch.addmm(
                weight.float(), self.lora_b.weight.float(), self.lora_a.weight.float(), alpha=self.scale
            )
        return merged.to(dtype=weight.dtype)


def install_vlm_lora(model, cfg: dict) -> dict:
    """Discover targets before replacement so the adapter linears never wrap themselves."""
    validate_lora_settings({"vlm_lora": cfg, "freeze_vlm": model._vlm_frozen})
    vlm = model.vlm
    if any(isinstance(m, LoRALinear) for m in vlm.modules()):
        raise ValueError("VLM already has LoRA adapters.")
    roots = {"language_model": vlm.language_model}
    if cfg["merger"] == "lora":
        roots["visual.merger"] = vlm.visual.merger
    targets = {}
    counts = {}
    for prefix, root in roots.items():
        layers = {f"{prefix}.{k}": m for k, m in root.named_modules(remove_duplicate=False)
                  if isinstance(m, nn.Linear)}
        if not layers:
            raise ValueError(f"No nn.Linear targets under vlm.{prefix}.")
        counts[prefix] = len(layers)
        targets.update(layers)
    if len(set(targets.values())) != len(targets):
        raise ValueError("Shared linear modules in LoRA targets require explicit handling.")
    expected = cfg.get("expected_language_linears")
    if expected is not None and counts["language_model"] != expected:
        raise ValueError(f"Found {counts['language_model']} language linears, expected {expected}.")

    vlm.requires_grad_(False)
    if cfg["merger"] == "full":
        vlm.visual.merger.requires_grad_(True)
    model._lora_merger = cfg["merger"]
    # Installation happens on CPU before Accelerate. Do not shift the training noise stream.
    with torch.random.fork_rng(devices=[]):
        for name, layer in targets.items():
            vlm.set_submodule(name, LoRALinear(
                layer, cfg["rank"], cfg["alpha"], cfg.get("dropout", 0.0)
            ))
    model.train(model.training)
    mounted = {k: m for k, m in vlm.named_modules() if isinstance(m, LoRALinear)}
    if mounted.keys() != targets.keys():
        raise RuntimeError("Installed LoRA modules differ from the discovered targets.")
    adapters = sum(p.numel() for m in mounted.values() for p in m.parameters() if p.requires_grad)
    merger = sum(p.numel() for p in vlm.visual.merger.parameters() if p.requires_grad)
    trainable_vlm = sum(p.numel() for p in vlm.parameters() if p.requires_grad)
    if trainable_vlm != adapters + (merger if cfg["merger"] == "full" else 0):
        raise RuntimeError("Unexpected trainable VLM parameters outside the adapters and merger.")
    return {
        "config": cfg,
        "layers": counts,
        "adapter_parameters": adapters,
        "merger_trainable_parameters": merger,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "targets": {f"vlm.{k}": [m.in_features, m.out_features] for k, m in targets.items()},
    }


def check_adapter_gradients(model, logger) -> None:
    """Check the first accumulated update. Zero A gradients are expected at initialization."""
    layers = {k: m for k, m in model.vlm.named_modules() if isinstance(m, LoRALinear)}
    missing = [k for k, m in layers.items() if m.lora_a.weight.grad is None or m.lora_b.weight.grad is None]
    if not layers or missing:
        raise RuntimeError(f"Missing LoRA gradients. Mounted {len(layers)}, disconnected {missing}.")
    norms = torch.stack([torch.stack([m.lora_a.weight.grad.norm(), m.lora_b.weight.grad.norm()])
                         for m in layers.values()]).cpu()
    if not torch.isfinite(norms).all():
        raise FloatingPointError("Non-finite LoRA gradients on the first optimizer step.")
    zero = [name for name, norm in zip(layers, norms[:, 1]) if norm == 0]
    logger.info("LoRA B gradients finite and nonzero on %d/%d layers.", len(layers) - len(zero), len(layers))
    if zero:
        logger.warning("Zero LoRA B gradient on the first optimizer step: %s", zero)


def merged_state_dict(model) -> dict[str, torch.Tensor]:
    """Translate adapter keys for strict Lambda0 loading without mutating the training model."""
    state = model.state_dict()
    for name, layer in model.named_modules():
        if not isinstance(layer, LoRALinear):
            continue
        state.pop(f"{name}.lora_a.weight")
        state.pop(f"{name}.lora_b.weight")
        state.pop(f"{name}.base.weight")
        # Only materialize one extra projection on the accelerator at a time.
        state[f"{name}.weight"] = layer.merged_weight().cpu()
        if layer.base.bias is not None:
            state[f"{name}.bias"] = state.pop(f"{name}.base.bias")
    return state
