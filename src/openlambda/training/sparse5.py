"""Training-only frame selection and continuous state augmentation for L-9."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..models.action_specs import ROBOT_PARTYMIMIC_SPARSE5


def validate_sparse5_settings(settings):
    weight = settings.get("sparse5_static_tail_weight", 1.0)
    if type(weight) not in (int, float) or not 0 <= weight <= 1:
        raise ValueError("training.sparse5_static_tail_weight must be in [0,1].")
    if "proprio_augmentation" not in settings:
        return
    cfg = settings["proprio_augmentation"]
    keys = {"enabled", "action_space_id", "target_slice", "phase", "probability",
            "noise_std", "mode", "apply_to_discrete_state"}
    if not isinstance(cfg, dict) or set(cfg) - keys or not isinstance(cfg.get("enabled"), bool):
        raise ValueError("Invalid training.proprio_augmentation keys or enabled flag.")
    if not cfg["enabled"]:
        return
    if cfg.get("action_space_id") != ROBOT_PARTYMIMIC_SPARSE5.id or cfg.get("mode") != "gaussian":
        raise ValueError("proprio_augmentation requires Sparse5 id 6 and gaussian mode.")
    if cfg.get("apply_to_discrete_state", False) is not False:
        raise ValueError("Only the continuous action-expert state can be augmented.")
    if cfg.get("phase", "apple_pregrasp") not in ("apple_pregrasp", "all"):
        raise ValueError("proprio_augmentation.phase must be apple_pregrasp or all.")
    bounds = cfg.get("target_slice")
    if (
        not isinstance(bounds, list) or len(bounds) != 2
        or not all(type(i) is int for i in bounds)
        or not 0 <= bounds[0] < bounds[1] <= ROBOT_PARTYMIMIC_SPARSE5.proprio_dim
    ):
        raise ValueError("proprio_augmentation.target_slice must be a valid 46D half-open slice.")
    p, std = cfg.get("probability"), cfg.get("noise_std")
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("proprio_augmentation.probability must be in [0,1].")
    if type(std) not in (int, float) or not math.isfinite(std) or std <= 0:
        raise ValueError("proprio_augmentation.noise_std must be finite and positive.")


@dataclass
class Sparse5Training:
    augmentation: dict
    reach: dict[tuple[str, int], range]
    summary: dict

    def augment_proprio(self, batch):
        """Draw once per observation, before replication across flow samples and tokens."""
        import torch

        cfg = self.augmentation
        proprio = batch["proprio"]
        if not cfg.get("enabled") or not cfg["probability"]:
            return proprio
        eligible = batch["action_space_id"].reshape(-1) == cfg["action_space_id"]
        if cfg.get("phase", "apple_pregrasp") == "apple_pregrasp":
            metadata = batch["sampling_metadata"]
            eligible = eligible & eligible.new_tensor([
                row["sample_index"] in self.reach.get((row["dataset_name"], row["episode_index"]), ())
                for row in metadata
            ])
        chosen = eligible & (torch.rand(eligible.shape, device=proprio.device) < cfg["probability"])
        cols = slice(*cfg["target_slice"])
        mask = chosen[:, None] & batch["proprio_valid_mask"][:, cols]
        out = proprio.clone()
        noise = torch.randn_like(proprio[:, cols]) * cfg["noise_std"]
        out[:, cols] = torch.where(mask, proprio[:, cols] + noise, proprio[:, cols])
        return out


def configure_sparse5_training(reader, settings) -> Sparse5Training | None:
    """Compile the train split once before DataLoader workers start. No video reads."""
    if not reader.training:
        return None
    validate_sparse5_settings(settings)
    cfg = settings.get("proprio_augmentation", {})
    weight = settings.get("sparse5_static_tail_weight", 1.0)
    enabled = cfg.get("enabled", False)
    if not enabled and weight == 1:
        return None
    from ..data.domain_handler.sparse5 import l9_training_windows

    sampler = reader.sampler
    if sampler.strategy != "frame_uniform":
        raise ValueError("Sparse5 training options require frame_uniform sampling.")
    scoped = enabled and cfg.get("phase", "apple_pregrasp") == "apple_pregrasp"
    read_windows = scoped or weight != 1
    reach, tails = {}, {}
    count = tail_count = eligible = total = 0
    for name, index, valid in sampler.frame_leaves:
        total += len(valid)
        meta = reader.metas[name]
        if meta["action_space"] != ROBOT_PARTYMIMIC_SPARSE5.name:
            continue
        if enabled and not meta.get("normalization_path"):
            raise ValueError("Sparse5 proprio augmentation requires normalized inputs.")
        count += 1
        if read_windows:
            window, tail = l9_training_windows(meta, meta["_episodes"][index])
            reach[name, index] = window
            tails[name, index] = tail.start
            tail_count += sum(t in tail for t in valid)
        if enabled:
            eligible += sum(t in reach[name, index] for t in valid) if scoped else len(valid)
    if not count or (enabled and not eligible):
        raise ValueError("No eligible Sparse5 training observations for the requested settings.")
    sampler.reweight_frame_tails(tails, weight)
    mass = sum(sampler.frame_weights)
    eligible_mass = eligible - (1 - weight) * tail_count if enabled and not scoped else eligible
    return Sparse5Training(cfg, reach, {
        "sparse5_episodes": count,
        "valid_starts": total,
        "static_tail_starts": tail_count if read_windows else None,
        "static_tail_probability": weight * tail_count / mass if read_windows else None,
        "augmentation_eligible_starts": eligible,
        "augmentation_probability": eligible_mass * cfg["probability"] / mass if enabled else 0.0,
    })
