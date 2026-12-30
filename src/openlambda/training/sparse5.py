"""Sparse5 normalization checks, frame selection and continuous state augmentation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from ..models.action_specs import (
    ROBOT_PARTYMIMIC_SPARSE5,
    action_space_specs_from_config,
)
from ..runtime.paths import resolve_path


PICK_HOLD_DATASET = "pick_and_hold_sparse5"
PICK_HOLD_GROUP = "pick_hold_480_reset0_t2_v1_l9_v2_p0_p1a"


def _validate_pick_hold_ankles(action, policy):
    """The normalizer uses q01 and scale, so widening must also move q01."""
    import numpy as np

    indices = [40, 41, 49, 50]
    factors = [1, 1, 4, 1]
    if not (
        policy.get("indices") == indices and policy.get("factors") == factors
        and policy.get("target_max_abs") == 2.5
    ):
        raise ValueError("Expected Pick-and-Hold ankle scaling only on action index 49 (4x).")
    keys = ("q01", "q99", "location", "scale")
    base = np.asarray([policy.get("raw", {}).get(key, []) for key in keys], dtype=float)
    current = np.asarray([action[key] for key in keys], dtype=float)
    if base.shape != (4, 4) or current.shape != (4, 53) or not np.isfinite(base).all():
        raise ValueError("Invalid Pick-and-Hold ankle calibration shape or value.")
    low, high, center, scale = base
    delta = (np.asarray(factors) - 1) * scale
    expected = np.stack((low - delta, high + delta, center, scale * factors))
    if not (
        np.allclose(center, low + scale, rtol=1e-10, atol=1e-12)
        and np.allclose(scale, (high - low + 1e-6) / 2, rtol=1e-10, atol=1e-12)
        and np.allclose(current[:, indices], expected, rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("Inconsistent Pick-and-Hold ankle scales, quantiles or centers.")


def validate_pick_hold_bundle(bundle, manifest):
    """Require full trajectories and pooled scales fitted on the same training starts."""
    from ..data.normalization import DatasetNormalizer

    entries = manifest["datasets"]
    if set(entries) != {PICK_HOLD_DATASET}:
        raise ValueError("Pick-and-Hold requires only the pick_and_hold_sparse5 dataset.")
    entry = entries[PICK_HOLD_DATASET]
    stats_path = bundle / "stats" / f"{PICK_HOLD_DATASET}.json"
    stats = json.loads(stats_path.read_text())
    training = stats.get("training_episodes", {})
    calibration = stats.get("calibration", {})
    ankles = calibration.get("ankle_scale_policy", {})
    representatives = calibration.get("pick_representative_episodes", [])
    if not (
        entry.get("normalization_group") == stats.get("normalization_group") == PICK_HOLD_GROUP
        and len(entry["train"]) == 1368
        and len(entry["validation"]) == 72
        and training.get(PICK_HOLD_DATASET) == entry["train"]
        and sorted(training.get("huscale_t2_sparse5", [])) == sorted(set(range(120)) - {41, 95})
        and sorted(training.get("humano_l9_ep2_sparse5_v2_p0_100", [])) == sorted(set(range(100)) - {71})
        and sorted(training.get("humano_l9_ep2_sparse5_v2_p1a_100", [])) == list(range(98))
        and calibration.get("transform") == "pooled"
        and calibration.get("pick_training_start") == 0
        and "pick_start_offset_from_walk_ticks" not in calibration
        and calibration.get("pooled_rows") == {"proprio": 455893, "action": 21936815}
        and len(representatives) == len(set(representatives)) == 456
        and set(representatives).issubset(entry["train"])
    ):
        raise ValueError("Expected pooled Pick-and-Hold, T2 and L9 training statistics.")
    _validate_pick_hold_ankles(stats["action"], ankles)
    for split in ("train", "validation"):
        path = bundle / split / f"{PICK_HOLD_DATASET}.json"
        meta = json.loads(path.read_text())
        if resolve_path(meta["normalization_path"], path.parent) != stats_path.resolve():
            raise ValueError(f"Unexpected Pick-and-Hold {split} normalization path.")
        for row in meta["datalist"]:
            stop = row["ready"] + 50
            if not (
                row.get("training_start") == 0
                and row.get("training_length") == stop
                and row.get("repair_spans") == [[0, stop]]
                and row.get("valid_sample_indices") == list(range(stop - 4))
            ):
                raise ValueError("Pick-and-Hold must supervise from reset through ready + 50.")
    norm = DatasetNormalizer(
        stats_path, PICK_HOLD_DATASET, expected_action_space=ROBOT_PARTYMIMIC_SPARSE5.name,
        expected_coordinate_contract="sparse5_chunk_xy_quotient_v1",
        expected_normalization_contract="quantile_q01_q99_v1", action_dim=53, proprio_dim=46,
    )
    if norm.action_scale[51] <= 1e-6 or min(norm.proprio_scale[22:29]) <= 1e-6:
        raise ValueError("Degenerate left hand scale in Pick-and-Hold normalization.")


def validate_sparse5_resume(manifest, checkpoint):
    """T2 and Pick-and-Hold runs may share sampler lists but differ in physical units."""
    if not manifest:
        return
    for dataset, label in (("huscale_t2_sparse5", "T2"), (PICK_HOLD_DATASET, "Pick-and-Hold")):
        relative = f"stats/{dataset}.json"
        active = resolve_path(manifest).parent / relative
        saved = checkpoint / "data_bundle" / relative
        if not (active.is_file() or saved.is_file()):
            continue
        if (
            not active.is_file()
            or not saved.is_file()
            or json.loads(active.read_text()) != json.loads(saved.read_text())
        ):
            raise ValueError(f"{label} resume normalization changed. Use a separate output for a new fit.")


validate_t2_resume = validate_sparse5_resume  # Existing T2 preflight clients.


def validate_sparse5_warm_start(model_path, model_config, bundle, settings):
    """Require the existing 53D head and identical frozen transforms in both pools."""
    spec = ROBOT_PARTYMIMIC_SPARSE5
    specs = action_space_specs_from_config(model_config.get("action_space_specs", []))
    if specs.get(spec.id) != spec:
        raise ValueError("Sparse5 warm start requires a trained 53D head in the source checkpoint.")

    def transform(path):
        stats = json.loads(path.read_text())
        stats.pop("dataset_name", None)
        if stats.get("action_space") != spec.name or not stats.get("action") or not stats.get("proprio"):
            raise ValueError(f"Expected Sparse5 action and proprio statistics in {path}")
        return stats

    files = sorted((model_path / "data_bundle" / "stats").glob("*.json"))
    if not files:
        raise ValueError("Sparse5 warm start needs the original posttrain data_bundle/stats.")
    frozen = transform(files[0])
    for path in files[1:]:
        if transform(path) != frozen:
            raise ValueError("The original Sparse5 datasets must share their normalization.")
    for split in ("train", "validation"):
        for path in (bundle / split).glob("*.json"):
            meta = json.loads(path.read_text())
            stats = resolve_path(meta["normalization_path"], path.parent)
            if transform(stats) != frozen:
                raise ValueError(f"Sparse5 normalization differs from the starting checkpoint: {stats}")


def validate_sparse5_settings(settings):
    share = settings.get("sparse5_regrasp_entry_share", 0.0)
    if type(share) not in (int, float) or not 0 <= share < 1:
        raise ValueError("training.sparse5_regrasp_entry_share must be in [0,1).")
    if share and settings.get("rtc_max_delay", 0):
        raise ValueError("Strict 50/25 regrasp windows require rtc=false.")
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


def _configure_regrasp(reader, share):
    """Replace just the post-miss time distributions before workers are launched."""
    from ..data.domain_handler.sparse5 import CHUNK_FRAMES, sparse5_timestep_distribution
    from ..data.sparse5_recovery import SelectiveTimeline

    if reader.sampler.strategy != "hierarchical_iid" or reader.num_actions != CHUNK_FRAMES:
        raise ValueError("Regrasp entries require hierarchical_iid sampling and 50 actions.")
    count = starts = 0
    for name, meta in reader.metas.items():
        if not meta.get("sparse5_recovery") or meta["action_space"] != ROBOT_PARTYMIMIC_SPARSE5.name:
            continue
        # Runtime only. Do not edit the bundle or its physical valid_sample_indices.
        meta["_regrasp_entry_share"] = share
        for i, item in enumerate(meta["_episodes"]):
            timeline = SelectiveTimeline.from_metadata(meta, item)
            if timeline.entry is None:
                continue
            ticks, p = sparse5_timestep_distribution(meta, item)
            reader.sampler.sparse5_timesteps[name, i] = ticks, p.cumsum()
            count += 1
            starts += len(timeline.entry.starts)
    if not count:
        raise ValueError("No confirmed post-miss episodes in this recovery bundle.")
    return Sparse5Training({}, {}, {
        "post_miss_episodes": count,
        "regrasp_entry_starts": starts,
        "regrasp_entry_share_of_teacher": share,
    })


def configure_sparse5_training(reader, settings) -> Sparse5Training | None:
    """Compile the train split once before DataLoader workers start. No video reads."""
    if not reader.training:
        return None
    validate_sparse5_settings(settings)
    cfg = settings.get("proprio_augmentation", {})
    weight = settings.get("sparse5_static_tail_weight", 1.0)
    enabled = cfg.get("enabled", False)
    share = settings.get("sparse5_regrasp_entry_share", 0.0)
    if share:
        if enabled or weight != 1:
            raise ValueError("Frame-uniform augmentations cannot be used with selective recovery.")
        return _configure_regrasp(reader, share)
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
