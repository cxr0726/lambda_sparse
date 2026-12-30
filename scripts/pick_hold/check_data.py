"""Check transferred files and decode held-out examples without loading a model."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from lambda0.data.dataset import InfiniteDataReader
from lambda0.data.domain_handler.sparse5 import Sparse5EpisodeHandler
from lambda0.training.sparse5 import PICK_HOLD_DATASET


def check_masks(parquet, row, ticks, cumulative):
    """Verify the candidate sampler and every exported 50-step target mask."""
    stop = row["ready"] + 50
    starts = np.arange(stop - 4)
    if (
        not np.array_equal(ticks, starts)
        or cumulative is None
        or not np.allclose(cumulative, (starts + 1) / len(starts), rtol=0, atol=1e-10)
    ):
        raise ValueError(f"Expected uniform sampling from reset for {row['case']}")
    stored = pq.read_table(parquet, columns=["meta.valid_mask"])["meta.valid_mask"].combine_chunks()
    indices = np.arange(row["length"])[:, None]
    expected = (indices <= stop - 5) & (indices + np.arange(50) < stop)
    if len(stored) != row["length"] or stored.null_count or not np.array_equal(
        stored.values.to_numpy(zero_copy_only=False).reshape(-1, 50), expected
    ):
        raise ValueError(f"Invalid Parquet target mask for {row['case']}")


def read_split(root, bundle, sampling, split):
    reader = InfiniteDataReader(
        str(bundle / split), data_root=str(root), sampling_plan=sampling,
        training=split == "train", spatial_image_aug=False, sampling_seed=297,
    )
    meta = reader.metas[PICK_HOLD_DATASET]
    handler = Sparse5EpisodeHandler(meta, num_views=1)
    sources = Counter()
    groups = Counter()
    decoded = 0
    for index, row in enumerate(meta["datalist"]):
        sources[row["source_episode_index"]] += 1
        group = row["asset"], row["group"]
        groups[group] += 1
        video = handler.root / row["video"]
        parquet = handler.root / row["parquet"]
        if not video.is_file() or not video.stat().st_size:
            raise ValueError(f"Incomplete files for {row['case']}: {video}, {parquet}")
        distribution = reader.sampler.sparse5_timesteps[PICK_HOLD_DATASET, index]
        check_masks(parquet, row, *distribution)
        if groups[group] > 1:
            continue
        # The walking-to-reaching transition is internal to one supervision span.
        probes = [(0, 50), (row["ready"] + 45, 5)]
        if row["walk_ticks"]:
            probes.append((row["walk_ticks"] - 25, 50))
        for tick, valid in probes:
            sample = handler.sample_episode(
                index, sample_index=tick, num_actions=50, image_aug=reader.image_aug, lang_aug_map=None,
            )
            mask = sample["action_valid_mask"]
            if not (
                sample["language_instruction"] == row["tasks"][0]
                and sample["action"].shape == mask.shape == (50, 53)
                and sample["proprio"].shape == (46,)
                and mask[:valid].all() and not mask[valid:].any()
                and all(torch.isfinite(sample[k]).all() for k in ("proprio", "action", "image_input"))
            ):
                raise ValueError(f"Invalid policy input or labels for {row['case']} at tick {tick}")
            decoded += 1
    expected = 171 if split == "train" else 9
    if set(sources.values()) != {3} or len(groups) != 8 or set(groups.values()) != {expected}:
        raise ValueError(f"Expected three appearances and eight balanced groups in {split}.")
    print(f"{split}: {len(sources)} layouts, {sum(groups.values())} episodes, {decoded} decoded samples")
    return set(sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    root = parser.parse_args().data_root.resolve()
    bundle = root / "pick_hold_480_bundle"
    sampling = json.loads((bundle / "manifest.json").read_text())["sampling"]
    train = read_split(root, bundle, sampling, "train")
    validation = read_split(root, bundle, sampling, "validation")
    if train & validation:
        raise ValueError("The same physical layout appears in both splits.")


if __name__ == "__main__":
    main()
