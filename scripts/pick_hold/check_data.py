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


def read_split(root, bundle, sampling, split):
    reader = InfiniteDataReader(
        str(bundle / split), data_root=str(root), sampling_plan=sampling,
        training=split == "train", spatial_image_aug=False, sampling_seed=297,
    )
    meta = reader.metas[PICK_HOLD_DATASET]
    handler = Sparse5EpisodeHandler(meta, num_views=1)
    sources = Counter()
    groups = Counter()
    for index, row in enumerate(meta["datalist"]):
        sources[row["source_episode_index"]] += 1
        group = row["asset"], row["group"]
        groups[group] += 1
        video = handler.root / row["video"]
        parquet = handler.root / row["parquet"]
        if not video.is_file() or not video.stat().st_size or pq.read_metadata(parquet).num_rows != row["length"]:
            raise ValueError(f"Incomplete files for {row['case']}: {video}, {parquet}")
        start, stop = row["walk_ticks"] + 20, row["ready"] + 50
        ticks = reader.sampler.sparse5_timesteps[PICK_HOLD_DATASET, index][0]
        if not np.array_equal(ticks, np.arange(start, stop - 4)):
            raise ValueError(f"Unexpected supervised interval for {row['case']}")
        if groups[group] > 1:
            continue
        # Probe both an unpadded chunk and the last allowed five-tick target.
        for tick, valid in ((start, 50), (stop - 5, 5)):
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
    expected = 171 if split == "train" else 9
    if set(sources.values()) != {3} or len(groups) != 8 or set(groups.values()) != {expected}:
        raise ValueError(f"Expected three appearances and eight balanced groups in {split}.")
    print(f"{split}: {len(sources)} layouts, {sum(groups.values())} episodes, 16 decoded boundary samples")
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
