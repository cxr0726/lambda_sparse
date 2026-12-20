"""CPU audit of a prepared Sparse5 recovery bundle, without loading a policy.

Run from openlambda:
    .venv/bin/python scripts/check_sparse5_recovery.py --bundle /data/l9_recovery_round1 \
        --reference-bundle /path/to/ckpt-30000/data_bundle --out audit.json

Three checks use the same installed sampler and handler as training. Enumerate
every legal repair start against independent interval labels, check IID draws,
then decode real RGB and collate actual batches. Row shares refer to valid target
ticks, not the relative size of gradients or loss weights.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from lambda0.data import create_dataloader
from lambda0.data.bundle import verify_bundle
from lambda0.training.sparse5 import configure_sparse5_training
from lambda0.data.domain_handler.sparse5 import (
    ACTION_DIM,
    CHUNK_FRAMES,
    Sparse5EpisodeHandler,
    encode_sparse5_chunk,
    sparse5_timestep_distribution,
)

RECOVERY = "l9_recovery"
LABELS = ("original", "B", "C_handback", "C_rest")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def layout(item, window, entry_share=0):
    """Derive start eligibility and valid target counts independently of the loader."""
    n, end = item["length"], item["training_length"]
    require(end == n - 10, f"{item['case']}: expected 10 replay-only frames")
    kind = np.full(n, -1, dtype=np.int8)
    valid = np.zeros(n, dtype=np.int64)
    left = np.zeros(n, dtype=np.int64)
    last = 0
    for a, b in item["repair_spans"]:
        require(last <= a <= b - 5 and b <= end, "Bad repair span")
        ticks = np.arange(a, b - 4)
        kind[ticks] = 1
        valid[ticks] = np.minimum(b - ticks, CHUNK_FRAMES)
        last = b
    require(
        item["terminal"] == (last == end),
        "Terminal marker disagrees with final handback",
    )
    kind[last:end] = 3
    kind[last : min(last + window, end)] = 2
    valid[last:end] = np.minimum(end - np.arange(last, end), CHUNK_FRAMES)
    if entry_share:
        for seg in item["segments"]:
            if seg.get("rung") != "post_miss":
                continue
            f, a, b = seg["fork_t"], seg["supervision_t"], seg["handback_t"]
            require(f + 18 == a and seg["first_close_t"] < f, "Bad empty grasp")
            kind[a:seg["reopen_t"]] = -1
            valid[a:seg["reopen_t"]] = 0
            for t in range(f, f + 6):
                kind[t], left[t], valid[t] = 1, a - t, min(t + 35, b) - a
    return kind, valid, left


def check_all_starts(reader):
    meta = reader.metas[RECOVERY]
    handler = Sparse5EpisodeHandler(meta, num_views=1)
    window = meta["sparse5_sampling"]["handback_window"]
    records = []
    # Count each legal start once. Do not retain per-draw tensors or images.
    ranges = {"action": Counter(), "proprio": Counter()}
    placeholder = np.zeros((1, 1, 3), np.uint8)
    tensor = torch.zeros(3, 1, 1)
    for ep, item in enumerate(meta["_episodes"]):
        kind, valid, left = layout(item, window, meta.get("_regrasp_entry_share", 0))
        starts, _ = reader.sampler.sparse5_timesteps[RECOVERY, ep]
        np.testing.assert_array_equal(starts, np.flatnonzero(valid))
        _, _, data = handler._load_episode(ep)
        timeline = handler._timeline(ep)
        for t in starts:
            sample = handler._build_sample(
                index=int(t),
                frame=placeholder,
                data=data,
                instruction="",
                num_actions=CHUNK_FRAMES,
                image_aug=lambda _: tensor,
                timeline=timeline,
            )
            mask = sample["action_valid_mask"].numpy()
            count, offset = valid[t], left[t]
            rows = slice(offset, offset + count)
            require(
                mask[rows].all() and mask.sum() == count * ACTION_DIM,
                "Mask crosses controller boundary",
            )
            action = sample["action"].numpy()
            require(not action[~mask].any(), "Nonzero invalid target")
            for name, x in (
                ("action", action[rows]),
                ("proprio", sample["proprio"].numpy()[None]),
            ):
                require(
                    np.isfinite(x).all(), f"{item['case']} at {t}: non-finite {name}"
                )
                ranges[name].update(
                    rows=x.shape[0],
                    scalars=x.size,
                    outside=int(np.count_nonzero(np.abs(x) > 1)),
                )
            # The first observation still defines XY and yaw for a left-masked chunk.
            ref = encode_sparse5_chunk(
                data["cmd_ref_kp"][t : t + offset + count],
                data["cmd_hand"][t : t + offset + count],
                data["meas_pelvis"][t],
            ).astype(np.float32)
            expected = handler.normalizer.normalize_action(ref[rows])
            np.testing.assert_array_equal(action[rows], expected)
            if offset:
                crossing = np.flatnonzero(data["cmd_hand"][t + offset : t + 25, 1] < 0.5)
                require(len(crossing) and 13 <= offset + crossing[0] < 25, "Misaligned open")
        b = valid[kind == 1]
        truncated = b[b < CHUNK_FRAMES]
        records.append(
            {
                "case": item["case"],
                "length": item["length"],
                "training_length": item["training_length"],
                "starts": len(starts),
                "B_starts": len(b),
                "entry_starts": int(np.count_nonzero(left)),
                "B_min_valid": int(b.min()),
                "B_cut_chunks": len(truncated),
                "B_max_cut_valid": int(truncated.max()),
                "terminal": item["terminal"],
            }
        )
    return records, {
        name: {**stats, "fraction_abs_gt1": stats["outside"] / stats["scalars"]}
        for name, stats in ranges.items()
    }


def compact(counts, rows):
    return {
        "draws": int(sum(counts)),
        "counts": dict(zip(LABELS, map(int, counts), strict=True)),
        "valid_rows": dict(zip(LABELS, map(int, rows), strict=True)),
        "start_fraction": dict(
            zip(LABELS, (counts / counts.sum()).tolist(), strict=True)
        ),
        "valid_row_fraction": dict(
            zip(LABELS, (rows / rows.sum()).tolist(), strict=True)
        ),
        "B_fraction_within_recovery": float(counts[1] / sum(counts[1:]))
        if counts[1]
        else 0.0,
        "B_valid_row_fraction_within_recovery": float(rows[1] / sum(rows[1:]))
        if rows[1]
        else 0.0,
        "forbidden_starts": 0,
    }


def episode_masses(reader, plan, args):
    """Check compiled group/dataset/episode probabilities against the source split."""
    sampler = reader.sampler
    expected = {}
    episodes = {}
    original_count = 0
    original_starts = 0
    for name, meta in reader.metas.items():
        if name == RECOVERY:
            continue
        original_count += len(meta["_episodes"])
        original_starts += sum(
            len(i["valid_sample_indices"]) for i in meta["_episodes"]
        )
    natural = len(plan["groups"]) == 2
    require(
        plan["strategy"] == "hierarchical_iid" and len(plan["groups"]) in (1, 2),
        "Expected an IID original/recovery mixture",
    )
    if args.reference_bundle:
        root = args.reference_bundle
        manifest = json.loads((root / "manifest.json").read_text())
        require(
            (manifest.get("sampling") or {"strategy": "frame_uniform"})
            == {"strategy": "frame_uniform"}
            and natural,
            "Reference comparison requires a frame_uniform source and two-group mixture",
        )
        require(
            set(manifest["datasets"]) == set(reader.metas) - {RECOVERY},
            "Original sources changed",
        )
        for name in manifest["datasets"]:
            ref = json.loads((root / "train" / f"{name}.json").read_text())
            require(
                ref["datalist"] == reader.metas[name]["_episodes"],
                f"Original starts changed for {name}",
            )
            require(
                (root / "stats" / f"{name}.json").read_bytes()
                == Path(reader.metas[name]["normalization_path"]).read_bytes(),
                f"Reference normalization changed for {name}",
            )
    for group in sampler.groups:
        group_mass = group.weight / sum(sampler.group_weights)
        datasets = group.datasets
        for dataset in datasets:
            name = dataset.name
            mass = group_mass * dataset.weight / sum(d.weight for d in datasets)
            expected[name] = mass
            require(
                len(dataset.tasks) == 1 and dataset.tasks[0].name is None,
                "Expected task.mode=none",
            )
            items = reader.metas[name]["_episodes"]
            if natural and name != RECOVERY:
                require(
                    dataset.cumulative_frames is not None,
                    "Expected frame-uniform demonstrations",
                )
                cdf = dataset.cumulative_frames
                episodes[name] = mass * np.diff(cdf, prepend=0) / cdf[-1]
            else:
                require(dataset.cumulative_frames is None, "Expected uniform episodes")
                episodes[name] = np.full(len(items), mass / len(items))
    require(
        math.isclose(expected[RECOVERY], args.expected_recovery),
        "Requested recovery fraction disagrees with manifest",
    )
    ratio = (expected[RECOVERY] / len(episodes[RECOVERY])) / (
        (1 - expected[RECOVERY]) / original_count
    )
    return expected, episodes, original_starts if natural else None, ratio


def audit(loader, plan, args):
    reader = loader.dataset
    expected, episode_mass, natural_starts, ratio = episode_masses(reader, plan, args)
    frozen = None
    for meta in reader.metas.values():
        stats = json.loads(Path(meta["normalization_path"]).read_text())
        require(
            stats.pop("dataset_name") == meta["dataset_name"],
            "Wrong normalization identity",
        )
        if frozen is None:
            frozen = stats
        require(stats == frozen, "Normalization changed between sources")
    records, normalization = check_all_starts(reader)
    lookup = {}
    mass = np.zeros(len(LABELS))
    row_mass = np.zeros_like(mass)
    entry_mass = entry_rows = 0.0
    for (dataset, i), (starts, cum) in reader.sampler.sparse5_timesteps.items():
        starts = np.asarray(starts)
        meta = reader.metas[dataset]
        item = meta["_episodes"][i]
        if dataset == RECOVERY:
            kind, valid, left = layout(
                item, meta["sparse5_sampling"]["handback_window"],
                meta.get("_regrasp_entry_share", 0),
            )
        else:
            kind = np.zeros(item["length"], dtype=np.int8)
            valid = np.minimum(CHUNK_FRAMES, item["length"] - np.arange(item["length"]))
            left = np.zeros_like(valid)
        lookup[dataset, i] = kind, valid, left
        probs = (
            np.full(len(starts), 1 / len(starts))
            if cum is None
            else np.diff(cum, prepend=0)
        )
        entry = left[starts] > 0
        if entry.any():
            # Independently rebuild the original sampler. The new observations
            # must only redistribute mass inside the first teacher segment.
            ordinary = dict(meta, _regrasp_entry_share=0.0)
            old_t, old_p = sparse5_timestep_distribution(ordinary, item)
            handback = item["segments"][0]["handback_t"]
            span_mass = old_p[old_t < handback].sum()
            np.testing.assert_array_equal(starts[starts >= handback], old_t[old_t >= handback])
            np.testing.assert_allclose(probs[starts >= handback], old_p[old_t >= handback])
            np.testing.assert_allclose(probs[starts < handback].sum(), span_mass)
            np.testing.assert_allclose(
                probs[entry], span_mass * meta["_regrasp_entry_share"] / entry.sum()
            )
        probs = probs * episode_mass[dataset][i]
        entry_mass += float(probs[entry].sum())
        entry_rows += float(probs[entry] @ valid[starts[entry]])
        if dataset != RECOVERY and natural_starts:
            np.testing.assert_array_equal(starts, item["valid_sample_indices"])
            np.testing.assert_allclose(
                probs,
                (1 - args.expected_recovery) / natural_starts,
                rtol=1e-12,
                atol=0,
            )
        np.add.at(mass, kind[starts], probs)
        np.add.at(row_mass, kind[starts], probs * valid[starts])
    require(math.isclose(mass.sum(), 1.0), "Unexpected timestep mass")
    summary = compact(mass, row_mass)
    for key in ("counts", "valid_rows", "draws"):
        summary.pop(key)
    counts = np.zeros(len(LABELS), np.int64)
    rows = np.zeros_like(counts)
    sources = Counter()
    episodes = Counter()
    entry_count = 0

    def add(name, i, t):
        nonlocal entry_count
        kinds, valid, left = lookup[name, i]
        k, n = kinds[t], valid[t]
        require(k >= 0 and n > 0, f"Forbidden start {name}[{i}] at {t}")
        counts[k] += 1
        rows[k] += n
        entry_count += int(left[t] > 0)
        return n, left[t]

    rng = random.Random(args.seed)
    for _ in range(args.draws):
        r = reader.sampler.sample(rng)
        sources[r.dataset_name] += 1
        episodes[r.dataset_name, r.episode_index] += 1
        add(r.dataset_name, r.episode_index, r.timestep_index)

    def check_fraction(actual, p):
        tolerance = max(2 / args.draws, 6 * math.sqrt(p * (1 - p) / args.draws))
        require(
            abs(actual - p) <= tolerance,
            f"Observed {actual:.5f} differs from expected {p:.5f}",
        )

    for name, p in expected.items():
        check_fraction(sources[name] / args.draws, p)
        for i, probability in enumerate(episode_mass[name]):
            check_fraction(episodes[name, i] / args.draws, probability)
    for i, p in enumerate(mass):
        check_fraction(counts[i] / args.draws, p)
    sampled = compact(counts, rows)
    check_fraction(entry_count / args.draws, entry_mass)
    sampled["regrasp_entry_draws"] = entry_count
    entry_count = 0
    sampled["dataset_counts"] = dict(sources)
    counts.fill(0)
    rows.fill(0)
    it = iter(loader)
    for _ in range(args.batches):
        batch = next(it)
        for i, md in enumerate(batch["sampling_metadata"]):
            n, offset = add(md["dataset_name"], md["episode_index"], md["sample_index"])
            mask = batch["action_valid_mask"][i]
            require(
                mask[offset:offset+n, :ACTION_DIM].all() and mask.sum() == n * ACTION_DIM,
                "Wrong collated mask",
            )
            require(
                not batch["action"][i][~mask].count_nonzero(),
                "Nonzero invalid collated target",
            )
            require(
                batch["image_mask"][i, 0]
                and torch.isfinite(batch["image_input"][i][0]).all(),
                "Missing image",
            )
    require(
        counts[0] > 0 and counts[1] > 0, "Increase --batches to exercise both pools"
    )
    return {
        "dataset_weights": expected,
        "verified_frame_uniform_starts": natural_starts,
        "recovery_vs_mean_original_episode": ratio,
        "recovery_normalization": normalization,
        "seed": args.seed,
        "all_recovery_starts": sum(x["starts"] for x in records),
        "regrasp_entry_starts": sum(x["entry_starts"] for x in records),
        "regrasp_entry_probability": entry_mass,
        "regrasp_entry_valid_row_fraction": entry_rows / row_mass.sum(),
        "collated_regrasp_entries": entry_count,
        "B_starts": sum(x["B_starts"] for x in records),
        "B_cut_chunks": sum(x["B_cut_chunks"] for x in records),
        "B_min_valid": min(x["B_min_valid"] for x in records),
        "B_max_cut_valid": max(x["B_max_cut_valid"] for x in records),
        "expected": summary,
        "sampler": sampled,
        "real_batches": compact(counts, rows),
        "episodes": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=297)
    parser.add_argument("--draws", type=int, default=100000)
    parser.add_argument("--expected-recovery", type=float, default=0.30)
    parser.add_argument("--regrasp-entry-share", type=float, default=0.0,
                        help="Match training.sparse5_regrasp_entry_share in the training JSON.")
    parser.add_argument(
        "--reference-bundle",
        type=Path,
        help="Original checkpoint data_bundle for exact split/stats checks",
    )
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    if min(args.draws, args.batches, args.batch_size) <= 0 or args.num_workers < 0:
        parser.error(
            "Expected positive draws/batches/batch size and nonnegative workers."
        )
    bundle = args.bundle.resolve()
    data_root = (args.data_root or bundle.parent).resolve()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    plan = json.loads((bundle / "manifest.json").read_text())["sampling"]
    manifest = verify_bundle(bundle, data_root, plan)
    loader = create_dataloader(
        args.batch_size,
        str(bundle / "train"),
        num_actions=CHUNK_FRAMES,
        training=True,
        num_workers=args.num_workers,
        sampling_plan=plan,
        sampling_seed=args.seed,
        data_root=str(data_root),
        spatial_image_aug=False,
    )
    configure_sparse5_training(
        loader.dataset, {"sparse5_regrasp_entry_share": args.regrasp_entry_share}
    )
    result = audit(loader, plan, args)
    result["bundle"] = str(bundle)
    result["fm_policy"] = manifest["recovery"]["fm_policy"]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "episodes"},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
