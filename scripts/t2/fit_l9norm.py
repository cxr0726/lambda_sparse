"""Optional offline rebuild of the T2 + L9 calibration from the two original bundles."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from lambda0.data.domain_handler.sparse5 import sparse5_valid_action_row_count
from lambda0.data.prepare import raw_episode
from lambda0.data.release_data import quantile_parameters

T2 = "huscale_t2_sparse5"
P0 = "humano_l9_ep2_sparse5_v2_p0_100"
P1A = "humano_l9_ep2_sparse5_v2_p1a_100"
GROUP = "huscale_t2_v1_l9_v2_p0_p1a"
HOLDOUT = {T2: [41, 95], P0: [71], P1A: [98, 99]}


def read(path):
    return json.loads(path.read_text())


def source(bundle, names):
    """Keep each release's own split, including the grouped P1a parent holdout."""
    datasets = read(bundle / "manifest.json")["datasets"]
    if set(datasets) != set(names):
        raise ValueError(f"Unexpected datasets in {bundle}")
    train = {name: datasets[name]["train"] for name in names}
    for name in names:
        count = 120 if name == T2 else 100
        expected = [i for i in range(count) if i not in HOLDOUT[name]]
        meta = read(bundle / "train" / f"{name}.json")
        stats = read(bundle / "stats" / f"{name}.json")
        if (
            datasets[name]["validation"] != HOLDOUT[name]
            or train[name] != expected
            or stats["training_episodes"] != train
            or [item["episode_index"] for item in meta["datalist"]] != expected
            or meta["dataset_name"] != name
            or meta["action_space"] != "robot_partymimic_sparse5"
            or meta["coordinate_contract"] != "sparse5_chunk_xy_quotient_v1"
            or meta["fps"] != 50
        ):
            raise ValueError(f"Unexpected training split or contract for {name}")
        if name == P1A and any(
            item["p1a"]["parent_episode_index"] not in train[P0] for item in meta["datalist"]
        ):
            raise ValueError("L9 validation parent in the P1a fit")
        meta["root_path"] = str(bundle.parent / meta["root_path"])
        yield meta, stats


def parameters(columns, start, stop):
    # Fit one contiguous column at a time. Never allocate a 14.7M x 53 boolean selection.
    mask = np.ones((stop - start, 1), dtype=bool)
    result = {key: [] for key in ("location", "scale", "q01", "q99")}
    for col in columns:
        fitted = quantile_parameters(col[start:stop, None], mask)
        for key in result:
            result[key].append(fitted[key][0])
    return result


def fit(t2, l9, scratch):
    sources = [*source(t2, (T2,)), *source(l9, (P0, P1A))]
    lengths = [r["length"] for meta, _ in sources for r in meta["datalist"]]
    counts = (sum(lengths), sum(map(sparse5_valid_action_row_count, lengths)))
    blocks = {}
    for key, width, n in zip(("proprio", "action"), (46, 53), counts):
        blocks[key] = np.memmap(scratch / key, mode="w+", dtype="float32", shape=(width, n))
    offsets = dict.fromkeys(blocks, 0)
    episodes = {}
    for meta, stats in sources:
        name = meta["dataset_name"]
        episodes[name] = [item["episode_index"] for item in meta["datalist"]]
        for item in meta["datalist"]:
            state, action, sm, am = raw_episode(meta, item)
            if not (sm.all() and am.all()):
                raise ValueError("Expected dense, non-padded Sparse5 rows")
            for key, values in (("proprio", state), ("action", action)):
                pos = offsets[key]
                blocks[key][:, pos:pos + len(values)] = values.T
                offsets[key] += len(values)
        if name == T2:
            boundary = offsets.copy()
        print(name, len(episodes[name]), "cumulative rows", offsets, flush=True)

    result = dict(sources[0][1], normalization_group=GROUP, training_episodes=episodes)
    for key, columns in blocks.items():
        n = columns.shape[1]
        if offsets[key] != n:
            raise ValueError(f"Incomplete {key} fill")
        # Reproduce every dimension of both published transforms before pooling raw rows.
        for start, stop, stats in ((0, boundary[key], sources[0][1]), (boundary[key], n, sources[1][1])):
            if parameters(columns, start, stop) != stats[key]:
                raise ValueError(f"Cannot reproduce {stats['dataset_name']} {key} normalization")
        result[key] = parameters(columns, 0, n)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t2", type=Path, default=Path("data/t2_v1/t2_120_bundle"))
    parser.add_argument("--l9", type=Path, default=Path("data/l9_v2_new/l9_v2_p1a_stage3_bundle"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stats = fit(args.t2, args.l9, Path(tmp))
    with args.output.open("x") as f:
        json.dump(stats, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
