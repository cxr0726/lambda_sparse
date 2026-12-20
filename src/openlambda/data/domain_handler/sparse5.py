"""Random-access reader for PartyMimic Sparse5 50x53D hybrid-anchored Parquet episodes."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from lambda0.data.normalization import DatasetNormalizer
from lambda0.models.action_specs import get_action_space_spec

from .base import DomainHandler
from ..sparse5_recovery import SamplingWeights, SelectiveTimeline
from ..video import decode

ACTION_SPACE = "robot_partymimic_sparse5"
COORDINATE_CONTRACT = "sparse5_chunk_xy_quotient_v1"
NORMALIZATION_CONTRACT = "quantile_q01_q99_v1"
RAW_PROPRIO_DIM = 34
HAND_Q_DIM = 14
PROPRIO_DIM = 46
ACTION_DIM = 53
CHUNK_FRAMES = 50
IMPEL_DIM = 6
# PartyMimic stores Dex3 fingers in (thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1).
# HUMANO (`id=5 robot_sonic_dex3`) stores observation.state fingers alphabetically:
# (index_0, index_1, middle_0, middle_1, thumb_0, thumb_1, thumb_2).
DEX3_TO_HUMANO_FINGER_ORDER = (3, 4, 5, 6, 0, 1, 2)


def compose_humano46_proprio(
    obs_proprio_34: np.ndarray, obs_hand_q_14: np.ndarray
) -> np.ndarray:
    """Compose exact 46D HUMANO (`id=5`) canonical G1+Dex3 proprio from 34D+14D columns.

    Channel layout (matches HUMANO `observation.state` + `observation.projected_gravity`):
      [ 0:22] left_leg(6), right_leg(6), waist(3), left_arm(7)
      [22:29] left_hand(7): index_0, index_1, middle_0, middle_1, thumb_0, thumb_1, thumb_2
      [29:36] right_arm(7)
      [36:43] right_hand(7): index_0, index_1, middle_0, middle_1, thumb_0, thumb_1, thumb_2
      [43:46] projected_gravity_b(3)
    """
    p34 = np.asarray(obs_proprio_34, dtype=np.float32)
    hq = np.asarray(obs_hand_q_14, dtype=np.float32)
    single = p34.ndim == 1
    if single:
        p34 = p34[None, :]
        hq = hq[None, :]
    if p34.ndim != 2 or p34.shape[1] != RAW_PROPRIO_DIM:
        raise ValueError(f"Expected obs_proprio_34 with shape (N, {RAW_PROPRIO_DIM}), got {p34.shape}.")
    if hq.ndim != 2 or hq.shape != (len(p34), HAND_Q_DIM):
        raise ValueError(f"Expected obs_hand_q_14 with shape ({len(p34)}, {HAND_Q_DIM}), got {hq.shape}.")
    lh_idx = list(DEX3_TO_HUMANO_FINGER_ORDER)
    rh_idx = [7 + i for i in DEX3_TO_HUMANO_FINGER_ORDER]
    out = np.concatenate(
        (p34[:, 0:22], hq[:, lh_idx], p34[:, 22:29], hq[:, rh_idx], p34[:, 31:34]),
        axis=1,
    ).astype(np.float32, copy=False)
    return out[0] if single else out


def _quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("Zero-norm quaternion encountered.")
    q = q / norm
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - wz)
    out[..., 0, 2] = 2.0 * (xz + wy)
    out[..., 1, 0] = 2.0 * (xy + wz)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - wx)
    out[..., 2, 0] = 2.0 * (xz - wy)
    out[..., 2, 1] = 2.0 * (yz + wx)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def _yaw_matrix_from_pose(pose: np.ndarray) -> np.ndarray:
    p = np.asarray(pose, dtype=np.float64)
    if p.shape != (7,) or not np.isfinite(p).all():
        raise ValueError("Expected finite measured pose in xyz+wxyz order.")
    basis = _quat_wxyz_to_matrix(p[3:])
    if float(np.linalg.norm(basis[:2, 0])) < 1e-8:
        yaw = float(np.arctan2(-basis[0, 1], basis[1, 1]))
    else:
        yaw = float(np.arctan2(basis[1, 0], basis[0, 0]))
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def encode_sparse5_chunk(
    cmd: np.ndarray,
    hand: np.ndarray,
    measured_pelvis: np.ndarray,
    *,
    yaw_anchor: np.ndarray | None = None,
) -> np.ndarray:
    """Encode world 6-keypoint commands into hybrid-anchored (L, 53) Sparse5 labels."""
    poses = np.asarray(cmd, dtype=np.float64)
    if (
        poses.ndim != 3
        or poses.shape[1:] != (6, 7)
        or not 1 <= len(poses) <= CHUNK_FRAMES
        or not np.isfinite(poses).all()
    ):
        raise ValueError("Expected finite world poses with shape (1..50, 6, 7).")
    hands = np.asarray(hand, dtype=np.float64)
    if (
        hands.shape != (len(poses), 2)
        or not np.isfinite(hands).all()
        or np.any((hands < 0.0) | (hands > 1.0))
    ):
        raise ValueError("Expected finite (T, 2) hand commands in [0, 1].")
    heading = measured_pelvis if yaw_anchor is None else yaw_anchor
    yaw = _yaw_matrix_from_pose(heading)
    pos = poses[..., :3].copy()
    pos[..., :2] -= poses[0, 0, :2]
    pos = pos @ yaw
    world_rot = _quat_wxyz_to_matrix(poses[..., 3:])
    local_rot = np.einsum("ij,...jk->...ik", yaw.T, world_rot)
    rot6 = local_rot[..., :, :2].reshape(len(poses), 6, 6)
    limbs = np.concatenate((pos[:, 2:], rot6[:, 2:]), axis=-1)
    return np.concatenate(
        (pos[:, 0], rot6[:, 0], rot6[:, 1], limbs.reshape(len(poses), 36), hands),
        axis=-1,
    )


def _list_col(column, width: int, name: str) -> np.ndarray:
    array = column.combine_chunks()
    if array.null_count:
        raise ValueError(f"{name} contains null values.")
    values = array.values.to_numpy(zero_copy_only=False)
    if values.size != len(array) * width:
        raise ValueError(
            f"{name} must contain {width} values per row, got {values.size} across {len(array)} rows."
        )
    matrix = np.asarray(values, dtype=np.float32).reshape(len(array), width)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values.")
    return matrix


def _parquet_path(meta, episode_index: int) -> Path:
    return Path(meta["root_path"]) / meta["data_path"].format(
        episode_chunk=episode_index // int(meta.get("chunks_size", 1000)),
        episode_index=episode_index,
    )


def sparse5_timestep_distribution(meta, item):
    """Prepare the selective IID draw from Parquet before any video IO."""
    timeline = SelectiveTimeline.from_metadata(meta, item)
    if timeline is None:
        return None
    path = _parquet_path(meta, int(item["episode_index"]))
    cols = ["cmd.ref_kp_pose_w", "cmd.hand_action"]
    if timeline.entry is not None:
        cols.append("meta.recovery_role")
    table = pq.read_table(
        path, columns=cols,
        memory_map=True, use_threads=False,
    )
    cmd = _list_col(table["cmd.ref_kp_pose_w"], 42, "cmd.ref_kp_pose_w")
    hand = _list_col(table["cmd.hand_action"], 2, "cmd.hand_action")
    if timeline.entry is not None:
        entry = timeline.entry
        roles = table["meta.recovery_role"].to_numpy()
        if not (
            np.all(roles[:entry.teacher] == 0)
            and np.all(roles[entry.teacher:entry.handback] == 1)
        ):
            raise ValueError("Post-miss teacher interval disagrees with recorded frame roles.")
        first = item["segments"][0]["first_close_t"]
        if np.any(hand[first:entry.teacher, 1] < 0.5):
            raise ValueError("Post-miss opening before the teacher would be unsupervised.")
    return timeline.distribution(
        cmd.reshape(len(table), 6, 7), hand, SamplingWeights(**meta.get("sparse5_sampling", {}))
    )


def l9_training_windows(meta, item) -> tuple[range, range]:
    """Return pre-close and repeated terminal command starts, in episode-local ticks."""
    path = _parquet_path(meta, int(item["episode_index"]))
    table = pq.read_table(
        path, columns=["meta.stage_id", "cmd.hand_action", "cmd.ref_kp_pose_w"],
        memory_map=True, use_threads=False,
    )
    n = len(table)
    if n != int(item["length"]) or not n or table["meta.stage_id"].null_count:
        raise ValueError(f"Invalid L-9 stage timeline or episode length in {path}.")
    stage = table["meta.stage_id"].to_numpy()
    hands = _list_col(table["cmd.hand_action"], 2, "cmd.hand_action")
    poses = _list_col(table["cmd.ref_kp_pose_w"], 42, "cmd.ref_kp_pose_w")

    # Stage 4 also includes lifting, carrying and reopening. P1-A can start in stage 4.
    apple = np.flatnonzero(stage == 4)
    if apple.size and apple[-1] - apple[0] + 1 != apple.size:
        raise ValueError(f"Discontinuous L-9 apple stage in {path}.")
    closed = apple[hands[apple, 1] >= 0.5]
    reach = range(int(apple[0]), int(closed[0])) if closed.size else range(0)

    # Keep the first occurrence of the final command and every recovery movement.
    repeated = (
        (stage[1:] == 5) & (stage[:-1] == 5)
        & np.all(hands[1:] == hands[:-1], axis=1)
        & np.all(poses[1:] == poses[:-1], axis=1)
    )
    changes = np.flatnonzero(~repeated)
    return reach, range(int(changes[-1]) + 2 if changes.size else 1, n)


def load_sparse5_parquet(path: Path) -> dict[str, np.ndarray]:
    """Load synchronized 46D HUMANO-canonical proprio, measured pelvis, world commands, IMPEL, and task_index."""
    cols = [
        "obs.proprio",
        "obs.meas_pelvis_pose_w",
        "cmd.ref_kp_pose_w",
        "cmd.hand_action",
        "task_index",
    ]
    schema_names = set(pq.read_schema(path).names)
    optional = [
        c
        for c in ("obs.hand_q", "label.impel_engagement", "meta.stage_id")
        if c in schema_names
    ]
    table = pq.read_table(path, columns=cols + optional, memory_map=True)
    n = len(table)
    raw_proprio_arr = table["obs.proprio"].combine_chunks()
    raw_width = raw_proprio_arr.values.to_numpy(zero_copy_only=False).size // max(n, 1)
    if raw_width == PROPRIO_DIM:
        proprio46 = _list_col(table["obs.proprio"], PROPRIO_DIM, "obs.proprio")
    elif raw_width == RAW_PROPRIO_DIM:
        if "obs.hand_q" not in optional:
            raise ValueError(
                f"{path} has 34D obs.proprio without obs.hand_q required to compose 46D HUMANO proprio."
            )
        p34 = _list_col(table["obs.proprio"], RAW_PROPRIO_DIM, "obs.proprio")
        hq14 = _list_col(table["obs.hand_q"], HAND_Q_DIM, "obs.hand_q")
        proprio46 = compose_humano46_proprio(p34, hq14)
    else:
        raise ValueError(
            f"Unsupported obs.proprio width {raw_width} in {path}; expected {PROPRIO_DIM} or {RAW_PROPRIO_DIM}."
        )
    out = {
        "proprio": proprio46,
        "meas_pelvis": _list_col(
            table["obs.meas_pelvis_pose_w"], 7, "obs.meas_pelvis_pose_w"
        ),
        "cmd_ref_kp": _list_col(
            table["cmd.ref_kp_pose_w"], 42, "cmd.ref_kp_pose_w"
        ).reshape(n, 6, 7),
        "cmd_hand": _list_col(table["cmd.hand_action"], 2, "cmd.hand_action"),
        "task_index": np.asarray(
            table["task_index"].to_numpy(zero_copy_only=False), dtype=np.int64
        ),
    }
    if "label.impel_engagement" in optional:
        out["impel"] = _list_col(
            table["label.impel_engagement"], IMPEL_DIM, "label.impel_engagement"
        )
    if "meta.stage_id" in optional:
        out["stage_id"] = np.asarray(
            table["meta.stage_id"].to_numpy(zero_copy_only=False), dtype=np.int32
        )
    return out


def sparse5_valid_action_row_count(length: int, *, horizon: int = CHUNK_FRAMES) -> int:
    """Exact number of non-padded action rows across all start ticks [0..length-1]."""
    n = int(length)
    h = int(horizon)
    if n <= 0 or h <= 0:
        return 0
    full = max(0, n - h + 1)
    tail = min(n, h - 1)
    return full * h + tail * (tail + 1) // 2


def load_sparse5_anchored_rows(
    path: Path, *, horizon: int = CHUNK_FRAMES
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (proprio[T,34], anchored_actions[N_valid,53], sm, am) for `lambda0 prepare`."""
    data = load_sparse5_parquet(path)
    proprio = data["proprio"]
    cmd = data["cmd_ref_kp"]
    hand = data["cmd_hand"]
    meas = data["meas_pelvis"]
    n = len(proprio)
    chunks = []
    for start in range(n):
        stop = min(start + horizon, n)
        chunks.append(
            encode_sparse5_chunk(cmd[start:stop], hand[start:stop], meas[start]).astype(
                np.float32
            )
        )
    actions = np.concatenate(chunks, axis=0)
    return (
        proprio,
        actions,
        np.ones_like(proprio, dtype=bool),
        np.ones_like(actions, dtype=bool),
    )


class Sparse5EpisodeHandler(DomainHandler):
    """Emit 46D G1 proprio and 50x53D hybrid-anchored Sparse5 actions from Parquet+MP4."""

    def __init__(self, meta: dict[str, Any], num_views: int) -> None:
        super().__init__(meta, num_views)
        self.spec = get_action_space_spec(meta["action_space"])
        if (
            self.spec.name != ACTION_SPACE
            or self.spec.action_dim != ACTION_DIM
            or self.spec.proprio_dim != PROPRIO_DIM
        ):
            raise ValueError(
                f"Sparse5EpisodeHandler requires {ACTION_SPACE} ({PROPRIO_DIM}D/{ACTION_DIM}D), got {self.spec}."
            )
        self.root = Path(str(meta["root_path"]))
        self.timelines: dict[int, SelectiveTimeline | None] = {}
        self.video_key = str(meta.get("video_key", "observation.images.ego_view"))
        self.task_map: dict[int, str] = {}
        tasks_file = self.root / "meta" / "tasks.jsonl"
        if tasks_file.is_file():
            for line in tasks_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.task_map[int(entry["task_index"])] = str(entry["task"]).strip()
        normalization_path = meta.get("normalization_path")
        normalization_contract = meta.get("normalization_contract")
        if (normalization_path is None) != (normalization_contract is None):
            raise ValueError(
                "normalization_path and normalization_contract must be declared together."
            )
        self.normalizer = None
        if normalization_path is not None:
            path = Path(str(normalization_path))
            if not path.is_absolute():
                path = self.root / path
            self.normalizer = DatasetNormalizer(
                path,
                str(meta["dataset_name"]),
                expected_action_space=self.spec.name,
                expected_coordinate_contract=str(meta["coordinate_contract"]),
                expected_normalization_contract=str(normalization_contract),
                action_dim=self.spec.action_dim,
                proprio_dim=self.spec.proprio_dim,
            )

    def _episode_entry(self, traj_idx: int) -> dict[str, Any]:
        episodes = self.meta["_episodes"] if "_episodes" in self.meta else self.meta["datalist"]
        return episodes[traj_idx]

    def _timeline(self, index: int) -> SelectiveTimeline | None:
        if index not in self.timelines:
            self.timelines[index] = SelectiveTimeline.from_metadata(
                self.meta, self._episode_entry(index)
            )
        return self.timelines[index]

    def _load_episode(self, traj_idx: int):
        item = self._episode_entry(traj_idx)
        episode_index = int(item["episode_index"])
        chunk = episode_index // int(self.meta.get("chunks_size", 1000))
        parquet_path = _parquet_path(self.meta, episode_index)
        video_path = self.root / self.meta["video_path"].format(
            episode_chunk=chunk,
            episode_index=episode_index,
            video_key=self.video_key,
        )
        data = load_sparse5_parquet(parquet_path)
        if len(data["proprio"]) != item["length"]:
            raise ValueError(f"Wrong number of observations in {parquet_path}.")
        return item, video_path, data

    def _instruction_at(
        self,
        item: dict[str, Any],
        task_indices: np.ndarray,
        index: int,
        lang_aug_map: dict[str, list[str]] | None,
    ) -> str:
        tidx = int(task_indices[index])
        task = self.task_map.get(tidx)
        if not task:
            tasks = item.get("tasks")
            task = (
                str(tasks[0]).strip()
                if tasks
                else "Perform the humanoid manipulation task."
            )
        return (
            random.choice(lang_aug_map[task])
            if lang_aug_map and task in lang_aug_map
            else task
        )

    def candidate_timestep_count(
        self,
        episode_index: int,
        *,
        num_actions: int,
    ) -> int:
        if num_actions <= 0:
            raise ValueError("num_actions must be positive.")
        if self._timeline(episode_index) is not None:
            raise ValueError("Selective Sparse5 timesteps require hierarchical_iid sampling.")
        return max(0, int(self._episode_entry(episode_index)["length"]))

    def _build_sample(
        self,
        *,
        index: int,
        frame: np.ndarray,
        data: dict[str, np.ndarray],
        instruction: str,
        num_actions: int,
        image_aug,
        timeline: SelectiveTimeline | None = None,
    ) -> dict[str, Any]:
        # Clamp before anchoring. Never even encode the first action of the
        # following controller or the replay-only preview as a training label.
        frame_count = len(data["proprio"]) if timeline is None else timeline.stop(index)
        raw_indices = np.arange(index, index + num_actions, dtype=np.int64)
        in_episode = raw_indices < frame_count
        if timeline is not None:
            # Keep image, proprio, cmd XY and measured yaw anchored at index.
            # Mask the left prefix in place. Never shift the teacher to row zero.
            in_episode &= raw_indices >= timeline.first_target(index)
            if not in_episode.any():
                raise ValueError("Action horizon ends before the first supervised tick.")
        clamped = np.minimum(raw_indices, frame_count - 1)

        raw_action = encode_sparse5_chunk(
            data["cmd_ref_kp"][clamped],
            data["cmd_hand"][clamped],
            data["meas_pelvis"][index],
        ).astype(np.float32)
        target_valid = np.broadcast_to(
            in_episode[:, None], (num_actions, ACTION_DIM)
        ).copy()
        proprio = data["proprio"][index].copy()
        proprio_valid = np.ones(PROPRIO_DIM, dtype=bool)

        if self.normalizer is not None:
            proprio = self.normalizer.normalize_proprio(proprio, proprio_valid)
            target_action = self.normalizer.normalize_action(raw_action, target_valid)
        else:
            target_action = raw_action.copy()
            target_action[~target_valid] = 0.0

        image = image_aug(Image.fromarray(frame))
        views = [image] + [
            torch.zeros_like(image) for _ in range(max(0, self.num_views - 1))
        ]
        image_mask = torch.zeros(self.num_views, dtype=torch.bool)
        image_mask[0] = True
        sample: dict[str, Any] = {
            "language_instruction": instruction,
            "image_input": torch.stack(views),
            "image_mask": image_mask,
            "proprio": torch.from_numpy(proprio),
            "proprio_valid_mask": torch.from_numpy(proprio_valid),
            "action": torch.from_numpy(target_action),
            "action_valid_mask": torch.from_numpy(target_valid),
            "sample_index": index,
        }
        if "impel" in data:
            impel = data["impel"][clamped].copy()
            impel[~in_episode] = 0.0
            sample["impel_engagement"] = torch.from_numpy(impel)
            sample["impel_valid_mask"] = torch.from_numpy(in_episode.copy())
        if "stage_id" in data:
            sample["stage_id"] = int(data["stage_id"][index])
        return sample

    def sample_episode(
        self,
        episode_index: int,
        *,
        num_actions: int,
        image_aug,
        lang_aug_map: dict[str, list[str]] | None,
        sample_index: int | None = None,
    ) -> dict[str, Any] | None:
        item, video_path, data = self._load_episode(episode_index)
        frame_count = len(data["proprio"])
        if frame_count < 1:
            return None
        timeline = self._timeline(episode_index)
        if sample_index is None:
            if timeline is None:
                index = random.randrange(frame_count)
            else:
                # Standalone handler use. The normal IID loader supplies the
                # exact sampled tick and never resamples inside the handler.
                starts, probs = timeline.distribution(
                    data["cmd_ref_kp"], data["cmd_hand"],
                    SamplingWeights(**self.meta.get("sparse5_sampling", {})),
                )
                index = int(random.choices(starts, weights=probs, k=1)[0])
        else:
            index = int(sample_index)
            if not 0 <= index < frame_count:
                raise IndexError(f"Sample index {index} outside [0,{frame_count - 1}).")
        if timeline is not None:
            timeline.stop(index)
        frame = decode(video_path, [index])[0]
        instruction = self._instruction_at(item, data["task_index"], index, lang_aug_map)
        return self._build_sample(
            index=index,
            frame=frame,
            data=data,
            instruction=instruction,
            num_actions=num_actions,
            image_aug=image_aug,
            timeline=timeline,
        )

    def iter_episode(
        self,
        traj_idx: int,
        *,
        num_actions: int,
        training: bool,
        image_aug,
        lang_aug_map: dict[str, list[str]] | None,
        **kwargs,
    ):
        item, video_path, data = self._load_episode(traj_idx)
        frame_count = len(data["proprio"])
        if frame_count < 1:
            return
        timeline = self._timeline(traj_idx)
        container = av.open(str(video_path), options={"threads": "2"})
        decoded = 0
        try:
            for index, frame in enumerate(container.decode(video=0)):
                decoded = index + 1
                if index >= frame_count:
                    break
                if timeline is not None and not timeline.target_end[index]:
                    continue
                instruction = self._instruction_at(
                    item, data["task_index"], index, lang_aug_map
                )
                yield self._build_sample(
                    index=index,
                    frame=frame.to_ndarray(format="rgb24"),
                    data=data,
                    instruction=instruction,
                    num_actions=num_actions,
                    image_aug=image_aug,
                    timeline=timeline,
                )
        finally:
            container.close()
        if decoded < frame_count:
            raise ValueError(
                f"Video ended at frame {decoded}, expected {frame_count}: {video_path}"
            )

    def iter_validation_episode(
        self,
        episode_index: int,
        *,
        num_actions: int,
        samples_per_episode: int,
        image_aug,
        lang_aug_map: dict[str, list[str]] | None,
    ):
        if samples_per_episode <= 0:
            raise ValueError("samples_per_episode must be positive.")
        item, video_path, data = self._load_episode(episode_index)
        frame_count = len(data["proprio"])
        if frame_count < 1:
            return
        timeline = self._timeline(episode_index)
        valid = range(frame_count) if timeline is None else np.flatnonzero(timeline.target_end)
        frame_count = len(valid)
        sample_count = min(samples_per_episode, frame_count)
        offsets = np.minimum(
            (
                (np.arange(sample_count, dtype=np.float64) + 0.5)
                * frame_count
                / sample_count
            ).astype(np.int64),
            frame_count - 1,
        )
        indices = [int(valid[offset]) for offset in offsets]
        frames = decode(video_path, indices)
        for index, frame in zip(indices, frames, strict=True):
            instruction = self._instruction_at(item, data["task_index"], index, None)
            yield self._build_sample(
                index=index,
                frame=frame,
                data=data,
                instruction=instruction,
                num_actions=num_actions,
                image_aug=image_aug,
                timeline=timeline,
            )


__all__ = [
    "ACTION_DIM",
    "ACTION_SPACE",
    "CHUNK_FRAMES",
    "COORDINATE_CONTRACT",
    "NORMALIZATION_CONTRACT",
    "PROPRIO_DIM",
    "RAW_PROPRIO_DIM",
    "DEX3_TO_HUMANO_FINGER_ORDER",
    "Sparse5EpisodeHandler",
    "compose_humano46_proprio",
    "encode_sparse5_chunk",
    "load_sparse5_anchored_rows",
    "load_sparse5_parquet",
    "sparse5_timestep_distribution",
    "sparse5_valid_action_row_count",
]
