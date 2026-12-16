"""Sparse5 recovery metadata, selective time draws and boundary masks."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from lambda0.data.dataset import InfiniteDataReader
from lambda0.data.domain_handler.sparse5 import (
    ACTION_SPACE,
    Sparse5EpisodeHandler,
    sparse5_timestep_distribution,
)
from lambda0.data.heterogeneous_collator import HeterogeneousActionCollator
from lambda0.data.hierarchical_sampling import HierarchicalSampler
from lambda0.data.sparse5_recovery import SamplingWeights, SelectiveTimeline


def make_commands(n):
    cmd = np.zeros((n, 6, 7), dtype=np.float32)
    cmd[:, :, 3] = 1
    cmd[:, :, 0] = np.arange(n)[:, None] * 0.01
    return cmd, np.zeros((n, 2), dtype=np.float32)


class TimelineTest(unittest.TestCase):
    def test_legacy_aliases_order_and_invalid_metadata(self):
        meta = {"sparse5_recovery": True}
        item = {"length": 90, "training_length": 80}
        single = dict(item, takeover_t=40, handback_t=55)
        expected = SelectiveTimeline.from_metadata(meta, single)
        for sample in (
            dict(single, repair_spans=[[40, 55]]),
            dict(item, repair_spans=[[40, 55]]),
            dict(single, segments=[{"takeover_t": 40, "handback_t": 55}]),
        ):
            t = SelectiveTimeline.from_metadata(meta, sample)
            np.testing.assert_array_equal(t.target_end, expected.target_end)
        terminal = SelectiveTimeline.from_metadata(
            meta, dict(item, takeover_t=40, handback_t=None)
        )
        self.assertEqual(terminal.spans, ((40, 80),))
        for spans in (
            [],
            [[40, 55], [54, 68]],
            [[71, 80], [5, 15]],
            [[0, 81]],
            [[-1, 50]],
            [[5, 9]],
            [[False, 20]],
            [[1.0, 10]],
            [[1, 2, 3]],
        ):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                SelectiveTimeline.from_metadata(meta, dict(item, repair_spans=spans))
        for bad in (
            {"length": 90},
            dict(single, terminal=True),
            dict(single, repair_spans=[[39, 55]]),
            dict(single, repair_spans=[[40, 50]]),
            dict(single, training_length=100),
            dict(single, valid_sample_indices=[40, 46, 85]),
            dict(item, terminal=False, takeover_t=55),
            dict(single, segments=[]),
            dict(single, segments=[{"takeover_t": 40, "handback_t": 56}]),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SelectiveTimeline.from_metadata(meta, bad)
        for bad in (
            {"teacher_weight": 0},
            {"idle_weight": float("nan")},
            {"grip_window": 2.5},
        ):
            with self.assertRaises(ValueError):
                SamplingWeights(**bad)

    def test_exact_weights_and_no_influence_from_discarded_segments(self):
        item = {
            "length": 240,
            "training_length": 230,
            "repair_spans": [[10, 60], [110, 150]],
        }
        timeline = SelectiveTimeline.from_metadata({}, item)
        cmd, hands = make_commands(240)
        hands[40:60, 0] = 1
        cmd[118] = cmd[117]
        starts, p = timeline.distribution(cmd, hands, SamplingWeights())
        weight = np.zeros(240)
        weight[10:56] = 3
        weight[15:56] *= 2.5
        weight[110:146] = 3
        weight[118] *= 0.2
        weight[150:175] = 2
        weight[175:230] = 1
        np.testing.assert_array_equal(starts, np.flatnonzero(weight))
        np.testing.assert_allclose(p, weight[starts] / weight.sum())
        for a, b in [(0, 10), (60, 110), (230, 240)]:
            cmd[a:b, 0, 0] = np.arange(b - a)[::-1] * 100
            hands[a:b, 1] = np.arange(b - a) % 2
        np.testing.assert_array_equal(
            timeline.distribution(cmd, hands, SamplingWeights())[1], p
        )
        self.assertEqual(timeline.stop(55), 60)
        self.assertEqual(timeline.stop(145), 150)
        self.assertEqual(timeline.stop(229), 230)
        for tick in (0, 9, 56, 59, 60, 109, 146, 149, 230):
            with self.assertRaises(ValueError):
                timeline.stop(tick)
        for tick in (-11, 240):
            with self.assertRaises(IndexError):
                timeline.stop(tick)

    def test_terminal_delivery_has_no_fake_continuation(self):
        timeline = SelectiveTimeline.from_metadata(
            {},
            {
                "length": 110,
                "training_length": 100,
                "repair_spans": [[5, 10], [20, 100]],
                "terminal": True,
            },
        )
        starts, p = timeline.distribution(*make_commands(110), SamplingWeights())
        np.testing.assert_array_equal(starts, [5, *range(20, 96)])
        self.assertAlmostEqual(float(p.min()), 1 / len(starts))
        for tick in (6, 10, 19, 96, 99, 100, 109):
            with self.assertRaises(ValueError):
                timeline.stop(tick)
        self.assertEqual(timeline.stop(95), 100)

    def test_original_distribution_unchanged_unless_requested(self):
        item = {"length": 60}
        self.assertIsNone(sparse5_timestep_distribution({}, item))
        timeline = SelectiveTimeline.from_metadata(
            {"sparse5_event_weighting": True}, item
        )
        cmd, hands = make_commands(60)
        hands[22:, 1] = 1
        starts, p = timeline.distribution(
            cmd, hands, SamplingWeights(grip_window=0, grip_weight=4)
        )
        np.testing.assert_array_equal(starts, np.arange(60))
        self.assertAlmostEqual(p[22] / p[21], 4)


class Sparse5ReaderTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.folder = root / "train"
        self.folder.mkdir()
        n = 110
        cmd, hands = make_commands(n)
        proprio = np.zeros((n, 46), np.float32)
        proprio[:, 0] = np.arange(n)
        # Big discontinuities at the handback and preview boundary expose leaks.
        cmd[30:, 3, 2] = 10
        cmd[75:, 3, 2] = 100
        cmd[100:, 3, 2] = 1000
        table = pa.table(
            {
                "cmd.ref_kp_pose_w": cmd.reshape(n, 42).tolist(),
                "cmd.hand_action": hands.tolist(),
                "obs.meas_pelvis_pose_w": cmd[:, 0].tolist(),
                "obs.proprio": proprio.tolist(),
                "task_index": [0] * n,
                "label.impel_engagement": [[1.0] * 6] * n,
            }
        )
        pq.write_table(table, root / "91.parquet")
        with av.open(str(root / "91.mp4"), mode="w") as out:
            stream = out.add_stream("mpeg4", rate=50)
            stream.width = 32
            stream.height = 32
            stream.pix_fmt = "yuv420p"
            for i in range(n):
                frame = av.VideoFrame.from_ndarray(
                    np.full((32, 32, 3), i, np.uint8), format="rgb24"
                )
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        self.item = {
            "episode_index": 91,
            "length": n,
            "training_length": 100,
            "repair_spans": [[10, 30], [60, 75]],
            "terminal": False,
            "valid_sample_indices": [*range(10, 26), *range(60, 71), *range(75, 100)],
        }
        self.meta = {
            "dataset_name": "recovery",
            "root_path": str(root),
            "sparse5_recovery": True,
            "handler": "lambda0.data.domain_handler.sparse5:Sparse5EpisodeHandler",
            "data_path": "{episode_index}.parquet",
            "video_path": "{episode_index}.mp4",
            "embodiment_id": 1,
            "action_space": ACTION_SPACE,
            "datalist": [self.item],
        }
        (self.folder / "recovery.json").write_text(json.dumps(self.meta))
        for dataset_name in ("p0", "p1a"):
            plain = dict(
                self.meta,
                dataset_name=dataset_name,
                sparse5_recovery=False,
                datalist=[{"episode_index": 91, "length": n}],
            )
            (self.folder / f"{dataset_name}.json").write_text(json.dumps(plain))
        self.plan = {
            "strategy": "hierarchical_iid",
            "groups": [
                {
                    "name": ACTION_SPACE,
                    "action_space": ACTION_SPACE,
                    "weight": 1.0,
                    "datasets": {
                        "mode": "explicit",
                        "weights": {"p0": 0.325, "p1a": 0.325, "recovery": 0.35},
                    },
                    "task": {"mode": "none", "key": None},
                    "episode": {"mode": "uniform"},
                    "timestep": {"mode": "uniform"},
                }
            ],
        }
        self.kwargs = {
            "num_actions": 50,
            "image_aug": lambda _: torch.zeros(3, 32, 32),
            "lang_aug_map": None,
        }

    def test_sampler_validates_and_preserves_declared_mixture(self):
        reader = InfiniteDataReader(str(self.folder), sampling_plan=self.plan)
        rng = random.Random(297)
        counts = dict.fromkeys(reader.metas, 0)
        valid = set(self.item["valid_sample_indices"])
        for _ in range(20_000):
            r = reader.sampler.sample(rng)
            counts[r.dataset_name] += 1
            if r.dataset_name == "recovery":
                self.assertIn(r.timestep_index, valid)
        for k, prob in self.plan["groups"][0]["datasets"]["weights"].items():
            self.assertAlmostEqual(counts[k] / 20_000, prob, delta=0.015)
        for method in ("frame_uniform", "hierarchical_epoch"):
            with self.assertRaisesRegex(ValueError, "hierarchical_iid"):
                HierarchicalSampler(reader.metas, {"strategy": method})
        with self.assertRaisesRegex(ValueError, "valid_sample_indices"):
            sparse5_timestep_distribution(
                self.meta, dict(self.item, valid_sample_indices=[11])
            )
        with self.assertRaisesRegex(ValueError, "length"):
            sparse5_timestep_distribution(self.meta, dict(self.item, length=120))

    def test_keep_original_frame_distribution_and_uniform_recovery_episodes(self):
        reader = InfiniteDataReader(str(self.folder), sampling_plan=self.plan)
        metas = reader.metas
        for name, indices in (
            ("p0", [[1, 8], [5, 6, 40, 45, 56, 70]]),
            ("p1a", [[3], [20, 21, 22]]),
        ):
            metas[name]["_episodes"] = [
                {"length": 110, "valid_sample_indices": starts} for starts in indices
            ]
        # Additional repair has only one eligible start. It should still receive
        # the same total mass as the much longer repair.
        metas["recovery"]["_episodes"].append(
            dict(
                self.item,
                repair_spans=[[95, 100]],
                terminal=True,
                valid_sample_indices=[95],
            )
        )
        template = self.plan["groups"][0]
        original = dict(
            template,
            name="original",
            weight=0.7,
            datasets={"mode": "explicit", "weights": {"p0": 8, "p1a": 4}},
            episode={"mode": "valid_frames"},
        )
        recovery = dict(
            template,
            name="recovery",
            weight=0.3,
            datasets={"mode": "explicit", "weights": {"recovery": 1}},
        )
        plan = dict(self.plan, groups=[original, recovery])
        sampler = HierarchicalSampler(metas, plan)
        self.assertEqual(
            [d.cumulative_frames for d in sampler.groups[0].datasets],
            [(2, 8), (1, 4)],
        )
        self.assertIsNone(sampler.groups[1].datasets[0].cumulative_frames)
        rng = random.Random(297)
        draws = 50_000
        counts = Counter()
        for _ in range(draws):
            r = sampler.sample(rng)
            name, ep, t = r.dataset_name, r.episode_index, r.timestep_index
            self.assertIn(t, metas[name]["_episodes"][ep]["valid_sample_indices"])
            counts[name, ep, t if name != "recovery" else None] += 1
        self.assertEqual(len(counts), 12 + 2)
        for (name, _, _), count in counts.items():
            p = 0.3 / 2 if name == "recovery" else 0.7 / 12
            self.assertAlmostEqual(count / draws, p, delta=0.006)
        # Frame-uniform selection is also valid without a recovery pool.
        sampler = HierarchicalSampler(
            {n: metas[n] for n in ("p0", "p1a")}, dict(plan, groups=[original])
        )
        self.assertIsNotNone(sampler.sample(rng).timestep_index)
        with self.assertRaisesRegex(ValueError, "cannot override selective"):
            HierarchicalSampler(
                metas,
                dict(
                    plan,
                    groups=[original, dict(recovery, episode={"mode": "valid_frames"})],
                ),
            )
        with self.assertRaisesRegex(ValueError, "task.mode=none"):
            HierarchicalSampler(
                metas,
                dict(
                    plan,
                    groups=[
                        dict(original, task={"mode": "uniform", "key": "task"}),
                        recovery,
                    ],
                ),
            )
        for bad in ([0, 0], [-1], [110], None):
            metas["p0"]["_episodes"][0]["valid_sample_indices"] = bad
            with (
                self.subTest(starts=bad),
                self.assertRaisesRegex(ValueError, "valid_sample_indices"),
            ):
                HierarchicalSampler(metas, plan)

    def test_actual_reader_video_absolute_indices_and_collation(self):
        def draw(seed):
            reader = InfiniteDataReader(
                str(self.folder),
                sampling_plan=self.plan,
                sampling_seed=seed,
                num_views=1,
            )
            # Keep the real decoder; omit photometric randomness in this test.
            reader.image_aug = lambda im: (
                torch.from_numpy(np.array(im)).permute(2, 0, 1).float()
            )
            it = iter(reader)
            return [next(it) for _ in range(16)]

        samples = draw(2026)
        batch = HeterogeneousActionCollator()(samples)
        keys = [(s["dataset_name"], s["sample_index"]) for s in samples]
        self.assertEqual(
            keys, [(s["dataset_name"], s["sample_index"]) for s in draw(2026)]
        )
        self.assertNotEqual(
            keys, [(s["dataset_name"], s["sample_index"]) for s in draw(2027)]
        )
        self.assertEqual(set(batch["dataset_name"]), {"p0", "p1a", "recovery"})
        timeline = SelectiveTimeline.from_metadata(self.meta, self.item)
        for i, md in enumerate(batch["sampling_metadata"]):
            t = md["sample_index"]
            self.assertEqual(batch["proprio"][i, 0].item(), t)
            self.assertAlmostEqual(batch["image_input"][i].mean().item(), t, delta=5)
            stop = timeline.stop(t) if md["dataset_name"] == "recovery" else 110
            self.assertEqual(
                batch["action_valid_mask"][i].sum().item(), 53 * min(stop - t, 50)
            )
        self.assertTrue((batch["action"][~batch["action_valid_mask"]] == 0).all())

    def test_mask_before_next_controller_scheduled_and_validation(self):
        handler = Sparse5EpisodeHandler(self.meta, num_views=1)
        for t, keep in ((10, 20), (25, 5), (60, 15), (70, 5), (75, 25), (99, 1)):
            s = handler.sample_episode(0, sample_index=t, **self.kwargs)
            self.assertEqual(s["sample_index"], t)
            self.assertTrue(s["action_valid_mask"][:keep].all())
            self.assertFalse(s["action_valid_mask"][keep:].any())
            self.assertFalse(s["action"][keep:].count_nonzero())
            self.assertFalse(s["impel_valid_mask"][keep:].any())
            self.assertFalse(s["impel_engagement"][keep:].count_nonzero())
        with patch("lambda0.data.domain_handler.sparse5.decode") as decode:
            for t in (0, 26, 30, 59, 71, 74, 100, 109):
                with self.assertRaises(ValueError):
                    handler.sample_episode(0, sample_index=t, **self.kwargs)
            decode.assert_not_called()
        for samples in (
            handler.iter_episode(0, training=False, **self.kwargs),
            handler.iter_validation_episode(0, samples_per_episode=110, **self.kwargs),
        ):
            self.assertEqual(
                [s["sample_index"] for s in samples], self.item["valid_sample_indices"]
            )


if __name__ == "__main__":
    unittest.main()
