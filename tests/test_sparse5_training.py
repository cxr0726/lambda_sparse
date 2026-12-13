"""Regression coverage for the opt-in L-9 training recipe."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from lambda0.data.domain_handler.sparse5 import ACTION_SPACE, l9_training_windows
from lambda0.data.hierarchical_sampling import HierarchicalSampler
from lambda0.training.runner import batch_layout, validate_settings
from lambda0.training.sparse5 import Sparse5Training, configure_sparse5_training


CONFIG = (Path(__file__).resolve().parents[1] / "configs/lambda0/posttrain/partymimic_l9"
          / "sparse5_midtrain100k_freezevlm_p1a.train.json")


class Sparse5TrainingTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(CONFIG.read_text())
        self.settings = self.config["training"]
        self.aug = self.settings["proprio_augmentation"]

    def test_recipe_and_validation(self):
        cfg = self.config
        validate_settings(self.settings)
        self.assertEqual(batch_layout(cfg["global_batch_size"], cfg["batch_size"], 1),
                         cfg["gradient_accumulation_steps"])
        self.assertTrue(cfg["data"].endswith("l9_v2_p1a_stage3_bundle"))
        self.assertEqual(self.settings["iters"], 40000)
        self.assertTrue(self.settings["freeze_vlm"] and self.settings["spatial_image_aug"])
        self.assertEqual(self.aug["target_slice"], [29, 36])
        self.assertEqual(self.aug["phase"], "apple_pregrasp")
        self.assertEqual(self.settings["sparse5_static_tail_weight"], 0.25)
        for key, bad in (("phase", "apple"), ("probability", 1.1), ("noise_std", float("nan")),
                         ("mode", "mask"), ("target_slice", [29, 47]), ("enabled", 1),
                         ("action_space_id", 5), ("apply_to_discrete_state", True), ("typo", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_settings(dict(self.settings, proprio_augmentation={**self.aug, key: bad}))
        for weight in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                validate_settings(dict(self.settings, sparse5_static_tail_weight=weight))

    def test_windows_and_train_sampling(self):
        # Non-contiguous source ids, episode-local frame indices, post-release reopen,
        # a pause followed by recovery, and a final hand-only command change.
        stages = [3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5]
        cmd = np.zeros((len(stages), 42), dtype=np.float32)
        cmd[7:, 0] = 0.1
        hands = [[0., x] for x in [1, 0, 0, 1, 0, 0, 0, 0, 0.1, 0.1, 0.1]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "45.parquet"
            pq.write_table(pa.table({"meta.stage_id": stages, "cmd.hand_action": hands,
                                     "cmd.ref_kp_pose_w": cmd.tolist()}), path)
            valid = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10]
            item = dict(length=len(stages), episode_index=45, valid_sample_indices=valid)
            meta = dict(root_path=directory, data_path="{episode_index}.parquet",
                        action_space=ACTION_SPACE, _episodes=[item], normalization_path="stats.json")
            self.assertEqual(l9_training_windows(meta, item), (range(1, 3), range(9, 11)))
            # A P1-A clip can start in stage 4, without an earlier stage transition.
            pq.write_table(pa.table({"meta.stage_id": stages[1:], "cmd.hand_action": hands[1:],
                                     "cmd.ref_kp_pose_w": cmd[1:].tolist()}), path)
            item.update(length=10, valid_sample_indices=[0, 2, 4, 6, 7, 8, 9])
            metas = {"p1a": meta}
            sampler = HierarchicalSampler(metas, {"strategy": "frame_uniform"})
            reader = SimpleNamespace(training=True, sampler=sampler, metas=metas)
            self.assertIsNone(configure_sparse5_training(reader, {}))
            self.assertEqual(sampler.frame_weights, [7])
            reader.training = False
            self.assertIsNone(configure_sparse5_training(reader, self.settings))
            self.assertEqual(sampler.frame_weights, [7])
            reader.training = True
            policy = configure_sparse5_training(reader, self.settings)
            self.assertEqual(policy.reach, {("p1a", 0): range(0, 2)})
            self.assertEqual(policy.summary["augmentation_eligible_starts"], 1)
            self.assertAlmostEqual(policy.summary["augmentation_probability"], 0.15 / 5.5)
            self.assertAlmostEqual(policy.summary["static_tail_probability"], 0.5 / 5.5)
            self.assertEqual(sampler.frame_weights, [5, 0.5])
            self.assertEqual(item["valid_sample_indices"], [0, 2, 4, 6, 7, 8, 9])
            rng = random.Random(41)
            starts = [sampler.sample(rng).timestep_index for _ in range(10000)]
            self.assertEqual(set(starts), set(item["valid_sample_indices"]))
            self.assertAlmostEqual(sum(i >= 8 for i in starts) / len(starts), 1 / 11, delta=.01)

    def test_clean_discrete_state_and_no_label_or_padding_change(self):
        from lambda0.training.engine import prepare_inputs

        def encode(*args, proprio, **kwargs):
            return {"input_ids": (proprio * 128).long()}

        processor = SimpleNamespace(prepare_batch=encode)
        model = SimpleNamespace(training=True, config=SimpleNamespace(
            state_conditioning_mode="discrete_vlm", state_discrete_bins=256,
        ))
        batch = dict(
            proprio=torch.zeros(5, 138), proprio_valid_mask=torch.ones(5, 138, dtype=torch.bool),
            action_space_id=torch.tensor([6, 6, 6, 6, 5]), action=torch.randn(5, 50, 184),
            action_valid_mask=torch.ones(5, 50, 184, dtype=torch.bool),
            image_input=[], image_mask=None, language_instruction=[],
            sampling_metadata=[dict(dataset_name="p0", episode_index=0, sample_index=t)
                               for t in (0, 1, 2, 3, 1)],
        )
        batch["proprio_valid_mask"][2, 30] = False
        batch["action_valid_mask"][1, -1] = False
        aug = Sparse5Training(dict(self.aug, probability=1), {("p0", 0): range(1, 3)}, {})
        clean = prepare_inputs(batch, processor, "cpu", model)
        torch.manual_seed(10)
        noisy = prepare_inputs(batch, processor, "cpu", model, sparse5_training=aug)
        for key in clean:
            if key != "proprio":
                self.assertTrue(torch.equal(clean[key], noisy[key]), key)
        expected = torch.zeros_like(batch["proprio_valid_mask"])
        expected[1:3, 29:36] = True
        expected[2, 30] = False
        self.assertTrue(torch.equal(noisy["proprio"] != clean["proprio"], expected))
        self.assertTrue(torch.equal(clean["proprio"], torch.zeros_like(batch["proprio"])))
        model.training = False
        evaluation = prepare_inputs(batch, processor, "cpu", model, sparse5_training=aug)
        self.assertTrue(torch.equal(evaluation["proprio"], clean["proprio"]))
        aug.augmentation["phase"] = "all"
        self.assertEqual(aug.augment_proprio(batch).any(dim=1).tolist(), [True] * 4 + [False])
        aug.augmentation["probability"] = 0
        self.assertTrue(torch.equal(aug.augment_proprio(batch), clean["proprio"]))

    def test_tail_weight_is_global_and_preserves_other_datasets(self):
        def meta(valid):
            return {"_episodes": [{"valid_sample_indices": valid}]}

        metas = {"long": meta([0, 3, 7, 8]), "short": meta([0, 1]), "other": meta([0])}
        for w in (0, 0.25, 1):
            sampler = HierarchicalSampler(metas, {"strategy": "frame_uniform"})
            sampler.reweight_frame_tails({("long", 0): 7, ("short", 0): 1}, w)
            per_frame = {
                (name, t): mass / len(indices)
                for (name, _, indices), mass in zip(sampler.frame_leaves, sampler.frame_weights)
                for t in indices
            }
            self.assertEqual(sum(sampler.frame_weights), 4 + 3 * w)
            for key in [("long", 7), ("long", 8), ("short", 1)]:
                self.assertEqual(per_frame.get(key, 0), w)
            for key in [("long", 0), ("long", 3), ("short", 0), ("other", 0)]:
                self.assertEqual(per_frame[key], 1)


if __name__ == "__main__":
    unittest.main()
