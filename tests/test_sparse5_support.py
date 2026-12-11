"""Unit tests for PartyMimic Sparse5 (id=6) action spec, handler, prepare, and loss masking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


class Sparse5SupportTests(unittest.TestCase):
    def test_robot_partymimic_sparse5_action_spec(self):
        from lambda0.models.action_specs import (
            ROBOT_PARTYMIMIC_SPARSE5,
            get_action_space_spec,
        )

        spec = get_action_space_spec("robot_partymimic_sparse5")
        self.assertEqual(spec, ROBOT_PARTYMIMIC_SPARSE5)
        self.assertEqual(get_action_space_spec(6), ROBOT_PARTYMIMIC_SPARSE5)
        self.assertEqual(spec.id, 6)
        self.assertEqual(spec.proprio_dim, 46)
        self.assertEqual(spec.action_dim, 53)
        self.assertEqual(sum(b.width for b in spec.blocks), 53)

    def test_extend_specs_adds_sparse5_without_changing_midtrain_heads(self):
        from lambda0.models.action_specs import ACTION_SPACE_SPECS
        from lambda0.models.heterogeneous_action_space import HeterogeneousActionSpace

        midtrain_specs = {k: v for k, v in ACTION_SPACE_SPECS.items() if k < 6}
        space = HeterogeneousActionSpace(
            hidden_size=64, dim_time=16, action_space_specs=midtrain_specs
        )
        old_enc_w = space.action_encoders["2"].weight.detach().clone()
        old_dec_w = space.action_decoders["5"].weight.detach().clone()

        added = space.extend_specs(ACTION_SPACE_SPECS)
        self.assertEqual(added, (6,))
        self.assertIn("6", space.action_encoders)
        self.assertIn("6", space.action_decoders)
        self.assertEqual(space.action_encoders["6"].in_features, 53 + 2 * 46 + 16)
        self.assertEqual(space.action_decoders["6"].out_features, 53)
        torch.testing.assert_close(space.action_encoders["2"].weight, old_enc_w)
        torch.testing.assert_close(space.action_decoders["5"].weight, old_dec_w)

    def test_heterogeneous_loss_ignores_masked_tail_padding(self):
        from lambda0.models.action_loss import compute_heterogeneous_loss
        from lambda0.models.action_specs import MAX_ACTION_DIM

        pred = torch.zeros((2, 50, MAX_ACTION_DIM))
        target = torch.zeros((2, 50, MAX_ACTION_DIM))
        mask = torch.zeros((2, 50, MAX_ACTION_DIM), dtype=torch.bool)
        # Sample 0: full 50 valid rows; Sample 1: only first 10 valid rows, huge garbage on padded tail
        mask[0, :, :53] = True
        mask[1, :10, :53] = True
        target[0, :, :53] = 1.0
        target[1, :10, :53] = 1.0
        target[1, 10:, :53] = 1e6  # padded tail must have ZERO effect on loss!

        out = compute_heterogeneous_loss(
            pred, target, torch.tensor([6, 6]), valid_mask=mask
        )
        self.assertAlmostEqual(float(out["loss"].item()), 1.0, places=6)

    def test_load_sparse5_parquet_and_raw_episode(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from lambda0.data.domain_handler.sparse5 import (
            load_sparse5_anchored_rows,
            sparse5_valid_action_row_count,
        )
        from lambda0.data.prepare import raw_episode

        n = 60
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parquet_path = root / "data/chunk-000/episode_000000.parquet"
            parquet_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = np.zeros((n, 6, 7), dtype=np.float32)
            cmd[..., 3] = 1.0
            cmd[:, :, 0] = np.linspace(0.0, 0.5, n)[:, None]
            cmd[:, 0, 2] = 0.78
            table = pa.table(
                {
                    "obs.proprio": [
                        [float(j) for j in range(29)] + [0.25, 0.75, -0.01, 0.04, -0.99]
                        for _ in range(n)
                    ],
                    "obs.hand_q": [
                        [100.0 + j for j in range(7)] + [200.0 + j for j in range(7)]
                        for _ in range(n)
                    ],
                    "obs.meas_pelvis_pose_w": [
                        [float(i) * 0.01, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0]
                        for i in range(n)
                    ],
                    "cmd.ref_kp_pose_w": [cmd[i].ravel().tolist() for i in range(n)],
                    "cmd.hand_action": [[0.0, 0.5] for _ in range(n)],
                    "task_index": [0] * n,
                }
            )
            pq.write_table(table, parquet_path)

            meta = {
                "handler": "lambda0.data.domain_handler.sparse5:Sparse5EpisodeHandler",
                "root_path": str(root),
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "chunks_size": 1000,
                "action_space": "robot_partymimic_sparse5",
            }
            item = {"episode_index": 0, "length": n}
            state, action, sm, am = raw_episode(meta, item)
            expected_rows = sparse5_valid_action_row_count(n)
            self.assertEqual(state.shape, (n, 46))
            # Verify exact HUMANO kinematic-tree + alphabetical finger order
            np.testing.assert_allclose(state[0, 0:22], np.arange(22, dtype=np.float32))
            np.testing.assert_allclose(
                state[0, 22:29], [103, 104, 105, 106, 100, 101, 102]
            )
            np.testing.assert_allclose(state[0, 29:36], np.arange(22, 29, dtype=np.float32))
            np.testing.assert_allclose(
                state[0, 36:43], [203, 204, 205, 206, 200, 201, 202]
            )
            np.testing.assert_allclose(state[0, 43:46], [-0.01, 0.04, -0.99], atol=1e-6)
            self.assertEqual(action.shape, (expected_rows, 53))
            self.assertTrue(sm.all())
            self.assertTrue(am.all())
            # First frame of chunk 0 must have exact 0.0 pelvis XY
            np.testing.assert_allclose(action[0, :2], [0.0, 0.0], atol=1e-6)
            self.assertAlmostEqual(float(action[0, 2]), 0.78, places=6)

    def test_dual_path_proprio_enabled_for_sparse5_only_in_discrete_vlm(self):
        from types import SimpleNamespace
        from lambda0.models.modeling_lambda0 import Lambda0
        from lambda0.models.state_conditioning import DISCRETE_VLM

        dummy = SimpleNamespace(
            use_proprio=True,
            state_conditioning_mode=DISCRETE_VLM,
        )
        proprio = torch.arange(2 * 138, dtype=torch.float32).reshape(2, 138) + 1.0
        mask = torch.zeros((2, 138), dtype=torch.bool)
        mask[:, :46] = True
        space_ids = torch.tensor([5, 6], dtype=torch.long)

        enc_p, enc_m = Lambda0._select_action_expert_proprio(
            dummy, proprio, mask, space_ids
        )
        # Legacy id=5 must remain zeroed in discrete_vlm mode
        torch.testing.assert_close(enc_p[0], torch.zeros_like(proprio[0]))
        self.assertFalse(bool(enc_m[0].any()))
        # Sparse5 id=6 receives exact continuous proprio + valid mask (dual-path)
        torch.testing.assert_close(enc_p[1], proprio[1])
        torch.testing.assert_close(enc_m[1], mask[1])

    def test_spatial_image_aug_disabled_preserves_geometry(self):
        from PIL import Image
        from lambda0.data.image_augmentation import ImageAugmentation

        # Single high-contrast red dot on black background: spatial_aug=False must never shift its coordinates.
        arr = np.zeros((180, 320, 3), dtype=np.uint8)
        arr[100:110, 200:210, 0] = 255
        img = Image.fromarray(arr)

        aug = ImageAugmentation(training=True, spatial_aug=False)
        torch.manual_seed(0)
        for _ in range(10):
            out = aug(img, camera_name="main")
            self.assertEqual(tuple(out.shape), (3, 180, 320))
            # Background outside the exact [100:110, 200:210] box must stay spatially uniform
            # (ColorJitter may shift uniform black slightly via contrast, but must never move/rotate edges).
            bg_mask = torch.ones((180, 320), dtype=torch.bool)
            bg_mask[100:110, 200:210] = False
            bg_r = out[0][bg_mask]
            self.assertLess(float((bg_r.max() - bg_r.min()).item()), 1e-5)
            box_r = out[0, 100:110, 200:210]
            self.assertLess(float((box_r.max() - box_r.min()).item()), 1e-5)
            self.assertGreater(float((box_r.mean() - bg_r.mean()).item()), 0.05)

    def test_l9_fullft_config_contract(self):
        import json
        from lambda0.training.runner import batch_layout, validate_settings

        cfg_path = (
            Path(__file__).resolve().parents[1]
            / "configs/lambda0/posttrain/partymimic_l9/sparse5_midtrain100k_fullft.train.json"
        )
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["stage"], "posttrain")
        self.assertEqual(cfg["initialization"], "midtrain")
        self.assertTrue(cfg["model"].endswith("lambda0-midtrain-100k"))
        self.assertTrue(cfg["data"].endswith("l9_v2_stage3_bundle"))
        self.assertTrue(cfg["output"].endswith("l9_v2_ep2_sparse5_posttrain_fullft"))
        self.assertEqual(
            batch_layout(cfg["global_batch_size"], cfg["batch_size"], world_size=1),
            cfg["gradient_accumulation_steps"],
        )
        t = cfg["training"]
        self.assertEqual(t["iters"], 20000)
        self.assertEqual(t["save_interval"], 5000)
        self.assertFalse(t["freeze_vlm"])
        self.assertAlmostEqual(t["vlm_lr_coef"], 0.1)
        self.assertEqual(t["warmup_steps"], 500)
        self.assertFalse(t["spatial_image_aug"])
        self.assertTrue(t["gradient_checkpointing"])
        self.assertTrue(t["action_expert_gradient_checkpointing"])
        validate_settings(t)


if __name__ == "__main__":
    unittest.main()
