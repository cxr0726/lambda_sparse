"""CPU coverage for round-zero initialization and mask-aware Sparse5 weights."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from lambda0.models.action_loss import compute_heterogeneous_loss
from lambda0.models.action_specs import (
    MAX_ACTION_DIM,
    ROBOT_PARTYMIMIC_SPARSE5,
    action_space_config,
)
from lambda0.training import runner


class WeightedLossTests(unittest.TestCase):
    def test_round1_config_keeps_equal_scalar_weights(self):
        cfg = Path(__file__).resolve().parents[1] / (
            "configs/lambda0/posttrain/partymimic_l9/"
            "sparse5_lora32_recovery_round1.train.json"
        )
        enabled = json.loads(cfg.read_text())["training"]["sparse5_block_weights"]
        self.assertIs(enabled, False)
        # A wrist coordinate and a finger get exactly the same weight as a pelvis
        # coordinate. The short teacher tail contributes no post-handback labels.
        x = torch.ones((2, 50, MAX_ACTION_DIM), requires_grad=True)
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[0, :5, :53] = True
        mask[1, :, :53] = True
        y = torch.zeros_like(x)
        y[0, :5, 52] = 4.0
        y[~mask] = 100.0
        loss = compute_heterogeneous_loss(
            x, y, torch.tensor([6, 6]), mask, sparse5_block_weights=enabled
        )["loss"]
        torch.testing.assert_close(loss, (x - y)[mask].square().mean())
        loss.backward()
        torch.testing.assert_close(x.grad, 2 * (x - y) * mask / mask.sum())

    def test_nonuniform_valid_lengths_gradient_and_raw_metrics(self):
        pred = torch.ones((3, 50, MAX_ACTION_DIM), requires_grad=True)
        mask = torch.zeros_like(pred, dtype=torch.bool)
        mask[0, :5, :53] = True  # just before handback
        mask[1, :, :53] = True
        mask[2, :10, :36] = True  # another robot with hand/wrist block names
        expected = mask.float()
        for start, end, weight in [
            (15, 18, 2.5),
            (24, 27, 2.5),
            (18, 24, 1.5),
            (27, 33, 1.5),
            (51, 53, 8),
        ]:
            expected[:2, :, start:end] *= weight
        target = torch.zeros_like(pred)
        target[0, :5, 52] = 3
        target[~mask] = 1e4
        ids = torch.tensor([6, 6, 3])
        plain = compute_heterogeneous_loss(pred, target, ids, mask)
        result = compute_heterogeneous_loss(
            pred, target, ids, mask, sparse5_block_weights=True
        )
        for name in plain.keys() - {"loss"}:
            torch.testing.assert_close(result[name], plain[name])
        self.assertEqual(expected.sum().item(), 55 * 82 + 10 * 36)
        err = pred - target
        torch.testing.assert_close(plain["loss"], err[mask].square().mean())
        torch.testing.assert_close(
            result["loss"], (expected * err.square()).sum() / expected.sum()
        )
        result["loss"].backward()
        torch.testing.assert_close(pred.grad, 2 * err * expected / expected.sum())
        self.assertEqual(torch.count_nonzero(pred.grad[~mask]).item(), 0)

    def test_invalid_sample_is_rejected(self):
        pred = torch.zeros((2, 50, 53), dtype=torch.bfloat16)
        mask = torch.zeros_like(pred, dtype=torch.bool)
        mask[0] = True
        with self.assertRaisesRegex(ValueError, "without valid"):
            compute_heterogeneous_loss(
                pred, pred, torch.tensor([6, 6]), mask, sparse5_block_weights=True
            )


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class WarmStartTests(unittest.TestCase):
    def test_recovery_checkpoint_includes_metadata_only(self):
        from lambda0.training.engine import _copy_release_bundle

        src = self.root / "example"
        dst = self.root / "data_bundle"
        for child in ("train", "stats", "validation", "data", "videos"):
            (src / child).mkdir(parents=True)
        write_json(src / "manifest.json", {"recovery": {"fm_policy": "diagnostic_only"}})
        write_json(src / "train/l9_recovery.json", {"root_path": "example"})
        _copy_release_bundle(src / "manifest.json", dst)
        self.assertTrue((dst / "train/l9_recovery.json").is_file())
        self.assertTrue((dst / "stats").is_dir())
        self.assertFalse((dst / "data").exists())
        self.assertFalse((dst / "videos").exists())

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.src = self.root / "theta0"
        self.bundle = self.root / "bundle"
        self.contract = "lambda0_velocity_v1"
        spec = ROBOT_PARTYMIMIC_SPARSE5
        self.parent = {"release_stage": "posttrain", "initialization": "midtrain"}
        self.model = {
            "model_type": "lambda0",
            "training_contract": self.contract,
            "num_actions": 50,
            "use_proprio": True,
            "num_domains": 30,
            "state_conditioning_mode": "discrete_vlm",
            "state_discrete_bins": 256,
            "action_space_specs": action_space_config(),
        }
        self.setup = {
            "stage": "posttrain",
            "model": "theta0",
            "initialization": "posttrain",
            "data": "bundle",
            "data_root": "data",
            "output": "new_round",
            "resume": "none",
            "rtc": False,
            "training": {
                "trainable_action_space_ids": [6],
                "sparse5_block_weights": True,
                "learning_rate": 3e-5,
                "num_domains": 30,
                "ema_decay": 0,
                "vlm_lora": {"rank": 32, "alpha": 64, "lr_coef": 1, "merger": "frozen"},
            },
        }
        self.stats = {
            "dataset_name": "original",
            "action_space": spec.name,
            "action": {"min": [0] * 53},
            "proprio": {"max": [1] * 46},
        }
        write_json(self.src / "data_bundle/stats/original.json", self.stats)
        manifest = {"contract": self.contract, "bundle_version": 2, "datasets": {}}
        for name in ("original", "extra"):
            (self.root / "data" / name).mkdir(parents=True)
            manifest["datasets"][name] = {"train": [0], "validation": []}
            meta = {
                "dataset_name": name,
                "root_path": name,
                "action_space": spec.name,
                "normalization_path": f"../stats/{name}.json",
                "release_contract": self.contract,
                "datalist": [
                    {"episode_index": 0, "valid_sample_indices": [0], "length": 1}
                ],
            }
            write_json(self.bundle / "train" / f"{name}.json", meta)
            write_json(
                self.bundle / "stats" / f"{name}.json",
                dict(self.stats, dataset_name=name),
            )
        write_json(self.bundle / "manifest.json", manifest)

    def preflight(self):
        write_json(self.src / "config.json", self.model)
        write_json(self.src / "training_config.json", self.parent)
        config = self.root / "test.json"
        write_json(config, self.setup)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), patch.dict(os.environ, WORLD_SIZE="1"):
            runner.main(["--config", str(config), "--check-only"])
        return json.loads(output.getvalue())["training"]

    def test_new_optimizer_preserves_checkpoint_source(self):
        settings = self.preflight()
        self.assertEqual(settings["models"], str(self.src))
        self.assertEqual(settings["resume_from_checkpoint"], "none")
        self.assertTrue(settings["sparse5_block_weights"])
        self.assertEqual(settings["rtc_max_delay"], 0)
        self.assertEqual(settings["vlm_lora"]["merger"], "frozen")
        self.assertFalse((self.root / "new_round").exists())

    def test_forbid_stats_changes(self):
        changed = dict(self.stats, dataset_name="extra", action={"min": [1] * 53})
        write_json(self.bundle / "stats/extra.json", changed)
        with self.assertRaisesRegex(ValueError, "normalization differs"):
            self.preflight()

    def test_forbid_chaining_recovery_rounds(self):
        self.parent["initialization"] = "posttrain"
        with self.assertRaisesRegex(ValueError, "round-0"):
            self.preflight()

    def test_guard_against_accidental_changes(self):
        for key, value, message in (
            ("sparse5_block_weights", 1, "JSON boolean"),
            ("reset_action_space_ids", [6], "cannot reset"),
            ("num_domains", 31, "num_domains"),
        ):
            with (
                self.subTest(key=key),
                patch.dict(self.setup["training"], {key: value}),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.preflight()
        self.model["action_space_specs"] = [
            s for s in action_space_config() if s["id"] != 6
        ]
        with self.assertRaisesRegex(ValueError, "53D head"):
            self.preflight()


if __name__ == "__main__":
    unittest.main()
