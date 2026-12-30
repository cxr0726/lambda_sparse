"""CPU-only preflight and checkpoint dispatch, without model updates."""

import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lambda0.data.domain_handler.sparse5 import sparse5_timestep_distribution
from lambda0.data.normalization import DatasetNormalizer
from lambda0.training import l9_eval, runner
from lambda0.training.sparse5 import (
    PICK_HOLD_DATASET,
    PICK_HOLD_GROUP,
    _validate_pick_hold_ankles,
    validate_sparse5_resume,
)
from scripts.pick_hold.check_data import check_masks


ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "configs/lambda0/posttrain"
PRESET = RECIPES / "partymimic_pick_hold/sparse5_midtrain100k_lora_r32.train.json"


def sample_stats():
    stats = json.loads((RECIPES / "partymimic_t2/t2_v1_l9norm.stats.json").read_text())
    indices = [40, 41, 49, 50]
    action = stats["action"]
    raw = {key: [action[key][i] for i in indices] for key in ("q01", "q99", "location", "scale")}
    policy = {"indices": indices, "target_max_abs": 2.5, "factors": [1, 1, 4, 1], "raw": raw}
    action["q01"][49] -= 3 * action["scale"][49]
    action["q99"][49] += 3 * action["scale"][49]
    action["scale"][49] *= 4
    return stats, policy


class PickHoldEvalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pm = self.root / "partymimic_sparse"
        self.script = self.pm / "tools/eval/eval_pick_hold_vla.py"
        self.script.parent.mkdir(parents=True)
        self.script.touch()
        self.data = self.root / "data/pick_and_hold_480"
        self.manifest = self.pm / "manifests/pick_hold_eval.json"
        self.manifest.parent.mkdir()
        self.manifest.write_text("{}")
        self.ckpt = self.root / "out/ckpt-5000"
        self.ckpt.mkdir(parents=True)
        env = patch.dict(
            os.environ,
            PICK_HOLD_PARTYMIMIC_ROOT=os.path.relpath(self.pm),
            PICK_HOLD_PARTYMIMIC_PYTHON=sys.executable,
            PICK_HOLD_OPENLAMBDA_ROOT=str(ROOT),
            PICK_HOLD_OPENLAMBDA_PYTHON=sys.executable,
            PICK_HOLD_DATA_ROOT="/unused/inherited",
            PICK_HOLD_EVAL_LIMIT="0",
            PICK_HOLD_EVAL_DEVICE="cuda:0",
            T2_MANIFEST="/unused/t2",
            L9_PARTYMIMIC_ROOT="/unused/l9",
            CUDA_VISIBLE_DEVICES="5",
            WORLD_SIZE="1",
            RANK="0",
            ACCELERATE_MIXED_PRECISION="bf16",
        )
        env.start()
        os.environ.pop("PICK_HOLD_RUNTIME_ROOT", None)
        self.addCleanup(env.stop)

    def test_save_and_resume_isolated_child(self):
        self.script.write_text("""
import os, sys, json
from pathlib import Path
opts = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
assert Path.cwd() == Path(os.environ["PICK_HOLD_RUNTIME_ROOT"])
assert os.environ["PICK_HOLD_OPENLAMBDA_PYTHON"] == os.environ["L9_OPENLAMBDA_PYTHON"] == sys.executable
assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"
assert not {"WORLD_SIZE", "RANK", "ACCELERATE_MIXED_PRECISION"} & os.environ.keys()
assert opts["--protocol"] == "strict25" and opts["--device"] == "cuda:0"
assert opts["--openlambda-root"] == os.environ["PICK_HOLD_OPENLAMBDA_ROOT"]
assert opts["--data-root"] == os.environ["PICK_HOLD_DATA_ROOT"]
assert opts["--max-steps"] == "650"
assert Path("manifests/pick_hold_eval.json").is_file()
assert not Path(opts["--data-root"], "pick_hold_480/meta/eval").exists()
checkpoint = Path(opts["--model"])
assert checkpoint.is_dir()
summary = Path(opts["--output"], checkpoint.name, "summary.json")
print("resume" if summary.exists() else "save")
summary.write_text(json.dumps({"groups":{"val":{"count":50}}}))
""")
        accelerator = Mock(is_main_process=True, device=Mock(type="cpu"))
        logger = Mock(spec=logging.Logger)
        for _ in range(2):
            l9_eval.evaluate_saved_checkpoint(
                accelerator, self.ckpt, self.ckpt.parent, logger,
                task="pick_hold", data_root=self.data,
            )
        logger.exception.assert_not_called()
        self.assertEqual(accelerator.wait_for_everyone.call_count, 4)
        log = self.ckpt.parent / "vla_eval/ckpt-5000/runner.log"
        self.assertEqual(log.read_text().splitlines(), ["save", "resume"])
        self.assertEqual(os.environ["WORLD_SIZE"], "1")

    def test_manual_eval_uses_same_paths_as_training(self):
        self.script.write_text("""
import os, sys
from pathlib import Path
options = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
assert options["--protocol"] == "strict25"
assert options["--device"] == "cuda:0"
assert options["--data-root"] == os.environ["PICK_HOLD_DATA_ROOT"]
assert options["--max-steps"] == "650"
assert Path("manifests/pick_hold_eval.json").is_file()
assert Path(options["--output"]) == Path(options["--model"]).parent / "vla_eval"
assert Path(options["--openlambda-root"], "scripts/sparse5_eval_worker.py").is_file()
assert Path.cwd() == Path(os.environ["PICK_HOLD_PARTYMIMIC_ROOT"])
""")
        subprocess.run(
            ["bash", str(ROOT / "scripts/pick_hold/run.sh"), "eval", "out/ckpt-5000"],
            cwd=self.root,
            env={**os.environ, "PICK_HOLD_DATA_ROOT": "data/pick_and_hold_480",
                 "PICK_HOLD_PARTYMIMIC_ROOT": "partymimic_sparse"},
            check=True,
        )

    def test_real_sampler_and_parquet_masks_include_walking(self):
        n, stop = 240, 210
        meta = {
            "root_path": str(self.root),
            "data_path": "test.parquet",
            "sparse5_sampling": {"grip_weight": 1.0, "idle_weight": 1.0},
        }
        item = {
            "episode_index": 0, "case": "walk", "length": n, "walk_ticks": 100,
            "ready": stop - 50, "training_start": 0, "training_length": stop,
            "valid_sample_indices": list(range(stop - 4)), "repair_spans": [[0, stop]],
        }
        parquet = self.root / "test.parquet"
        cmd = np.zeros((n, 42), np.float32)
        cmd[:100, 0] = np.linspace(0, 0.30, 100)
        hand = np.zeros((n, 2), np.float32)
        hand[135:, 1] = 1
        masks = np.zeros((n, 50), bool)
        for tick in range(stop - 4):
            masks[tick, :min(50, stop - tick)] = True

        def write():
            pq.write_table(pa.table({
                "cmd.ref_kp_pose_w": pa.FixedSizeListArray.from_arrays(cmd.ravel(), 42),
                "cmd.hand_action": pa.FixedSizeListArray.from_arrays(hand.ravel(), 2),
                "meta.valid_mask": pa.FixedSizeListArray.from_arrays(masks.ravel(), 50),
            }), parquet)

        write()
        starts, probability = sparse5_timestep_distribution(meta, item)
        self.assertEqual((starts[0], starts[-1]), (0, stop - 5))
        self.assertAlmostEqual(probability[:100].sum(), 100 / (stop - 4))
        check_masks(parquet, item, starts, probability.cumsum())
        masks[:120] = False
        write()
        with self.assertRaisesRegex(ValueError, "Parquet target mask"):
            check_masks(parquet, item, starts, probability.cumsum())

    def test_ankle_calibration_verifies_values_and_channel_ids(self):
        stats, policy = sample_stats()
        raw = policy["raw"]
        action = stats["action"]
        _validate_pick_hold_ankles(action, policy)
        path = self.root / "stats.json"
        path.write_text(json.dumps(stats))
        before = DatasetNormalizer(RECIPES / "partymimic_t2/t2_v1_l9norm.stats.json")
        after = DatasetNormalizer(path)
        commands = before.action_location + before.action_scale
        normalized = after.normalize_action(commands)
        expected = np.ones(53)
        expected[49] = 0.25
        np.testing.assert_allclose(normalized, expected, atol=2e-5)
        np.testing.assert_allclose(after.denormalize_action(normalized), commands, atol=1e-6)
        for key, values in raw.items():
            with self.subTest(stale_parameter=key):
                wrong = deepcopy(action)
                wrong[key][49] = values[2] if key != "location" else values[2] + .001
                with self.assertRaisesRegex(ValueError, "ankle"):
                    _validate_pick_hold_ankles(wrong, policy)
        for wrong in ({"factors": [1, 1, 1, 1]}, {"factors": [1, 4, 1, 1]},
                      {"indices": [40, 41, 48, 50]}, {"target_max_abs": 3.0}):
            with self.assertRaisesRegex(ValueError, "ankle"):
                _validate_pick_hold_ankles(action, {**policy, **wrong})
        for target in (None, 40, 41, 50):
            wrong = deepcopy(action)
            for key, values in raw.items():
                wrong[key][49] = values[2]
            if target is not None:
                wrong["q01"][target] -= 3 * wrong["scale"][target]
                wrong["q99"][target] += 3 * wrong["scale"][target]
                wrong["scale"][target] *= 4
            with self.assertRaisesRegex(ValueError, "ankle"):
                _validate_pick_hold_ankles(wrong, policy)

    def test_recipe_preflight_and_normalization_guards(self):
        cfg = json.loads(PRESET.read_text())
        settings = cfg["training"]
        self.assertEqual((settings["iters"], settings["save_interval"]), (30000, 5000))
        self.assertEqual(settings["vlm_lora"]["rank"], 32)
        self.assertIn("reset0", cfg["output"])
        self.assertFalse(cfg["rtc"])
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text('{"training_contract":"lambda0_velocity_v1"}')
        (model / "training_config.json").write_text('{"release_stage":"midtrain"}')
        bundle = self.data / "pick_hold_480_bundle"
        train = list(range(1368))
        entry = {"normalization_group": PICK_HOLD_GROUP, "train": train, "validation": list(range(1368, 1440))}
        name = PICK_HOLD_DATASET
        stats, policy = sample_stats()
        stats.update(dataset_name=name, normalization_group=PICK_HOLD_GROUP, calibration={
            "transform": "pooled", "pick_training_start": 0,
            "ankle_scale_policy": policy,
            "pooled_rows": {"proprio": 455893, "action": 21936815},
            "pick_representative_episodes": train[::3],
        })
        stats["training_episodes"][name] = train
        for split in ("train", "validation"):
            (bundle / split).mkdir(parents=True)
            (bundle / split / f"{name}.json").write_text(json.dumps({
                "normalization_path": f"../stats/{name}.json",
                "datalist": [{"ready": 200, "training_start": 0, "training_length": 250,
                              "repair_spans": [[0, 250]], "valid_sample_indices": list(range(246))}],
            }))
        manifest = bundle / "manifest.json"
        manifest.write_text(json.dumps({"datasets": {name: entry}}))
        active = bundle / "stats" / f"{name}.json"
        saved = self.ckpt / "data_bundle/stats" / active.name
        for path in (active, saved):
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(stats))
        cfg.update(data=str(bundle), data_root=str(self.data), output="new", model=str(model))
        recipe = self.root / "recipe.json"
        recipe.write_text(json.dumps(cfg))

        def check(*args):
            with patch("lambda0.data.bundle.verify_bundle"), redirect_stdout(io.StringIO()) as stream:
                runner.main(["--config", str(recipe), "--check-only", *args])
            return json.loads(stream.getvalue())

        resolved = check()
        self.assertEqual(resolved["pick_hold_checkpoint_eval_paths"]["data_root"], str(self.data))
        self.assertEqual(resolved["pick_hold_checkpoint_eval_paths"]["manifest"], str(self.manifest))
        self.assertTrue(resolved["training"]["pick_hold_checkpoint_eval"])
        self.assertEqual(resolved["training"]["gradient_accumulation_steps"], 4)
        for task in ("l9", "t2"):
            with self.assertRaisesRegex(ValueError, "only one"):
                check(f"--{task}-checkpoint-eval")
        with self.assertRaisesRegex(ValueError, "rtc=false"):
            check("--rtc")
        self.manifest.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "pick_hold_eval.json"):
            check()
        self.assertFalse(check("--no-pick-hold-checkpoint-eval")["training"]["pick_hold_checkpoint_eval"])
        validate_sparse5_resume(manifest, self.ckpt)
        for key, value in (
            ("pick_training_start", 20),
            ("pick_start_offset_from_walk_ticks", 20),
            ("pooled_rows", {"proprio": 411849, "action": 19734615}),
        ):
            bad = {**stats, "calibration": {**stats["calibration"], key: value}}
            active.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "pooled"):
                check("--no-pick-hold-checkpoint-eval")
        active.write_text(json.dumps(stats))
        validation = bundle / "validation" / f"{name}.json"
        original_meta = validation.read_text()
        bad = json.loads(original_meta)
        bad["datalist"][0]["training_start"] = 20
        validation.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, "from reset"):
            check("--no-pick-hold-checkpoint-eval")
        validation.write_text(original_meta)
        scale = stats["action"]["scale"]
        original = scale[51]
        scale[51] = 5e-7
        active.write_text(json.dumps(stats))
        with self.assertRaisesRegex(ValueError, "left hand"):
            check("--no-pick-hold-checkpoint-eval")
        scale[51] = original
        stats["calibration"]["pick_representative_episodes"][0] = 1368
        active.write_text(json.dumps(stats))
        with self.assertRaisesRegex(ValueError, "normalization changed"):
            validate_sparse5_resume(manifest, self.ckpt)
        with self.assertRaisesRegex(ValueError, "pooled"):
            check("--no-pick-hold-checkpoint-eval")
