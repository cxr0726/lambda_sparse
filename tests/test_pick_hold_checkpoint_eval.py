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
from pathlib import Path
from unittest.mock import Mock, patch

from lambda0.training import l9_eval, runner
from lambda0.training.sparse5 import PICK_HOLD_DATASET, PICK_HOLD_GROUP, validate_sparse5_resume


ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "configs/lambda0/posttrain"
PRESET = RECIPES / "partymimic_pick_hold/sparse5_midtrain100k_lora_r32.train.json"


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
        self.eval_root = self.data / "pick_hold_480/meta/eval"
        self.eval_root.mkdir(parents=True)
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
assert Path(opts["--data-root"], "pick_hold_480/meta/eval").is_dir()
checkpoint = Path(opts["--model"])
assert checkpoint.is_dir()
summary = Path(opts["--output"], checkpoint.name, "summary.json")
print("resume" if summary.exists() else "save")
summary.write_text(json.dumps({"groups":{"val":{"count":24}}}))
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
assert Path(options["--data-root"], "pick_hold_480/meta/eval").is_dir()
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

    def test_recipe_preflight_and_normalization_guards(self):
        cfg = json.loads(PRESET.read_text())
        settings = cfg["training"]
        self.assertEqual((settings["iters"], settings["save_interval"]), (30000, 5000))
        self.assertEqual(settings["vlm_lora"]["rank"], 32)
        self.assertFalse(cfg["rtc"])
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text('{"training_contract":"lambda0_velocity_v1"}')
        (model / "training_config.json").write_text('{"release_stage":"midtrain"}')
        bundle = self.data / "pick_hold_480_bundle"
        train = list(range(1368))
        entry = {"normalization_group": PICK_HOLD_GROUP, "train": train, "validation": list(range(1368, 1440))}
        name = PICK_HOLD_DATASET
        stats = json.loads((RECIPES / "partymimic_t2/t2_v1_l9norm.stats.json").read_text())
        stats.update(dataset_name=name, normalization_group=PICK_HOLD_GROUP, calibration={
            "transform": "pooled", "pick_start_offset_from_walk_ticks": 20,
            "pick_representative_episodes": train[::3],
        })
        stats["training_episodes"][name] = train
        for split in ("train", "validation"):
            (bundle / split).mkdir(parents=True)
            (bundle / split / f"{name}.json").write_text(json.dumps({
                "normalization_path": f"../stats/{name}.json",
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
        self.assertTrue(resolved["training"]["pick_hold_checkpoint_eval"])
        self.assertEqual(resolved["training"]["gradient_accumulation_steps"], 4)
        for task in ("l9", "t2"):
            with self.assertRaisesRegex(ValueError, "only one"):
                check(f"--{task}-checkpoint-eval")
        with self.assertRaisesRegex(ValueError, "rtc=false"):
            check("--rtc")
        self.eval_root.rmdir()
        with self.assertRaisesRegex(FileNotFoundError, "prefixes"):
            check()
        self.assertFalse(check("--no-pick-hold-checkpoint-eval")["training"]["pick_hold_checkpoint_eval"])
        validate_sparse5_resume(manifest, self.ckpt)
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
