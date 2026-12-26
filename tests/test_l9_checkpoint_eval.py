"""Tests for the synchronous, rank-zero-only checkpoint eval hook. No model training."""

import json
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from lambda0.training import l9_eval
from lambda0.training.runner import validate_settings


class L9HookTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "output"
        self.checkpoint = self.output / "ckpt-10000"
        self.checkpoint.mkdir(parents=True)
        self.acc = Mock(is_main_process=True, device=Mock(type="cpu"))
        self.log = Mock(spec=logging.Logger)

    def test_opt_in_boolean(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "configs/lambda0/posttrain/partymimic_l9"
            / "sparse5_midtrain100k_freezevlm_p1a.train.json"
        )
        settings = json.loads(path.read_text())["training"]
        self.assertIs(settings["l9_checkpoint_eval"], True)
        with self.assertRaisesRegex(ValueError, "l9_checkpoint_eval"):
            validate_settings(dict(settings, l9_checkpoint_eval="false"))

    def test_rtc_recipe_retains_l9_data_and_uses_conservative_action_schedule(self):
        root = Path(__file__).resolve().parents[1] / "configs/lambda0/posttrain/partymimic_l9"
        stem = "sparse5_midtrain100k_lora_r32_p1a"
        previous = json.loads((root / f"{stem}.train.json").read_text())
        current = json.loads((root / f"{stem}_rtc18.train.json").read_text())
        self.assertNotEqual(previous.pop("output"), current.pop("output"))
        self.assertFalse(previous.pop("rtc"))
        self.assertTrue(current.pop("rtc"))
        self.assertEqual(current["training"].pop("rtc_max_delay"), 18)
        self.assertEqual(current["training"].pop("rtc_delay_schedule"), "sparse5_banded")
        self.assertEqual(current["training"].pop("rtc_no_prefix_probability"), 0.2)
        training = current["training"]
        self.assertEqual(training["validation_interval"], 1000)
        self.assertEqual(training["iters"], 30_000)
        self.assertTrue(training["l9_checkpoint_eval"])
        self.assertAlmostEqual(training["learning_rate"] * training["vlm_lora"]["lr_coef"], 3e-5)
        self.assertAlmostEqual(training["learning_rate"] * training["vlm_lr_coef"], 1e-5)
        previous["training"].update(
            learning_rate=5e-5, vlm_lr_coef=0.2, warmup_steps=500,
            new_module_warmup_steps=500, save_interval=10_000,
        )
        previous["training"]["vlm_lora"]["lr_coef"] = 0.6
        self.assertEqual(current, previous)

    def test_hook_selects_rtc_for_trained_checkpoints_only(self):
        output = self.root / "eval"
        (output / self.checkpoint.name).mkdir(parents=True)
        script = self.root / "print_args.py"
        script.write_text(
            "import os, sys, json\n"
            "print(json.dumps([sys.argv[1:], os.environ.get('L9_ACTION_BACKEND')]))\n"
        )
        paths = {"openlambda_root": self.root, "partymimic_root": self.root,
                     "partymimic_python": Path(sys.executable), "script": script}
        for maximum, override, expected in (
            (0, {}, None), (18, {}, "rtc_sync"),
            (18, {"L9_EVAL_PROTOCOL": "rtc_async", "L9_ACTION_BACKEND": "eager"}, "rtc_async"),
        ):
            (self.checkpoint / "state.json").write_text(json.dumps({"rtc_max_delay": maximum}))
            with patch.dict(os.environ, override, clear=True), patch.object(
                l9_eval, "evaluation_paths", return_value=paths
            ):
                l9_eval._launch(self.checkpoint, output, "cuda:0")
            line = (output / self.checkpoint.name / "runner.log").read_text().splitlines()[-1]
            command, backend = json.loads(line)
            if expected:
                self.assertEqual(command[-2:], ["--protocol", expected])
                self.assertEqual(backend, override.get("L9_ACTION_BACKEND", "combined"))
            else:
                self.assertNotIn("--protocol", command)
                self.assertIsNone(backend)

    def test_round1_uses_repo_json_without_cli_hyperparameters(self):
        project = Path(__file__).resolve().parents[1]
        relative = Path("configs/lambda0/posttrain/partymimic_l9")
        cfg = relative / "sparse5_lora32_recovery_round1.train.json"
        experiment = json.loads((project / cfg).read_text())
        previous = json.loads(
            (project / relative / "sparse5_midtrain100k_lora_r32_p1a.train.json").read_text()
        )
        self.assertEqual(experiment["model"], previous["output"] + "/ckpt-30000")
        self.assertIs(experiment["training"]["l9_checkpoint_eval"], True)

        # Only the path/seed helper runs real Python. Capture the launch arguments
        # in a temporary checkout with no model, training data or virtualenv.
        script = Path("scripts/l9_round1/run.sh")
        for path in (script, cfg):
            (self.root / path).parent.mkdir(parents=True)
            (self.root / path).write_bytes((project / path).read_bytes())
        probe = self.root / "python"
        probe.write_text(
            '#!/bin/bash\nif [[ "$1" == - ]]; then exec "$TEST_PYTHON" "$@"; fi\n'
            'printf "%s\\n" "$PYTHONHASHSEED" "$@"\n'
        )
        probe.chmod(0o755)
        env = dict(
            os.environ,
            L9_OPENLAMBDA_PYTHON=str(probe),
            TEST_PYTHON=sys.executable,
            STEPS="1234",
            BATCH_SIZE="7",
        )
        expected = [str(experiment["seed"]), "-m", "lambda0", "train", "--config", str(cfg)]
        for action, extra in (("train", []), ("resume", ["--resume", "auto"])):
            arguments = subprocess.check_output(
                ["bash", str(self.root / script), action], text=True, env=env
            )
            self.assertEqual(arguments.splitlines(), expected + extra)

    def test_sync_and_environment(self):
        # Use a tiny real subprocess to exercise process isolation and wait semantics.
        pm = self.root / "PartyMimic"
        (pm / "tools/eval").mkdir(parents=True)
        (pm / "tools/eval/eval_l9_checkpoint.py").write_text("""
import os, sys
from pathlib import Path
assert "RANK" not in os.environ and "WORLD_SIZE" not in os.environ
assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"
assert os.environ["L9_OPENLAMBDA_PYTHON"] == sys.executable
assert Path(os.environ["L9_RUNTIME_ROOT"]) == Path(os.environ["L9_OPENLAMBDA_ROOT"]) / "assets"
assert sys.argv[sys.argv.index("--device") + 1] == "cuda:0"
model = Path(sys.argv[sys.argv.index("--model") + 1])
out = Path(sys.argv[sys.argv.index("--output") + 1])
assert model.is_dir() and model.name == "ckpt-10000"
(out / model.name / "summary.json").write_text("{}")
""")
        with patch.dict(
            os.environ,
            L9_PARTYMIMIC_ROOT=str(pm),
            L9_PARTYMIMIC_PYTHON=sys.executable,
            L9_OPENLAMBDA_ROOT=str(Path(__file__).resolve().parents[1]),
            L9_RUNTIME_ROOT=os.path.relpath(Path(__file__).resolve().parents[1] / "assets"),
            RANK="0",
            WORLD_SIZE="4",
            CUDA_VISIBLE_DEVICES="7",
            L9_EVAL_DEVICE="cuda:0",
        ):
            l9_eval.evaluate_saved_checkpoint(self.acc, self.checkpoint, self.output, self.log)
            self.assertEqual(os.environ["WORLD_SIZE"], "4")
        self.log.exception.assert_not_called()
        self.assertTrue((self.output / "vla_eval/ckpt-10000/summary.json").is_file())
        self.assertEqual(self.acc.wait_for_everyone.call_count, 2)

    def test_non_main_waits_without_launching(self):
        self.acc.is_main_process = False
        with patch.object(l9_eval, "_launch") as launch:
            l9_eval.evaluate_saved_checkpoint(self.acc, self.checkpoint, self.output, self.log)
            launch.assert_not_called()
        self.assertEqual(self.acc.wait_for_everyone.call_count, 2)

    def test_failures_are_logged_and_release_training(self):
        with patch.object(l9_eval, "_launch", side_effect=FileNotFoundError("missing assets")):
            l9_eval.evaluate_saved_checkpoint(self.acc, self.checkpoint, self.output, self.log)
        self.assertEqual(self.acc.wait_for_everyone.call_count, 2)
        self.log.exception.assert_called_once()
        self.assertIn("INCOMPLETE ckpt-10000", (self.output / "vla_eval/eval.log").read_text())
        self.assertFalse((self.output / "vla_eval/ckpt-10000/summary.json").exists())
