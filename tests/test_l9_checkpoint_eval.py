"""Tests for the synchronous, rank-zero-only checkpoint eval hook. No model training."""

import json
import logging
import os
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
