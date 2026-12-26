"""CPU-only config, process isolation, preflight and resume tests for the T2 hook."""

import io
import json
import logging
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from lambda0.training import l9_eval, runner


class T2CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pm = self.root / "PartyMimic"
        self.script = self.pm / "tools/eval/eval_t2_vla.py"
        self.script.parent.mkdir(parents=True)
        self.script.touch()
        self.manifest = self.pm / "manifests/huscale_t2_eval.json"
        self.manifest.parent.mkdir()
        self.manifest.write_text("{}")
        self.project = Path(__file__).resolve().parents[1]
        env = patch.dict(
            os.environ,
            T2_PARTYMIMIC_ROOT=os.path.relpath(self.pm),
            T2_PARTYMIMIC_PYTHON=sys.executable,
            T2_OPENLAMBDA_ROOT=str(self.project),
            T2_OPENLAMBDA_PYTHON=sys.executable,
            T2_EVAL_DEVICE="cuda:0",
            L9_PARTYMIMIC_ROOT=str(self.root / "unused"),
            L9_EVAL_DEVICE="wrong",
            CUDA_VISIBLE_DEVICES="",
            WORLD_SIZE="1",
            RANK="0",
            ACCELERATE_MIXED_PRECISION="bf16",
        )
        env.start()
        os.environ.pop("T2_MANIFEST", None)
        os.environ.pop("T2_RUNTIME_ROOT", None)
        self.addCleanup(env.stop)

    def test_standard_server_layout_without_launcher(self):
        ol = self.root / "lambda_sparse"
        (ol / "scripts").mkdir(parents=True)
        (ol / "scripts/sparse5_eval_worker.py").touch()
        pm = self.pm.rename(self.root / "partymimic_sparse")
        python = pm / ".venv/bin/python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        stale = str(self.root / "old-l9")
        with patch.dict(
            os.environ,
            clear=True,
            T2_OPENLAMBDA_ROOT=str(ol),
            L9_PARTYMIMIC_ROOT=stale,
            L9_PARTYMIMIC_PYTHON=stale,
            L9_RUNTIME_ROOT=stale,
        ):
            paths = l9_eval.evaluation_paths("t2")
            self.assertEqual(paths["partymimic_root"], pm)
            self.assertEqual(paths["partymimic_python"], python)
            self.assertEqual(paths["runtime_root"], pm)

    def test_explicit_asset_path_resolved_before_cwd_change(self):
        assets = self.root / "assets"
        assets.mkdir()
        with patch.dict(os.environ, T2_RUNTIME_ROOT=os.path.relpath(assets)):
            self.assertEqual(l9_eval.evaluation_paths("t2")["runtime_root"], assets)

    def test_sync_launch_and_resume(self):
        # A real subprocess confirms cwd, argument wiring, environment isolation,
        # and the same stable summary path when the checkpoint is resumed.
        self.script.write_text("""
import os, sys
from pathlib import Path
assert Path.cwd() == Path(os.environ['T2_PARTYMIMIC_ROOT'])
assert Path.cwd() == Path(os.environ['T2_RUNTIME_ROOT'])
assert not any(k in os.environ for k in ('WORLD_SIZE', 'RANK', 'ACCELERATE_MIXED_PRECISION'))
assert os.environ['T2_OPENLAMBDA_PYTHON'] == os.environ['L9_OPENLAMBDA_PYTHON'] == sys.executable
assert Path(os.environ['T2_MANIFEST']).is_absolute()
assert Path(os.environ['T2_MANIFEST']).name == 'custom.json'
options = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
assert options['--device'] == 'cuda:0'
assert options['--openlambda-root'] == os.environ['T2_OPENLAMBDA_ROOT']
checkpoint = Path(options['--model'])
assert checkpoint.is_dir() and checkpoint.name == 'ckpt-5000'
directory = Path(options['--output']) / checkpoint.name
summary = directory / 'summary.json'
print('resume' if summary.exists() else 'save')
summary.write_text('{}')
""")
        model = self.root / "out/ckpt-5000"
        model.mkdir(parents=True)
        custom = self.root / "custom.json"
        custom.write_text("{}")
        logger = Mock(spec=logging.Logger)
        acc = Mock(is_main_process=True, device=Mock(type="cpu"))
        with patch.dict(os.environ, T2_MANIFEST=os.path.relpath(custom)):
            for _ in range(2):
                l9_eval.evaluate_saved_checkpoint(
                    acc, model, model.parent, logger, task="t2"
                )
        logger.exception.assert_not_called()
        self.assertEqual(acc.wait_for_everyone.call_count, 4)
        log = model.parent / "vla_eval/ckpt-5000/runner.log"
        self.assertEqual(log.read_text().splitlines(), ["save", "resume"])
        self.assertEqual(os.environ["WORLD_SIZE"], "1")

    def test_check_only_and_cli_override(self):
        preset = (
            self.project
            / "configs/lambda0/posttrain/partymimic_t2/sparse5_midtrain100k_lora_r32.train.json"
        )
        cfg = json.loads(preset.read_text())
        self.assertIs(cfg["training"]["t2_checkpoint_eval"], True)
        self.assertFalse(cfg["training"].get("l9_checkpoint_eval", False))
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text(
            '{"training_contract":"lambda0_velocity_v1"}'
        )
        (model / "training_config.json").write_text('{"release_stage":"midtrain"}')
        bundle = self.root / "bundle"
        bundle.mkdir()
        (bundle / "manifest.json").write_text("{}")
        cfg.update(model="model", data="bundle", data_root="data", output="output")
        path = self.root / "recipe.json"
        path.write_text(json.dumps(cfg))

        def check(*args):
            with (
                patch("lambda0.data.bundle.verify_bundle"),
                redirect_stdout(io.StringIO()) as out,
            ):
                runner.main(["--config", str(path), "--check-only", *args])
            return json.loads(out.getvalue())

        resolved = check()
        self.assertTrue(resolved["training"]["t2_checkpoint_eval"])
        self.assertEqual(
            resolved["t2_checkpoint_eval_paths"]["manifest"], str(self.manifest)
        )
        self.assertEqual(resolved["training"]["gradient_accumulation_steps"], 4)
        with self.assertRaisesRegex(ValueError, "only one"):
            check("--l9-checkpoint-eval")
        cfg["training"].update(rtc_max_delay=18, rtc_delay_schedule="sparse5_banded")
        path.write_text(json.dumps(cfg))
        rtc = check("--rtc")["training"]
        self.assertTrue(rtc["t2_checkpoint_eval"])
        self.assertEqual(rtc["rtc_max_delay"], 18)
        self.assertEqual(rtc["rtc_no_prefix_probability"], 0.2)
        self.manifest.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "huscale_t2_eval.json"):
            check()
        self.assertFalse(
            check("--no-t2-checkpoint-eval")["training"]["t2_checkpoint_eval"]
        )
        cfg["training"]["t2_checkpoint_eval"] = "false"
        path.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "t2_checkpoint_eval"):
            check()
