"""CPU tests of adapter scope, gradients, optimizer, dense export and resume guards."""

import copy
import json
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch import nn

from lambda0.models.modeling_lambda0 import Lambda0
from lambda0.training.engine import (
    _publish_policy,
    build_optimizer,
    load_training_checkpoint,
    promote_trainable_parameters_to_fp32,
    update_group_lrs,
)
from lambda0.training.lora import (
    LoRALinear,
    check_adapter_gradients,
    install_vlm_lora,
    merged_state_dict,
)
from lambda0.training.runner import validate_settings


ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "configs/lambda0/posttrain/partymimic_l9/sparse5_midtrain100k_lora_p1a.train.json"


class TinyPolicy(Lambda0):
    # Exercise Lambda0's mode transitions without loading a pretrained VLM.
    def __init__(self):
        nn.Module.__init__(self)
        self._vlm_frozen = False
        self._lora_merger = None
        self.vlm = nn.Module()
        self.vlm.visual = nn.Module()
        self.vlm.visual.trunk = nn.Linear(4, 4)
        self.vlm.visual.merger = nn.Sequential(nn.Linear(4, 5), nn.Linear(5, 4))
        self.vlm.language_model = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8))
        self.vlm.language_model.add_module("unfamiliar_name", nn.Linear(8, 4, bias=False))
        self.action_expert = nn.Linear(4, 3)

    def forward(self, x):
        features = self.vlm.visual.merger(self.vlm.visual.trunk(x))
        return self.action_expert(self.vlm.language_model(features))


class LoRATests(unittest.TestCase):
    def setUp(self):
        self.recipe = json.loads(PRESET.read_text())
        self.settings = self.recipe["training"]
        self.cfg = dict(self.settings["vlm_lora"], expected_language_linears=2, rank=2, alpha=4)

    def test_recipe(self):
        validate_settings(self.settings)
        self.assertEqual(self.recipe["batch_size"] * self.recipe["gradient_accumulation_steps"], 32)
        self.assertEqual(self.settings["iters"], 30000)
        self.assertFalse(self.settings["freeze_vlm"] or self.settings["spatial_image_aug"])
        self.assertEqual(self.settings["trainable_action_space_ids"], [6])
        self.assertEqual(self.settings["vlm_lora"]["expected_language_linears"], 186)
        self.assertEqual(self.settings["vlm_lora"]["rank"], 16)
        self.assertEqual(self.settings["vlm_lora"]["alpha"], 32)
        self.assertEqual(self.settings["vlm_lora"]["merger"], "full")
        self.assertTrue(self.settings["l9_checkpoint_eval"])
        self.assertFalse(self.settings["cudnn_benchmark"])
        with self.assertRaises(ValueError):
            validate_settings(dict(self.settings, cudnn_benchmark=1))
        r32 = json.loads(PRESET.with_name("sparse5_midtrain100k_lora_r32_p1a.train.json").read_text())
        paired = copy.deepcopy(self.recipe)
        paired["training"]["vlm_lora"].update(rank=32, alpha=64, lr_coef=0.3)
        paired["training"]["fp32_trainable_params"] = True
        paired["batch_size"] = 8
        paired.pop("gradient_accumulation_steps")
        paired["output"] = paired["output"].replace("lora_r16", "lora_r32_fp32")
        self.assertEqual(paired, r32)
        self.assertNotEqual(self.recipe["output"], r32["output"])
        with self.assertRaises(ValueError):
            validate_settings(dict(self.settings, freeze_vlm=True))
        for key, value in (("rank", True), ("rank", 0), ("alpha", float("nan")), ("typo", 1),
                           ("merger", "typo"), ("lr_coef", 0), ("dropout", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_settings(dict(self.settings, vlm_lora={**self.cfg, key: value}))

    def test_fp32_recipes(self):
        for filename, peak, warmup, merger in (
            ("sparse5_midtrain100k_lora_r32_p1a.train.json", 1e-4, 500, "full"),
            ("sparse5_lora32_recovery_round1.train.json", 3e-5, 200, "frozen"),
        ):
            with self.subTest(filename=filename):
                recipe = json.loads(PRESET.with_name(filename).read_text())
                cfg = recipe["training"]
                validate_settings(cfg)
                self.assertEqual((recipe["batch_size"], recipe["global_batch_size"]), (8, 32))
                self.assertNotIn("gradient_accumulation_steps", recipe)
                self.assertIs(cfg["fp32_trainable_params"], True)
                self.assertEqual(cfg["mixed_precision"], "bf16")
                self.assertEqual(cfg["vlm_lora"]["merger"], merger)
                self.assertFalse(cfg.get("sparse5_block_weights", False))
                with self.assertRaisesRegex(ValueError, "fp32_trainable_params"):
                    validate_settings(dict(cfg, fp32_trainable_params="false"))
                model = TinyPolicy()
                install_vlm_lora(model, dict(self.cfg, merger=merger))
                args = SimpleNamespace(**dict(cfg, freeze_steps=0, use_cosine_decay=True, fused_optimizer=False))
                opt = build_optimizer(model, args)
                update_group_lrs(opt, warmup - 1, args)
                groups = {g["name"]: g for g in opt.param_groups}
                self.assertAlmostEqual(groups["lora"]["lr"], 0.3 * peak, places=12)
                update_group_lrs(opt, args.new_module_warmup_steps - 1, args)
                self.assertAlmostEqual(groups["action_expert"]["lr"], peak, places=12)

    def test_fp32_masters_preserve_small_updates_and_dense_export(self):
        for merger in ("full", "frozen"):
            with self.subTest(merger=merger):
                model = TinyPolicy().bfloat16()
                dense = copy.deepcopy(model)
                cfg = dict(self.cfg, merger=merger)
                install_vlm_lora(model, cfg)
                model.action_expert.weight.detach().fill_(0.02)
                trainable = [p for p in model.parameters() if p.requires_grad]
                expected = sum(p.numel() for p in trainable if p.dtype == torch.bfloat16)
                self.assertEqual(promote_trainable_parameters_to_fp32(model), expected)
                self.assertEqual(promote_trainable_parameters_to_fp32(model), 0)
                for p in model.parameters():
                    self.assertEqual(p.dtype, torch.float32 if p.requires_grad else torch.bfloat16)
                self.assertEqual(next(model.vlm.visual.merger.parameters()).requires_grad, merger == "full")
                param = model.action_expert.weight
                before = param.detach().clone()
                opt = torch.optim.AdamW(trainable, lr=1.5e-5)
                param.grad = torch.ones_like(param)
                opt.step()
                self.assertTrue(torch.all(before > param))
                self.assertTrue(torch.equal(before.bfloat16(), param.bfloat16()))
                for key in ("exp_avg", "exp_avg_sq"):
                    self.assertEqual(opt.state[param][key].dtype, torch.float32)
                # A succession of sub-ULP updates must eventually reach the published policy.
                for _ in range(9):
                    opt.step()
                self.assertTrue(torch.all(param.bfloat16() < before.bfloat16()))
                raw = copy.deepcopy(model.state_dict())
                model.save_pretrained = Mock()
                _publish_policy(model, Path("unused"), SimpleNamespace(vlm_lora=cfg, fp32_trainable_params=True))
                published = model.save_pretrained.call_args.kwargs["state_dict"]
                dense.load_state_dict(published, strict=True)
                self.assertTrue(all(t.dtype == torch.bfloat16 for t in published.values()))
                self.assertTrue(torch.equal(published["action_expert.weight"], param.bfloat16()))
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value, raw[name], rtol=0, atol=0)

    def test_coverage_guards(self):
        m = TinyPolicy()
        with self.assertRaisesRegex(ValueError, "expected"):
            install_vlm_lora(m, self.settings["vlm_lora"])
        self.assertTrue(all(p.requires_grad for p in m.parameters()))
        install_vlm_lora(m, self.cfg)
        with self.assertRaisesRegex(ValueError, "already"):
            install_vlm_lora(m, self.cfg)
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            check_adapter_gradients(m, logging.getLogger(__name__))

    def test_targets_gradients_and_export(self):
        torch.manual_seed(297)
        for mode in ("full", "lora", "frozen"):
            with self.subTest(merger=mode):
                m = TinyPolicy()
                dense = copy.deepcopy(m)
                x = torch.randn(5, 4)
                initial = m(x).detach()
                rng = torch.get_rng_state()
                info = install_vlm_lora(m, dict(self.cfg, merger=mode))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertTrue(torch.equal(m(x), initial))
                self.assertEqual(len(info["targets"]), 4 if mode == "lora" else 2)
                self.assertIn("vlm.language_model.unfamiliar_name", info["targets"])
                self.assertEqual(info["trainable_parameters"], sum(
                    p.numel() for p in m.parameters() if p.requires_grad))
                m.eval()
                self.assertFalse(any(module.training for module in m.modules()))
                m.train()
                self.assertFalse(m.vlm.visual.trunk.training)
                self.assertEqual(m.vlm.visual.merger.training, mode != "frozen")
                self.assertTrue(m.vlm.language_model.training)
                m(x).square().sum().backward()
                check_adapter_gradients(m, logging.getLogger(__name__))
                for name, p in m.named_parameters():
                    active = (".lora_" in name or name.startswith("action_expert.")
                              or (mode == "full" and name.startswith("vlm.visual.merger.")))
                    self.assertEqual(p.requires_grad, active, name)
                    self.assertEqual(p.grad is not None, active, name)
                for layer in m.modules():
                    if isinstance(layer, LoRALinear):
                        self.assertEqual(layer.lora_a.weight.grad.norm(), 0)
                        self.assertGreater(layer.lora_b.weight.grad.norm(), 0)
                torch.optim.SGD(m.parameters(), lr=0.01).step()
                m.eval()
                raw = copy.deepcopy(m.state_dict())
                dense.load_state_dict(merged_state_dict(m), strict=True)
                torch.testing.assert_close(m(x), dense(x), rtol=1e-5, atol=1e-6)
                self.assertTrue(all(torch.equal(p, raw[k]) for k, p in m.state_dict().items()))
                resumed = TinyPolicy()
                install_vlm_lora(resumed, dict(self.cfg, merger=mode))
                resumed.load_state_dict(raw, strict=True)
                self.assertTrue(torch.equal(m(x), resumed.eval()(x)))

    def test_optimizer(self):
        m = TinyPolicy()
        info = install_vlm_lora(m, self.cfg)
        args = SimpleNamespace(**dict(self.settings, freeze_steps=0, use_cosine_decay=True,
                                      fused_optimizer=False, vlm_lora=self.cfg))
        optimizer = build_optimizer(m, args)
        groups = {g["name"]: g for g in optimizer.param_groups}
        self.assertEqual(sum(p.numel() for p in groups["lora"]["params"]), info["adapter_parameters"])
        self.assertEqual(set(groups["vlm"]["params"]), set(m.vlm.visual.merger.parameters()))
        self.assertEqual({p for g in groups.values() for p in g["params"]},
                         {p for p in m.parameters() if p.requires_grad})
        update_group_lrs(optimizer, 499, args)
        self.assertAlmostEqual(groups["lora"]["lr"], 1e-4)
        self.assertAlmostEqual(groups["vlm"]["lr"], 1e-5)
        update_group_lrs(optimizer, args.iters - 1, args)
        self.assertAlmostEqual(groups["lora"]["lr"], 1e-6)
        self.assertAlmostEqual(groups["vlm"]["lr"], 1e-7)

    def test_bf16_validation_uses_export_arithmetic(self):
        torch.manual_seed(123)
        model = TinyPolicy().bfloat16()
        dense = copy.deepcopy(model)
        install_vlm_lora(model, self.cfg)
        x = torch.randn(10, 4, dtype=torch.bfloat16)
        with torch.no_grad():
            for layer in model.modules():
                if isinstance(layer, LoRALinear):
                    layer.lora_b.weight.normal_(std=0.1)
            dense.load_state_dict(merged_state_dict(model))
            self.assertTrue(torch.equal(model.eval()(x), dense.eval()(x)))
        model.train()(x).float().sum().backward()
        check_adapter_gradients(model, logging.getLogger(__name__))

    def test_resume_rejects_changed_scale_even_with_matching_shapes(self):
        state = dict(training_contract="lambda0_velocity_v1", num_actions=50, use_proprio=True,
                     state_conditioning_mode="discrete_vlm", state_discrete_bins=256,
                     ema_decay=0.0, ema_update_interval=1, action_expert_noise_samples=4,
                     world_size=1, gradient_accumulation_steps=8, global_step=17)
        args = SimpleNamespace(**state, prediction_type="velocity", allow_world_size_change=True,
                               vlm_lora=self.cfg)
        accelerator = Mock(num_processes=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "state.json").write_text(json.dumps(state))
            (root / "training_config.json").write_text(json.dumps({"vlm_lora": self.cfg}))
            self.assertEqual(load_training_checkpoint(accelerator, root, args), 17)
            args.fp32_trainable_params = True
            with self.assertRaisesRegex(ValueError, "fp32_trainable_params"):
                load_training_checkpoint(accelerator, root, args)
            args.fp32_trainable_params = False
            for changed in (dict(self.cfg, alpha=8), None):
                args.vlm_lora = changed
                with self.assertRaisesRegex(ValueError, "vlm_lora"):
                    load_training_checkpoint(accelerator, root, args)
            accelerator.load_state.assert_called_once()
