"""CPU tests for the opt-in Sparse5 RTC schedule and paired holdout metrics."""

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from lambda0.models.flow_matching import sample_flow_conditions
from lambda0.training import engine, runner

from tests.test_sparse5_action_graph import TinyPolicy, observation

RTC = {
    "rtc_delay_schedule": "sparse5_banded",
    "rtc_max_delay": 18,
    "rtc_no_prefix_probability": 0.2,
}


def banded(valid, seed=297, maximum=18):
    return sample_flow_conditions(
        valid[..., None],
        maximum,
        0.2,
        torch.Generator().manual_seed(seed),
        delay_schedule="sparse5_banded",
    )[1]


class Sparse5DelayTests(unittest.TestCase):
    def test_distribution(self):
        valid = torch.ones((200_000, 50), dtype=torch.bool)
        lengths = banded(valid).sum(1)
        probs = torch.bincount(lengths, minlength=19) / len(lengths)
        expected = [0.20] + [0.20 / 8] * 8 + [0.40 / 4] * 4 + [0.20 / 6] * 6
        torch.testing.assert_close(probs, torch.tensor(expected), rtol=0, atol=0.003)
        self.assertAlmostEqual(lengths.float().mean().item(), 8.2, delta=0.05)

    def test_short_chunks_have_a_supervised_tail(self):
        sizes = torch.tensor([1, 5, 10, 11, 15, 50]).repeat(10_000)
        valid = torch.arange(50)[None, :] < sizes[:, None]
        prefix = banded(valid)
        lengths = prefix.sum(1)
        self.assertTrue(torch.equal(prefix, (torch.arange(50) < lengths[:, None])))
        self.assertTrue((lengths < sizes).all())
        self.assertTrue((valid & ~prefix).any(1).all())
        # No clamping mass on the last possible prefix. A five-tick sample
        # has five equiprobable choices (cold and four positive lengths).
        probs = torch.bincount(lengths[sizes == 5]) / 10_000
        torch.testing.assert_close(probs, torch.full((5,), 0.2), rtol=0, atol=0.015)
        # Truncate the distribution per row independently of other rows.
        capped = valid & (torch.arange(50) < 13)
        self.assertTrue(torch.equal(banded(capped), banded(valid, maximum=12)))
        valid[0, 2] = True
        with self.assertRaisesRegex(ValueError, "right-padded"):
            banded(valid)

    def test_no_rtc_and_legacy_uniform_match_previous_rng(self):
        valid = torch.arange(50) < torch.tensor([1, 5, 40, 50] * 8)[:, None]
        for maximum in (0, 8):

            def rng():
                return torch.Generator().manual_seed(95)

            actual_time, mask = sample_flow_conditions(
                valid[..., None], maximum, generator=rng()
            )
            stream = rng()
            expected_time = (
                torch.rand(len(valid), generator=stream).pow(2 / 3) * 0.999 + 0.001
            )
            high = (valid.sum(1) - 1).clamp(max=maximum)
            delay = (torch.rand(len(valid), generator=stream) * high).long() + 1
            delay[(torch.rand(len(valid), generator=stream) < 0.5) | (high == 0)] = 0
            self.assertTrue(torch.equal(actual_time, expected_time))
            self.assertTrue(torch.equal(mask, torch.arange(50) < delay[:, None]))

    def test_config_guards(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "configs/lambda0/posttrain/partymimic_l9"
        )
        settings = (
            json.loads(
                (path / "sparse5_midtrain100k_lora_r32_p1a.train.json").read_text()
            )["training"]
            | RTC
        )
        runner.validate_settings(settings)
        for change in (
            {"rtc_max_delay": 19},
            {"rtc_max_delay": True},
            {"rtc_no_prefix_probability": -0.1},
            {"rtc_no_prefix_probability": True},
            {"rtc_delay_schedule": "unknown"},
            {"sparse5_regrasp_entry_share": 0.2},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                runner.validate_settings(settings | change)


class RtcPolicy(TinyPolicy):
    def forward_vlm(self, **kwargs):
        return super().forward_vlm(**kwargs) | {
            "auxiliary_features": None,
            "auxiliary_mask": None,
        }


class Sparse5TrainingTests(unittest.TestCase):
    def setUp(self):
        self.policy = RtcPolicy()
        self.inputs = observation(self.policy, "cpu")
        self.action = torch.randn(1, 50, self.policy.max_action_dim)
        self.valid = torch.zeros_like(self.action, dtype=torch.bool)
        self.valid[:, :35, :53] = True

    def test_backward_clean_prefix_and_masked_loss(self):
        policy = self.policy.train()
        encode, decode = policy.action_space.encode, policy.action_space.decode
        predictions = []

        def retain(*args):
            pred = decode(*args)
            pred.retain_grad()
            predictions.append(pred)
            return pred

        with (
            patch.object(policy.action_space, "encode", wraps=encode) as capture,
            patch.object(policy.action_space, "decode", side_effect=retain),
        ):
            result = policy(
                **self.inputs,
                action=self.action,
                action_valid_mask=self.valid,
                noise_seed=43,
                action_expert_noise_samples=4,
                **RTC,
            )
            result["loss"].backward()
        noisy, _, times = capture.call_args.args[:3]
        prefix = times == 0
        self.assertGreater(len(prefix.sum(1).unique()), 1)
        self.assertTrue((prefix.sum(1) <= 18).all())
        self.assertTrue(
            torch.equal(
                noisy[:, :, :53][prefix],
                self.action.expand(4, -1, -1)[:, :, :53][prefix],
            )
        )
        grad = predictions[0].grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue(torch.equal(grad.abs().sum(2) > 0, self.valid.any(2) & ~prefix))

    def test_paired_validation_same_noise_short_suffix_and_one_prefill(self):
        policy = self.policy.train()
        lengths = engine.rtc_validation_prefixes("sparse5_banded", 18)
        self.assertEqual(lengths, (10, 12))
        self.assertEqual(engine.rtc_validation_prefixes("sparse5_banded", 11), (10,))
        self.assertEqual(engine.rtc_validation_prefixes("uniform", 18), ())
        prefixes = {"rtc_prefixes": lengths}
        device = torch.device("cpu")
        acc = Mock(
            device=device,
            process_index=0,
            autocast=nullcontext,
            unwrap_model=lambda m: m,
            reduce=lambda x, **kwargs: x,
        )
        fake_loader = Mock()
        batch = {"dataset_name": ["tiny"]}
        loader = type("Loader", (list,), {"dataset": fake_loader})([batch])
        inputs = self.inputs | {"action": self.action, "action_valid_mask": self.valid}
        with (
            patch.object(engine, "prepare_inputs", return_value=inputs),
            patch("lambda0.evaluation.metrics.accumulate_original_scale_errors"),
            patch.object(policy, "forward_vlm", wraps=policy.forward_vlm) as prefill,
        ):
            logs = engine.run_validation(
                acc,
                policy,
                None,
                {"holdout": loader},
                global_step=1,
                noise_samples=1,
                seed=92,
                max_batches=0,
                action_chunk_mse=True,
                action_chunk_samples=1,
                action_chunk_steps=2,
                **prefixes,
            )
            self.assertEqual(
                prefill.call_count, 2
            )  # One FM pass and one shared generation pass.
        self.assertTrue(policy.training)
        self.assertIn("validation/holdout/action_chunk_mse", logs)
        self.assertFalse(any("/rtc_p17/" in key for key in logs))
        self.assertTrue(
            engine.required_validation_metrics(["holdout"], True, lengths)
            <= logs.keys()
        )

        def predict(p):
            return policy.generate_actions(
                **self.inputs,
                steps=2,
                action_prefix=self.action[:, :p] if p else None,
                generator=torch.Generator().manual_seed(500_000_000_092),
            )

        cold = predict(0)
        for p in lengths:
            key = f"validation/holdout/rtc_p{p}/"
            self.assertEqual(logs[key + "suffix_elements"], 53 * (35 - p))
            for name, pred in [
                ("action_chunk_mse", predict(p)),
                ("cold_suffix_mse", cold),
            ]:
                diff = pred[:, p:35] - self.action[:, p:35, :53]
                self.assertAlmostEqual(
                    logs[key + name], diff.square().double().mean().item()
                )

    def test_publication_and_resume_contract(self):
        self.policy.save_pretrained = Mock()
        engine._publish_policy(self.policy, Path("unused"), SimpleNamespace(**RTC))
        self.assertEqual(self.policy.config.rtc_training_max_delay, 18)
        self.assertEqual(self.policy.config.rtc_delay_schedule, "sparse5_banded")
        state = dict(
            training_contract="lambda0_velocity_v1",
            num_actions=50,
            use_proprio=True,
            state_conditioning_mode="discrete_vlm",
            state_discrete_bins=256,
            ema_decay=0.0,
            ema_update_interval=1,
            action_expert_noise_samples=4,
            world_size=1,
            gradient_accumulation_steps=4,
            global_step=100,
            **RTC,
        )
        args = SimpleNamespace(
            **state, prediction_type="velocity", allow_world_size_change=False
        )
        acc = Mock(num_processes=1)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            (checkpoint / "state.json").write_text(json.dumps(state))
            self.assertEqual(
                engine.load_training_checkpoint(acc, checkpoint, args), 100
            )
            args.rtc_delay_schedule = "uniform"
            with self.assertRaisesRegex(ValueError, "rtc_delay_schedule"):
                engine.load_training_checkpoint(acc, checkpoint, args)


if __name__ == "__main__":
    unittest.main()
