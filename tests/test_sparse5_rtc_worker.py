"""Sparse5 RTC wire, training guard, and one-graph sampling invariants."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from lambda0.inference.sparse5_graph import Sparse5ActionGraph, _sample
from lambda0.models.heterogeneous_action_space import timestep_embedding

from scripts import sparse5_eval_worker as worker
from tests.test_sparse5_action_graph import TinyPolicy, observation
from tests.test_sparse5_eval_batch import NoiseOnly


class RtcProtocolTests(unittest.TestCase):
    def setUp(self):
        # Deliberately unaligned RGB size to check the prefix byte offset.
        self.header = {
            "cmd": "predict",
            "height": 3,
            "width": 5,
            "proprio46": [0] * 46,
            "instruction": "L9",
        }
        self.rgb = bytes(3 * 5 * 3)
        self.rows = np.random.default_rng(1).normal(size=(18, 53)).astype("<f4")
        self.policy = worker._MockPolicy(None)

    def request(self, header, payload):
        return worker._predict_packet(self.policy, self.header | header, payload, 10)[0]

    def test_single_cold_start_and_ragged_batch(self):
        base = self.request({}, self.rgb)
        np.testing.assert_array_equal(self.request({"prefix_len": 0}, self.rgb), base)
        single = self.request({"prefix_len": 18}, self.rgb + self.rows.tobytes())
        np.testing.assert_array_equal(single[:18], self.rows)
        np.testing.assert_array_equal(single[18:], base[18:])
        batch = self.request(
            {
                "cmd": "predict_batch",
                "proprio46": [[0] * 46] * 3,
                "seeds": [1, 2, 3],
                "prefix_lengths": [7, 0, 11],
            },
            self.rgb * 3 + self.rows.tobytes(),
        )
        for i, prefix in enumerate((self.rows[:7], self.rows[:0], self.rows[7:])):
            np.testing.assert_array_equal(batch[i, : len(prefix)], prefix)
            np.testing.assert_array_equal(batch[i, len(prefix) :], base[len(prefix) :])

    def test_protocol_rejects_malformed_or_untrained_inputs(self):
        self.policy.rtc_training_max_delay = 17
        full = self.rgb + self.rows.tobytes()
        for header, data in (
            ({"prefix_len": 18}, full),
            ({"prefix_len": 7}, full),
            ({"prefix_len": 18.0}, full),
            ({"prefix_len": True}, self.rgb),
            ({"prefix_len": -1}, self.rgb),
            ({"prefix_lengths": [0]}, self.rgb),
            ({"prefix_len": 1}, self.rgb + np.full(53, np.nan, "<f4").tobytes()),
            ({"prefix_len": 1}, self.rgb),
            ({}, full),
            (
                {
                    "cmd": "predict_batch",
                    "prefix_lengths": [],
                    "seeds": [1],
                    "proprio46": [[0] * 46],
                },
                self.rgb,
            ),
        ):
            with self.subTest(header), self.assertRaises(ValueError):
                self.request(header, data)
        self.policy.rtc_training_max_delay = 0
        with self.assertRaises(ValueError):
            self.request({"prefix_len": 1}, self.rgb + self.rows[:1].tobytes())
        self.assertEqual(self.request({}, self.rgb).shape, (50, 53))

    def test_training_cap_is_read_from_checkpoint_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "training_config.json"
            self.assertEqual(worker._rtc_config(root), (0, "uniform"))
            path.write_text(
                json.dumps(
                    {"rtc_max_delay": 18, "rtc_delay_schedule": "sparse5_banded"}
                )
            )
            self.assertEqual(worker._rtc_config(root), (18, "sparse5_banded"))
            for invalid in (50, True, -1, 10.2, "18"):
                path.write_text(json.dumps({"rtc_max_delay": invalid}))
                with self.assertRaises(ValueError):
                    worker._rtc_config(root)

    def test_legacy_and_standalone_ema_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            training = root / "training_config.json"
            model = root / "config.json"
            training.write_text('{"rtc_max_delay":0}')
            model.write_text('{"num_actions":50}')
            self.assertEqual(worker._rtc_config(root), (0, "uniform"))

            shared = {
                "rtc_delay_schedule": "sparse5_banded",
                "rtc_no_prefix_probability": 0.2,
            }
            training.write_text(json.dumps(dict(rtc_max_delay=18, **shared)))
            cfg = dict(rtc_training_max_delay=18, **shared)
            model.write_text(json.dumps(cfg))
            self.assertEqual(worker._rtc_config(root), (18, "sparse5_banded"))
            ema = root / "ema"
            ema.mkdir()
            (ema / "config.json").write_text(json.dumps(cfg))
            self.assertEqual(worker._rtc_config(ema), (18, "sparse5_banded"))
            for disagreement in (
                {"rtc_training_max_delay": 0},
                {"rtc_delay_schedule": "uniform"},
                {"rtc_no_prefix_probability": 0.5},
            ):
                model.write_text(json.dumps(cfg | disagreement))
                with (
                    self.subTest(disagreement),
                    self.assertRaisesRegex(ValueError, "metadata mismatch"),
                ):
                    worker._rtc_config(root)

            training.unlink()
            model.write_text(json.dumps(cfg))
            self.assertEqual(worker._rtc_config(root), (18, "sparse5_banded"))
            for invalid in (
                {"rtc_training_max_delay": 19},
                {"rtc_delay_schedule": "invalid"},
                {"rtc_no_prefix_probability": True},
                {"rtc_training_max_delay": False},
            ):
                model.write_text(json.dumps(cfg | invalid))
                with self.subTest(invalid), self.assertRaises(ValueError):
                    worker._rtc_config(root)

    def test_real_worker_normalizes_once_and_restores_exact_physical_rows(self):
        p = object.__new__(worker._Lambda0Sparse5Policy)
        p.device = torch.device("cpu")
        p.model = NoiseOnly()
        p.max_proprio_dim = p.model.max_proprio_dim
        p.action_space_id, p.embodiment_id = torch.tensor([6]), torch.tensor([1])
        p.image_mask = torch.ones(1, 1, dtype=torch.bool)
        p.state_mode, p.state_bins = "discrete_vlm", 256
        p.normalizer = SimpleNamespace(
            normalize_proprio=lambda a: a,
            normalize_action=lambda a: (a - 1) * 3,
            denormalize_action=lambda a: a / 3 + 1,
        )
        inputs = observation(p.model, "cpu")
        p.processor = SimpleNamespace(prepare_batch=lambda *args, **kwargs: inputs)
        self.policy = p
        base = self.request({}, self.rgb)
        with self.assertRaises(ValueError):
            p.predict(
                np.zeros((3, 5, 3), np.uint8),
                np.zeros(46),
                "L9",
                ode_steps=10,
                seed=0,
                action_prefix_phys=self.rows,
            )
        p.rtc_training_max_delay = 18
        np.testing.assert_array_equal(self.request({}, self.rgb), base)
        with patch.object(
            p.model, "generate_actions", wraps=p.model.generate_actions
        ) as generate:
            result = self.request({"prefix_len": 18}, self.rgb + self.rows.tobytes())
            args = generate.call_args.kwargs
            self.assertEqual(args["prefix_lengths"].tolist(), [18])
            normalized = args["action_prefix"].numpy()
            self.assertEqual(normalized.shape, (1, 50, 53))
            np.testing.assert_array_equal(normalized[0, :18], (self.rows - 1) * 3)
            self.assertFalse(normalized[0, 18:].any())
        np.testing.assert_array_equal(result[:18], self.rows)
        np.testing.assert_array_equal(result[18:], base[18:])


class RtcGraphTests(unittest.TestCase):
    @torch.no_grad()
    def test_dense_sampling_conditions_on_clean_prefix_at_time_zero(self):
        model = TinyPolicy().eval()
        args = observation(model, "cpu")
        hidden = model.forward_vlm(**args)
        noise = torch.randn(
            1, 50, model.max_action_dim, generator=torch.Generator().manual_seed(1)
        )
        times = torch.stack(
            [
                timestep_embedding(torch.full((50,), i / 10), 8)[None]
                for i in range(10, 0, -1)
            ]
        )
        zero = timestep_embedding(torch.zeros(50), 8)[None]
        prefix = torch.randn(1, 50, 53)
        for n in (0, 1, 10, 12, 18, 5):
            lengths = torch.tensor([n])
            expected = model.generate_actions(
                **args,
                steps=10,
                generator=torch.Generator().manual_seed(1),
                action_prefix=prefix,
                prefix_lengths=lengths,
            )
            for cached in (False, True):
                actual = _sample(
                    model,
                    hidden["vlm_hidden_states"],
                    args["attention_mask"],
                    args["proprio"][:, :46],
                    noise[..., :53],
                    times,
                    rtc=(prefix, lengths, zero),
                    cache_kv=cached,
                )
                torch.testing.assert_close(actual[:, :n], prefix[:, :n], rtol=0, atol=0)
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=1e-5 if cached else 0,
                    atol=1e-6 if cached else 0,
                )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.no_grad()
    def test_graph_has_one_signature_across_prefix_lengths(self):
        model = TinyPolicy().eval().cuda()
        graph = Sparse5ActionGraph(model)
        args = observation(model, "cuda")
        captured = None
        for n in (0, 10, 18, 5, 0):
            args.update(
                action_prefix=torch.randn((1, 50, 53), device="cuda"),
                prefix_lengths=torch.tensor([n], device="cuda"),
            )
            self.assertTrue(graph.accepts(args, 10))
            expected = model.generate_actions(
                **args, generator=torch.Generator(device="cuda").manual_seed(8)
            )
            actual = graph.predict(
                args, torch.Generator(device="cuda").manual_seed(8), 10
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if captured is None:
                captured = graph.graph
            self.assertIs(graph.graph, captured)

    @unittest.skipUnless(
        os.getenv("L9_RUN7_CHECKPOINT") and torch.cuda.is_available(),
        "Set L9_RUN7_CHECKPOINT for the optional full-model parity test.",
    )
    def test_full_model_both_graphs_and_fallback(self):
        ckpt = Path(os.environ["L9_RUN7_CHECKPOINT"])
        stats = ckpt / "data_bundle/stats/humano_l9_ep2_sparse5_v2_p0_100.json"
        p = worker._Lambda0Sparse5Policy(
            ckpt, stats, device="cuda", dtype="auto", require_fla=True
        )
        state = np.zeros(46, dtype=np.float32)
        state[-1] = -1.0
        task = "put the basket from the ground onto the table, then put the apple on the table into the basket"
        img = np.random.default_rng(8).integers(0, 256, (360, 640, 3), dtype=np.uint8)
        cold, _ = p.predict(img, state, task, ode_steps=10, seed=2)
        # Run 7 predates RTC. Override only in this test to exercise sampler
        # arithmetic, never as a quality evaluation or deployment option.
        with patch.object(p, "rtc_training_max_delay", 18):
            for backend in ("cudagraph", "combined"):
                p.action_graph = p.templates = None
                self.assertIsNone(worker._warmup(p, backend, 10))
                graph, template = p.action_graph, p.templates
                for n, steps in (
                    (0, 10),
                    (10, 10),
                    (18, 10),
                    (12, 2),
                    (7, 10),
                    (0, 10),
                ):
                    kwargs = {
                        "ode_steps": steps,
                        "seed": 2,
                        "action_prefix_phys": cold[1 : n + 1],
                    }
                    actual, _ = p.predict(img, state, task, **kwargs)
                    self.assertEqual(
                        p.last_backend, backend if steps == 10 else "eager"
                    )
                    p.action_graph = p.templates = None
                    expected, _ = p.predict(img, state, task, **kwargs)
                    p.action_graph, p.templates = graph, template
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(actual[:n], cold[1 : n + 1])
                    if not n:
                        np.testing.assert_array_equal(actual, cold)


if __name__ == "__main__":
    unittest.main()
