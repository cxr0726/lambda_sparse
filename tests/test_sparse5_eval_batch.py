"""CPU checks of the batched worker and independent generation streams."""

import io
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from lambda0.models.heterogeneous_action_space import HeterogeneousActionSpace
from lambda0.models.modeling_lambda0 import Lambda0

from scripts import sparse5_eval_worker as worker


class NoiseOnly(Lambda0):
    """Keep real generation and padding, with a zero velocity predictor."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(prediction_type="velocity")
        self.num_actions = 50
        self.use_proprio = True
        self.state_conditioning_mode = "discrete_vlm"
        self._vlm_frozen = False
        self._lora_merger = None
        self.action_space = HeterogeneousActionSpace(hidden_size=4, dim_time=4)
        self.max_action_dim = self.action_space.max_action_dim
        self.max_proprio_dim = self.action_space.max_proprio_dim
        with torch.no_grad():
            head = self.action_space.action_decoders["6"]
            head.weight.zero_()
            head.bias.zero_()

    def forward_vlm(self, **kwargs):
        return {}

    def action_expert(self, action_tokens, **kwargs):
        return action_tokens


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.seeds = [10000, 33, 98, 4521, 33, 909]
        self.rgb = np.arange(6 * 4 * 5 * 3, dtype=np.uint8).reshape(6, 4, 5, 3)
        self.state = np.arange(6 * 46, dtype=np.float32).reshape(6, 46)
        self.header = {
            "cmd": "predict_batch",
            "height": 4,
            "width": 5,
            "instruction": "test",
            "proprio46": self.state.tolist(),
            "seeds": self.seeds,
        }

    def test_packet(self):
        packet = io.BytesIO()
        worker._write_packet(packet, self.header, self.rgb.tobytes())
        packet.seek(0)
        header, data = worker._read_packet(packet)
        policy = worker._MockPolicy(None)
        batch, _ = worker._predict_packet(policy, header, data, 10)
        self.assertEqual(batch.shape, (6, 50, 53))
        self.assertEqual(batch.dtype, np.float32)
        for change in ({"seeds": []}, {"seeds": [1]}, {"proprio46": [0] * 46}, {"width": 6}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                worker._predict_packet(policy, header | change, data, 10)

    def test_worker_uses_standalone_noise_for_every_row(self):
        policy = object.__new__(worker._Lambda0Sparse5Policy)
        policy.device = torch.device("cpu")
        policy.model = NoiseOnly()
        policy.max_proprio_dim = policy.model.max_proprio_dim
        policy.action_space_id = torch.tensor([6])
        policy.embodiment_id = torch.tensor([1])
        policy.image_mask = torch.ones((1, 1), dtype=torch.bool)
        policy.state_mode = "discrete_vlm"
        policy.state_bins = 256
        policy.normalizer = SimpleNamespace(normalize_proprio=lambda x: x, denormalize_action=lambda x: x)
        observations = []

        def prepare(images, valid, texts, *, proprio, proprio_valid_mask, **kwargs):
            n = len(texts)
            self.assertEqual(images.shape, (n, 1, 3, 4, 5))
            self.assertEqual(valid.shape, (n, 1))
            self.assertTrue(valid.all())
            self.assertTrue(proprio_valid_mask[:, :46].all())
            self.assertFalse(proprio_valid_mask[:, 46:].any())
            self.assertFalse(proprio[:, 46:].any())
            observations.append((images, proprio))
            dummy = torch.ones((n, 1), dtype=torch.long)
            return dict.fromkeys(
                ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids"),
                dummy,
            )

        policy.processor = SimpleNamespace(prepare_batch=prepare)
        rng = torch.get_rng_state()
        batch, _ = worker._predict_packet(policy, self.header, self.rgb.tobytes(), 2)
        images, state = observations[0]
        np.testing.assert_array_equal(state[:, :46], self.state)
        np.testing.assert_array_equal((images[:, 0].permute(0, 2, 3, 1) * 255).byte(), self.rgb)
        for i, seed in enumerate(self.seeds):
            single, _ = worker._predict_packet(
                policy, self.header | {"cmd": "predict", "seed": seed, "proprio46": self.state[i]},
                self.rgb[i].tobytes(), 2,
            )
            noise = torch.randn(
                (1, 50, policy.model.max_action_dim), generator=torch.Generator().manual_seed(seed)
            )
            np.testing.assert_array_equal(single, noise[0, :, :53].numpy())
            np.testing.assert_array_equal(batch[i], single)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))


if __name__ == "__main__":
    unittest.main()
