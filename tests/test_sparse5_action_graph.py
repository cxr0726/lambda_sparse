"""Parity of the fixed Sparse5 action computation and graph dispatch."""
import unittest
from types import SimpleNamespace

import torch

from lambda0.inference.sparse5_graph import Sparse5ActionGraph, _sample
from lambda0.models.action_expert import LayerwiseActionExpert
from lambda0.models.heterogeneous_action_space import (
    HeterogeneousActionSpace,
    timestep_embedding,
)
from lambda0.models.modeling_lambda0 import Lambda0


class TinyPolicy(Lambda0):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(prediction_type="velocity")
        self.num_actions = 50
        self.use_proprio = True
        self.state_conditioning_mode = "discrete_vlm"
        self._vlm_frozen = False
        self._lora_merger = None
        self.action_space = HeterogeneousActionSpace(hidden_size=16, dim_time=8)
        self.max_action_dim = self.action_space.max_action_dim
        self.max_proprio_dim = self.action_space.max_proprio_dim
        self.action_expert = LayerwiseActionExpert(
            vlm_hidden_size=32, hidden_size=16, num_layers=2, num_heads=2,
            mlp_ratio=2, dropout=0, num_domains=3, soft_prompt_length=4,
            num_actions=50,
        )

    def forward_vlm(self, pixel_values, attention_mask, **kwargs):
        return dict(
            vlm_hidden_states=(pixel_values, pixel_values * 2),
            vlm_attention_mask=attention_mask,
        )


def observation(model, device):
    ids = torch.ones((1, 8), dtype=torch.long, device=device)
    mask = ids.clone()
    mask[:, -2:] = 0
    proprio = torch.randn(1, model.max_proprio_dim, device=device)
    valid = torch.zeros_like(proprio, dtype=torch.bool)
    valid[:, :46] = True
    return dict(
        input_ids=ids, attention_mask=mask, pixel_values=torch.randn(1, 8, 32, device=device),
        image_grid_thw=ids[:, :3], mm_token_type_ids=ids, proprio=proprio,
        proprio_valid_mask=valid, action_space_id=ids[:, 0] * 6, embodiment_id=ids[:, 0],
    )


class Sparse5GraphTests(unittest.TestCase):
    @torch.no_grad()
    def test_dense_sampler_matches_generate_actions(self):
        model = TinyPolicy().eval()
        for seed in (17, 25):
            args = observation(model, "cpu")
            expected = model.generate_actions(
                **args, steps=10, generator=torch.Generator().manual_seed(seed)
            )
            hidden = model.forward_vlm(**args)
            noise = torch.randn(
                1, 50, model.max_action_dim, generator=torch.Generator().manual_seed(seed)
            )
            times = torch.stack([
                timestep_embedding(torch.full((50,), i / 10), 8)[None]
                for i in range(10, 0, -1)
            ])
            actual = _sample(
                model, hidden["vlm_hidden_states"], args["attention_mask"],
                args["proprio"][:, :46], noise[..., :53], times,
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            cached = _sample(
                model, hidden["vlm_hidden_states"], args["attention_mask"],
                args["proprio"][:, :46], noise[..., :53], times, cache_kv=True,
            )
            torch.testing.assert_close(cached, expected, rtol=1e-5, atol=1e-6)

    def test_dispatch(self):
        model = TinyPolicy()
        with self.assertRaises(ValueError):
            Sparse5ActionGraph(model)
        graph = Sparse5ActionGraph(model.eval())
        args = observation(model, "cpu")
        self.assertTrue(graph.accepts(args, 10))
        graph.signature = graph._signature(args)
        self.assertFalse(graph.accepts(args, 2))
        self.assertFalse(graph.accepts(args | {"action_prefix": torch.zeros(1, 10, 53)}, 10))
        self.assertFalse(graph.accepts(args | {"aux_image_owner": torch.zeros(1)}, 10))
        self.assertFalse(graph.accepts(args | {"input_ids": torch.ones(1, 16)}, 10))
        self.assertFalse(graph.accepts(args | {"input_ids": torch.ones(2, 8)}, 10))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay needs CUDA")
    @torch.no_grad()
    def test_graph_replays_new_noise_mask_features_and_proprio(self):
        model = TinyPolicy().cuda().eval()
        graph = Sparse5ActionGraph(model)
        args = observation(model, "cuda")
        previous = None
        for i, seed in enumerate((5, 7, 7, 7, 7)):
            if i == 2:
                args["attention_mask"][:, -1] = 1
            if i == 3:
                args["pixel_values"].mul_(0.5)
            if i == 4:
                args["proprio"].neg_()
            expected = model.generate_actions(
                **args, generator=torch.Generator(device="cuda").manual_seed(seed)
            )
            result = graph.predict(args, torch.Generator(device="cuda").manual_seed(seed), 10)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            if previous is not None:
                self.assertFalse(torch.equal(result, previous))
            previous = result


if __name__ == "__main__":
    unittest.main()
