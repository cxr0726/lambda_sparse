"""Shape, sampling, and fallback invariants of the combined Sparse5 graph."""
from __future__ import annotations

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lambda0.inference.sparse5_graph import _qkv, _tail_block
from lambda0.inference.sparse5_vlm import image_span
from lambda0.models.action_expert import LayerwiseActionExpert
from scripts import sparse5_eval_worker as worker


class CombinedTests(unittest.TestCase):
    def test_layout_accepts_live_text_and_rejects_incompatible_modalities(self):
        ids = torch.full((1, 448), 8)
        ids[:, 4:224] = 17
        inputs = dict(
            input_ids=ids, mm_token_type_ids=(ids == 17).long(),
            attention_mask=(torch.arange(448)[None] < 413).long(),
            image_grid_thw=torch.tensor([[1, 22, 40]]),
        )
        self.assertEqual(image_span(inputs, 17), (4, 224))
        inputs["attention_mask"][:, 405:] = 0
        ids[:, 250:261] = 52
        self.assertEqual(image_span(inputs, 17), (4, 224))
        for change in (
            dict(input_ids=ids.roll(1, 1)),
            dict(mm_token_type_ids=torch.zeros_like(ids)),
            dict(attention_mask=inputs["attention_mask"].roll(1, 1)),
            dict(attention_mask=torch.zeros_like(ids)),
            dict(attention_mask=torch.ones_like(ids)),
            dict(image_grid_thw=torch.tensor([[1, 40, 22]])),
            dict(aux_pixel_values=torch.zeros(1)),
        ):
            self.assertIsNone(image_span(inputs | change, 17))

    @torch.no_grad()
    def test_cached_kv_keeps_full_mask_and_both_linear_sizes(self):
        expert = LayerwiseActionExpert(
            vlm_hidden_size=16, hidden_size=16, num_layers=1, num_heads=2,
            mlp_ratio=2, dropout=0, num_domains=3, soft_prompt_length=4,
            num_actions=50,
        ).eval()
        block = expert.blocks[0]
        context = torch.randn(1, 12, 16)
        kv = _qkv(block, context)[1:]
        for count in (7, 12):
            mask = torch.arange(12)[None] < count
            allowed = expert._build_attention_mask(mask, mask[:, :0], torch.ones(1, 50, dtype=torch.bool))
            tail = torch.randn(1, 54, 16)
            expected = block(torch.cat((context, tail), dim=1), allowed)[:, 12:]
            seen = []
            hooks = [layer.register_forward_pre_hook(
                lambda _, args: seen.append(args[0].shape[1])
            ) for layer in (block.mlp[0], block.mlp[2])]
            try:
                actual = _tail_block(block, tail, kv, allowed)
            finally:
                for hook in hooks:
                    hook.remove()
            self.assertEqual(seen, [66, 66])
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    @unittest.skipUnless(
        os.getenv("L9_RUN7_CHECKPOINT") and torch.cuda.is_available(),
        "Set L9_RUN7_CHECKPOINT to run full-model CUDA parity checks.",
    )
    def test_real_worker_in_one_process(self):
        # Independent processes can select different FLA kernels. Exercise both
        # paths on the same model, including fallback and subsequent re-entry.
        ckpt = Path(os.environ["L9_RUN7_CHECKPOINT"])
        stats = ckpt / "data_bundle/stats/humano_l9_ep2_sparse5_v2_p0_100.json"
        policy = worker._Lambda0Sparse5Policy(
            ckpt, stats, device="cuda", dtype="auto", require_fla=True,
        )
        self.assertIsNone(worker._warmup(policy, "combined", 10))
        graph, templates = policy.action_graph, policy.templates
        rng = np.random.default_rng(987)
        state = np.zeros(46, dtype=np.float32)
        state[45] = -1
        task = "put the basket from the ground onto the table, then put the apple on the table into the basket"
        for seed, (instruction, prop, steps, backend) in enumerate((
            (task, state, 10, "combined"),
            (task.replace("apple", "orange"), state, 10, "combined"),
            (task, policy.normalizer.proprio_q01, 10, "eager"),
            (task, state, 2, "eager"),
            (task, state + 0.01, 10, "combined"),
        )):
            image = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
            actual, _ = policy.predict(image, prop, instruction, ode_steps=steps, seed=seed)
            self.assertEqual(policy.last_backend, backend)
            policy.action_graph = policy.templates = None
            expected, _ = policy.predict(image, prop, instruction, ode_steps=steps, seed=seed)
            policy.action_graph, policy.templates = graph, templates
            np.testing.assert_array_equal(actual, expected)

    def test_cpu_keeps_original_backend(self):
        policy = SimpleNamespace(device=torch.device("cpu"))
        self.assertEqual(worker._warmup(policy, "combined", 10), "requires CUDA")
        self.assertIsNone(worker._warmup(policy, "eager", 10))


if __name__ == "__main__":
    unittest.main()
