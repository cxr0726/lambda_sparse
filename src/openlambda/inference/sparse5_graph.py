"""Fixed-shape action sampling for the single-request Sparse5 evaluation worker.

Only the 10-step velocity ODE is captured. The VLM, input validation, random
generator and denormalization remain outside the graph. Weights and the
capture stream belong to a single, serial, inference-only worker.
"""
from __future__ import annotations

import torch

from ..models.action_specs import ROBOT_PARTYMIMIC_SPARSE5 as SPEC
from ..models.heterogeneous_action_space import timestep_embedding


def _sample(model, states, mask, proprio, noise, times):
    """Dense id=6 path. Keep the full token axis in each block for BF16 parity."""
    expert = model.action_expert
    space = model.action_space
    horizon = model.num_actions
    key = str(SPEC.id)
    prompt_len = expert.soft_prompt_length
    # The worker always supplies embodiment 1 and all 46 proprio values.
    bias = expert.embodiment_bias.weight[1].float().view(1, 1, -1)
    types = expert.token_type_embedding.weight.float()
    prompt = expert.soft_prompt_hub.weight[1].view(1, prompt_len, -1).float()
    prompt = prompt + expert.prompt_position.float() + bias + types[2]
    features = torch.cat((proprio, torch.ones_like(proprio)), dim=-1)
    features = features.unsqueeze(1).expand(-1, horizon, -1)
    valid = torch.ones((1, horizon), dtype=torch.bool, device=mask.device)
    allowed = expert._build_attention_mask(mask.bool(), mask[:, :0].bool(), valid)

    # Each layer reads the same VLM tensor at all ODE steps. Recompute these
    # projections once *per observation*, never share them across requests.
    contexts = []
    for i, norm in enumerate(expert.context_norms):
        projected = expert.context_projection(norm(states[i]))
        contexts.append((projected * expert.context_scales[i]).float() + types[0])

    action = noise
    steps = times.shape[0]
    for step in range(steps):
        inputs = torch.cat((action, features, times[step]), dim=-1)
        tokens = space.action_encoders[key](inputs).float()
        tokens = tokens + expert.action_position.float() + bias + types[3]
        tail = torch.cat((prompt, tokens), dim=1)
        for context, block in zip(contexts, expert.blocks, strict=True):
            out = block(torch.cat((context, tail), dim=1), allowed)
            tail = out[:, context.shape[1]:]
        hidden = expert.output_norm(tail[:, prompt_len:])
        velocity = space.action_decoders[key](hidden).float()
        action = action - velocity / steps
    return action


class Sparse5ActionGraph:
    """One capture signature. Incompatible requests take the original path."""

    def __init__(self, model):
        expert = model.action_expert
        if (
            model.training
            or model.config.prediction_type != "velocity"
            or not model.use_proprio
            or model.num_actions != 50
            or expert.soft_prompt_hub is None
            or expert.num_domains <= 1
            or model.action_space.specs.get(SPEC.id) != SPEC
        ):
            raise ValueError("Expected an eval-mode Sparse5 velocity model with prompts.")
        self.model = model
        self.graph = None
        self.signature = None

    def accepts(self, inputs, steps):
        if steps != 10 or inputs["input_ids"].shape[0] != 1:
            return False
        if any(k.startswith("aux_") or k in ("action_prefix", "prefix_lengths") for k in inputs):
            return False
        return self.signature is None or self.signature == self._signature(inputs)

    @staticmethod
    def _signature(inputs):
        return {k: (v.shape, v.dtype, v.device) for k, v in inputs.items()}

    def _capture(self, states, mask, proprio, noise, steps):
        device = mask.device
        times = torch.stack([
            timestep_embedding(
                torch.full((self.model.num_actions,), i / steps, device=device),
                self.model.action_space.dim_time,
            ).unsqueeze(0)
            for i in range(steps, 0, -1)
        ])
        self.buffers = tuple(v.clone() for v in (states, mask, proprio, noise))
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                _sample(self.model, *self.buffers, times)
        torch.cuda.current_stream(device).wait_stream(stream)
        self.times = times
        graph = torch.cuda.CUDAGraph()
        # FP32 checkpoints can leave transient BF16 weight casts from warmup
        # in the autocast cache. Do not capture pointers to those allocations.
        torch.clear_autocast_cache()
        with torch.cuda.graph(graph, stream=stream):
            self.result = _sample(self.model, *self.buffers, self.times)
        self.graph = graph

    @torch.no_grad()
    def predict(self, inputs, generator, steps):
        encoded = self.model.forward_vlm(**{
            k: inputs[k] for k in (
                "input_ids", "attention_mask", "pixel_values",
                "image_grid_thw", "mm_token_type_ids",
            )
        })
        mask = encoded["vlm_attention_mask"]
        states = torch.stack(encoded["vlm_hidden_states"])
        proprio = inputs["proprio"][:, :SPEC.proprio_dim]
        # Match the padded random draw in generate_actions before trimming.
        noise = torch.randn(
            (1, self.model.num_actions, self.model.max_action_dim),
            device=mask.device, dtype=proprio.dtype, generator=generator,
        )[..., :SPEC.action_dim]
        if self.graph is None:
            self._capture(states, mask, proprio, noise, steps)
            self.signature = self._signature(inputs)
        for dst, src in zip(self.buffers, (states, mask, proprio, noise), strict=True):
            dst.copy_(src)
        self.graph.replay()
        return self.result.clone()
