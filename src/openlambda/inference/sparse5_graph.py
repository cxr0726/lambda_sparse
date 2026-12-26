"""Fixed-shape action sampling for the single-request Sparse5 evaluation worker.

The original graph captures the 10-step velocity ODE. The combined graph
also captures Qwen prefill and reuses per-layer K/V within that observation.
Random draws stay outside both graphs. A worker owns one immutable model
and processes requests serially.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..models.action_specs import ROBOT_PARTYMIMIC_SPARSE5 as SPEC
from ..models.heterogeneous_action_space import timestep_embedding


def _qkv(block, tokens):
    attention = block.attention
    qkv = attention.qkv(block.attention_norm(tokens))
    return qkv.view(
        1, -1, 3, attention.num_heads, attention.head_dim
    ).permute(2, 0, 3, 1, 4).unbind(0)


def _tail_block(block, tail, context_kv, allowed):
    """Only prompt/action queries survive. Keep every key and original mask column."""
    context_k, context_v = context_kv
    count = context_k.shape[2]
    q, k, v = _qkv(block, tail)
    mixed = F.scaled_dot_product_attention(
        q, torch.cat((context_k, k), dim=2), torch.cat((context_v, v), dim=2),
        attn_mask=allowed[:, None, count:, :],
    )
    tail = tail + block.attention.output(mixed.transpose(1, 2).reshape_as(tail))
    # Linear is token-wise, but changing the row count can change the BF16
    # reduction kernel. Pad both GEMMs; discarded rows need no activation.
    up, activation, down, _dropout = block.mlp
    pad = (0, 0, count, 0)
    hidden = up(F.pad(block.mlp_norm(tail), pad))[:, count:]
    return tail + down(F.pad(activation(hidden), pad))[:, count:]


def _sample(model, states, mask, proprio, noise, times, *, cache_kv=False, rtc=None):
    """Dense id=6 velocity sampler, with optional per-observation K/V reuse."""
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
        context = (projected * expert.context_scales[i]).float() + types[0]
        contexts.append(_qkv(expert.blocks[i], context)[1:] if cache_kv else context)

    action = noise
    if rtc is not None:
        # Prefix length remains a device input to the graph, even for a cold
        # start. Embedding t=0 is not equivalent to a vector of zeros.
        prefix, lengths, time_zero = rtc
        frozen = torch.arange(horizon, device=noise.device)[None, :, None] < lengths[:, None, None]
        action = torch.where(frozen, prefix, noise)
        times = torch.where(frozen[None], time_zero[None], times)
    steps = times.shape[0]
    for step in range(steps):
        inputs = torch.cat((action, features, times[step]), dim=-1)
        tokens = space.action_encoders[key](inputs).float()
        tokens = tokens + expert.action_position.float() + bias + types[3]
        tail = torch.cat((prompt, tokens), dim=1)
        for context, block in zip(contexts, expert.blocks, strict=True):
            if cache_kv:
                tail = _tail_block(block, tail, context, allowed)
            else:
                out = block(torch.cat((context, tail), dim=1), allowed)
                tail = out[:, context.shape[1]:]
        hidden = expert.output_norm(tail[:, prompt_len:])
        velocity = space.action_decoders[key](hidden).float()
        action = action - velocity / steps
        if rtc is not None:
            action = torch.where(frozen, prefix, action)
    return action


class Sparse5ActionGraph:
    """One capture signature. Incompatible requests take the original path."""

    def __init__(self, model, *, combined=False):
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
        self.vlm = None
        if combined:
            from .sparse5_vlm import Sparse5VLM

            self.vlm = Sparse5VLM(model)
        self.graph = None
        self.signature = None

    def accepts(self, inputs, steps):
        if steps != 10 or inputs["input_ids"].shape[0] != 1:
            return False
        if any(k.startswith("aux_") for k in inputs):
            return False
        if "action_prefix" in inputs or "prefix_lengths" in inputs:
            prefix, lengths = inputs.get("action_prefix"), inputs.get("prefix_lengths")
            if (
                prefix is None or lengths is None
                or prefix.shape != (1, self.model.num_actions, SPEC.action_dim)
                or lengths.shape != (1,) or lengths.dtype != torch.long
                or prefix.dtype != inputs["proprio"].dtype
                or prefix.device != lengths.device or prefix.device != inputs["proprio"].device
            ):
                return False
        return self.signature is None or self.signature == self._signature(inputs)

    @staticmethod
    def _signature(inputs):
        return {k: (v.shape, v.dtype, v.device) for k, v in inputs.items()}

    def _run(self):
        if self.vlm is None:
            return _sample(self.model, *self.buffers, self.times, rtc=self.rtc)
        ids, mask, pixels, proprio, noise = self.buffers
        states = self.vlm(ids, mask, pixels)
        return _sample(self.model, states, mask, proprio, noise, self.times, cache_kv=True, rtc=self.rtc)

    def _capture(self, args, steps):
        device = args[0].device
        times = torch.stack([
            timestep_embedding(
                torch.full((self.model.num_actions,), i / steps, device=device),
                self.model.action_space.dim_time,
            ).unsqueeze(0)
            for i in range(steps, 0, -1)
        ])
        self.times = times
        self.buffers = tuple(v.clone() for v in args)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._run()
        torch.cuda.current_stream(device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        # FP32 checkpoints can leave transient BF16 weight casts from warmup
        # in the autocast cache. Do not capture pointers to those allocations.
        torch.clear_autocast_cache()
        with torch.cuda.graph(graph, stream=stream):
            self.result = self._run()
        self.graph = graph

    @torch.no_grad()
    def predict(self, inputs, generator, steps):
        if not self.accepts(inputs, steps):
            raise ValueError("Incompatible Sparse5 graph inputs.")
        if self.vlm is None:
            encoded = self.model.forward_vlm(**{
                k: inputs[k] for k in (
                    "input_ids", "attention_mask", "pixel_values",
                    "image_grid_thw", "mm_token_type_ids",
                )
            })
            args = (torch.stack(encoded["vlm_hidden_states"]), encoded["vlm_attention_mask"])
        else:
            if self.graph is None:
                self.vlm.prepare(inputs)
            args = (inputs["input_ids"], inputs["attention_mask"], inputs["pixel_values"])
        proprio = inputs["proprio"][:, :SPEC.proprio_dim]
        # Match the padded random draw in generate_actions before trimming.
        noise = torch.randn(
            (1, self.model.num_actions, self.model.max_action_dim),
            device=proprio.device, dtype=proprio.dtype, generator=generator,
        )[..., :SPEC.action_dim]
        args += (proprio, noise)
        if self.graph is None:
            self.rtc = None
            if "action_prefix" in inputs:
                time_zero = timestep_embedding(
                    torch.zeros(self.model.num_actions, device=proprio.device),
                    self.model.action_space.dim_time,
                ).unsqueeze(0)
                self.rtc = (inputs["action_prefix"].clone(), inputs["prefix_lengths"].clone(), time_zero)
            self._capture(args, steps)
            self.signature = self._signature(inputs)
        if self.rtc is not None:
            self.rtc[0].copy_(inputs["action_prefix"])
            self.rtc[1].copy_(inputs["prefix_lengths"])
        for dst, src in zip(self.buffers, args, strict=True):
            dst.copy_(src)
        self.graph.replay()
        return self.result.clone()
