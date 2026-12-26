"""Capture-safe Qwen3.5 single-image prefill for the Sparse5 worker.

Shapes and image locations are fixed by the first warmup. All pixels, text IDs
and padding masks remain request inputs. This uses the vision and language
modules from the pinned Transformers version, with SDPA and no decoding cache.
"""
from __future__ import annotations

import torch


def image_span(inputs, image_token_id):
    """Validate the CPU layout before H2D, without synchronizing the GPU."""
    ids = inputs["input_ids"]
    mask = inputs["attention_mask"]
    types = inputs["mm_token_type_ids"]
    grid = inputs["image_grid_thw"]
    if (
        ids.ndim != 2 or ids.shape[0] != 1
        or types.shape != ids.shape or mask.shape != ids.shape
        or grid.tolist() != [[1, 22, 40]]
        or any(k.startswith("aux_") for k in inputs)
    ):
        return None
    # Only a single, contiguous camera prefix and right-padded text are valid.
    valid = int(mask.sum())
    # An exactly full bucket takes Qwen's unmasked SDPA / recurrent fast
    # paths. Replaying the padded graph there can change BF16 predictions.
    if valid == ids.shape[1] or not torch.equal(mask[0], torch.arange(ids.shape[1]) < valid):
        return None
    locations = torch.where(ids[0] == image_token_id)[0]
    if locations.numel() != 220:
        return None
    start, stop = int(locations[0]), int(locations[-1]) + 1
    if stop - start != 220 or stop > valid or not torch.equal(types, ids == image_token_id):
        return None
    return start, stop


class Sparse5VLM:
    """Static camera geometry and capture-safe forward, for one worker only."""

    def __init__(self, model):
        self.vlm = model.vlm
        self.depth = model.config.expert_num_layers
        self.span = None
        if (
            self.vlm.config.model_type != "qwen3_5"
            or self.vlm.visual.config._attn_implementation != "sdpa"
            or self.vlm.language_model.config._attn_implementation != "sdpa"
            or self.vlm.visual.spatial_merge_size != 2
        ):
            raise ValueError("Combined Sparse5 inference requires Qwen3.5 and SDPA.")

    def accepts(self, inputs):
        span = image_span(inputs, self.vlm.config.image_token_id)
        if span is None:
            return False
        if self.span is None:
            self.span = span
        return self.span == span

    def prepare(self, inputs):
        """Hoist the grid-dependent work, including host reads, out of capture."""
        from transformers.vision_utils import (
            get_vision_bilinear_indices_and_weights,
            get_vision_cu_seqlens,
            get_vision_position_ids,
        )

        if self.span is None:
            raise ValueError("Check the camera layout before capture.")
        grid = inputs["image_grid_thw"]
        vision = self.vlm.visual
        indices, weights = get_vision_bilinear_indices_and_weights(
            grid, num_grid_per_side=vision.num_grid_per_side,
            spatial_merge_size=vision.spatial_merge_size, kwargs={},
        )
        self.image_positions = (vision.pos_embed(indices) * weights[:, :, None]).sum(0)
        # The SDPA split lengths are read by Python inside each vision block.
        self.lengths = get_vision_cu_seqlens(grid, kwargs={}).cpu()
        pos = get_vision_position_ids(grid, vision.spatial_merge_size, kwargs={})
        rotary = vision.rotary_pos_emb(pos).reshape(self.image_positions.shape[0], -1)
        angles = torch.cat((rotary, rotary), dim=-1)
        self.image_rotary = (angles.cos(), angles.sin())

        # Compute positions for the full bucket, NOT just the warmup's valid
        # text length. Right padding is zeroed dynamically on each replay.
        ids = inputs["input_ids"]
        self.rope, _ = self.vlm.get_rope_index(
            ids, inputs["mm_token_type_ids"], image_grid_thw=grid
        )
        self.causal = torch.ones(
            (ids.shape[1], ids.shape[1]), device=ids.device, dtype=torch.bool
        ).tril()[None, None]

    def __call__(self, ids, mask, pixels):
        vision = self.vlm.visual
        x = vision.patch_embed(pixels.to(vision.dtype))
        x = x + self.image_positions.to(x.dtype)
        for block in vision.blocks:
            x = block(x, cu_seqlens=self.lengths, position_embeddings=self.image_rotary)
        image = vision.merger(x)
        text = self.vlm.get_input_embeddings()(ids)
        start, stop = self.span
        text[:, start:stop] = image.to(text.dtype)
        outputs = self.vlm.language_model(
            inputs_embeds=text, position_ids=self.rope * mask[None],
            attention_mask={
                "full_attention": self.causal & mask[:, None, None, :].bool(),
                "linear_attention": mask,
            },
            output_hidden_states=True, use_cache=False, return_dict=True,
        )
        return outputs.hidden_states[-self.depth:]
