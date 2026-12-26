"""Validated CPU preprocessing for one Sparse5 camera and 46 discrete state values."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from itertools import chain

import numpy as np
import torch

from ..models.action_specs import MAX_PROPRIO_DIM, ROBOT_PARTYMIMIC_SPARSE5
from ..models.processing_lambda0 import Lambda0Processor
from ..models.state_conditioning import discretize_normalized_state


@dataclass(frozen=True)
class _Template:
    before: list[int]
    after: list[int]
    mm_before: torch.Tensor
    grid: torch.Tensor
    pixels: tuple[torch.Size, torch.dtype]


class Sparse5TemplateCache:
    """Per-worker, bounded instruction cache for the 256-bin discrete VLM path.

    The first call for each instruction uses the reference processor. Subsequent
    calls reuse only static tokens. Images, state tokens and padding are live.
    Unsupported inputs return None so the caller can use normal preprocessing.
    """

    def __init__(self, processor: Lambda0Processor, *, max_entries: int = 8):
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.processor = processor
        self.max_entries = max_entries
        self._entries: OrderedDict[str, _Template | None] = OrderedDict()
        self._table: dict[int, list[int]] | None = None
        self._valid = torch.arange(MAX_PROPRIO_DIM)[None, :] < ROBOT_PARTYMIMIC_SPARSE5.proprio_dim

    @staticmethod
    def _integer_table(tokenizer):
        # np.digitize returns bin -1 below q01. The leading space may merge
        # with its minus sign, so tokenize each complete field, including space.
        fields = {i: f" {i}" for i in range(-1, 256)}
        encode = tokenizer.encode
        table = {i: encode(s, add_special_tokens=False) for i, s in fields.items()}
        joined = encode("".join(fields.values()), add_special_tokens=False)
        if not all(table.values()) or joined != list(chain.from_iterable(table.values())):
            return None
        return table

    @staticmethod
    def _extract(mm, state):
        if set(mm) != Lambda0Processor.required_main_keys:
            return None
        ids = mm["input_ids"][0][mm["attention_mask"][0].bool()].tolist()
        # A task string may itself contain the numeric state. Never replace
        # an ambiguous match inside the instruction.
        matches = [
            i for i in range(len(ids) - len(state) + 1)
            if ids[i : i + len(state)] == state
        ]
        if len(matches) != 1:
            return None
        start = matches[0]
        types = mm["mm_token_type_ids"]
        if types[:, start:].any():
            return None
        pixels = mm["pixel_values"]
        return _Template(
            ids[:start], ids[start + len(state):], types[:, :start].clone(),
            mm["image_grid_thw"].clone(), (pixels.shape, pixels.dtype),
        )

    def _render(self, template, image, state):
        inner = self.processor.processor
        try:
            vision = inner.image_processor(images=image, return_tensors="pt")
        except (TypeError, ValueError, NotImplementedError):
            # Some image processors support only the regular PIL input path.
            return None
        if "pixel_values" not in vision or "image_grid_thw" not in vision:
            return None
        pixels, grid = vision["pixel_values"], vision["image_grid_thw"]
        if (
            (pixels.shape, pixels.dtype) != template.pixels
            or grid.dtype != template.grid.dtype or not torch.equal(grid, template.grid)
        ):
            return None
        ids = template.before + state + template.after
        n = len(ids)
        pad = -n % self.processor.text_padding_multiple
        tokens = torch.tensor([ids + [inner.tokenizer.pad_token_id] * pad], dtype=torch.long)
        types = torch.zeros_like(tokens)
        types[:, :len(template.before)] = template.mm_before
        return {
            "input_ids": tokens,
            "attention_mask": (torch.arange(n + pad)[None, :] < n).long(),
            "mm_token_type_ids": types,
            "pixel_values": pixels,
            "image_grid_thw": grid,
        }

    def prepare(
        self, rgb: np.ndarray, proprio_pad: torch.Tensor, proprio_mask: torch.Tensor,
        instruction: str,
    ) -> dict[str, torch.Tensor] | None:
        if (
            not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (1, 360, 640, 3)
            or not isinstance(instruction, str) or not instruction.strip()
            or not isinstance(proprio_pad, torch.Tensor) or not isinstance(proprio_mask, torch.Tensor)
            or proprio_pad.device.type != "cpu" or proprio_mask.device.type != "cpu"
            or proprio_pad.dtype != torch.float32 or proprio_pad.shape != self._valid.shape
            or proprio_mask.dtype != torch.bool or not torch.equal(proprio_mask, self._valid)
        ):
            return None
        inner = getattr(self.processor, "processor", None)
        tokenizer = getattr(inner, "tokenizer", None)
        if (
            getattr(tokenizer, "padding_side", None) != "right"
            or getattr(tokenizer, "pad_token_id", None) is None
            or not callable(getattr(inner, "image_processor", None))
        ):
            return None
        hit = instruction in self._entries
        if hit:
            self._entries.move_to_end(instruction)
            template = self._entries[instruction]
            if template is None:
                return None
        if self._table is None:
            self._table = self._integer_table(tokenizer)
            if self._table is None:
                return None
        bins = discretize_normalized_state(proprio_pad, proprio_mask)[0]
        state = list(chain.from_iterable(self._table[i] for i in bins))
        image = torch.from_numpy(rgb.copy(order="C")).permute(0, 3, 1, 2)
        if hit:
            return self._render(template, image, state)

        reference = self.processor.prepare_batch(
            image[:, None].float() / 255.0, torch.ones((1, 1), dtype=torch.bool),
            [instruction], proprio=proprio_pad, proprio_valid_mask=proprio_mask,
            state_conditioning_mode="discrete_vlm", state_discrete_bins=256,
        )
        template = self._extract(reference, state)
        if template is not None:
            candidate = self._render(template, image, state)
            if candidate is None or any(
                candidate[k].dtype != v.dtype or not torch.equal(candidate[k], v)
                for k, v in reference.items()
            ):
                template = None
        self._entries[instruction] = template
        if len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return reference if template is not None else None
