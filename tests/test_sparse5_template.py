"""CPU-only template parity without downloading a model or a tokenizer."""

import unittest

import numpy as np
import torch

from lambda0.inference.sparse5_template import Sparse5TemplateCache
from lambda0.models.processing_lambda0 import Lambda0Processor


class _Tokenizer:
    padding_side = "right"
    pad_token_id = 0

    @staticmethod
    def encode(text, *, add_special_tokens=False):
        # One ID per digit. As in Qwen, a space and a following minus sign merge.
        return list(map(ord, text.replace(" -", "−")))


class _ChatProcessor:
    """Exercise the real state serializer and PIL path with small offline fixtures."""

    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.calls = 0
        self.change_grid = False

    def image_processor(self, images, *, return_tensors):
        return {
            "pixel_values": images[:, :, 0, 0].float(),
            "image_grid_thw": torch.tensor([[1, 22, 41 if self.change_grid else 40]]),
        }

    def apply_chat_template(self, conversations, **kwargs):
        self.calls += 1
        image, task = conversations[0][0]["content"]
        pixels = torch.from_numpy(np.array(image["image"])).permute(2, 0, 1)[None]
        ids = [1, 2] + self.tokenizer.encode(task["text"]) + [3]
        multiple = kwargs["processor_kwargs"]["text_kwargs"]["pad_to_multiple_of"]
        tokens = torch.tensor([ids + [0] * (-len(ids) % multiple)])
        return dict(
            input_ids=tokens,
            attention_mask=tokens.ne(0).long(),
            mm_token_type_ids=tokens.eq(2).long(),
            **self.image_processor(pixels, return_tensors="pt"),
        )


class TemplateTests(unittest.TestCase):
    def setUp(self):
        self.proc = Lambda0Processor(_ChatProcessor())
        self.cache = Sparse5TemplateCache(self.proc, max_entries=2)
        self.rgb = np.zeros((1, 360, 640, 3), dtype=np.uint8)
        self.p = torch.zeros((1, 138))
        self.mask = torch.arange(138)[None] < 46

    def check(self, task, calls):
        got = self.cache.prepare(self.rgb, self.p, self.mask, task)
        self.assertEqual(self.proc.processor.calls, calls)
        expected = Lambda0Processor(_ChatProcessor()).prepare_batch(
            torch.from_numpy(self.rgb).permute(0, 3, 1, 2)[:, None].float() / 255,
            torch.ones((1, 1), dtype=torch.bool), [task],
            proprio=self.p, proprio_valid_mask=self.mask,
        )
        self.assertEqual(set(got), set(expected))
        for k in expected:
            torch.testing.assert_close(got[k], expected[k], rtol=0, atol=0)
        return got

    def test_instructions_lru_and_live_images(self):
        self.check("pick the apple", 1)
        self.check("pick the basket", 2)
        self.rgb[0, 0, 0] = (123, 255, 0)
        result = self.check("pick the apple", 2)
        result["mm_token_type_ids"].fill_(7)
        result["image_grid_thw"].zero_()
        self.check("pick the apple", 2)
        self.check("other task", 3)
        self.check("pick the basket", 4)

    def test_dynamic_padding_both_directions_and_minus_one(self):
        self.p.fill_(-1)  # bin 0
        short = self.check("move", 1)
        self.p.fill_(1)  # bin 255
        long = self.check("move", 1)
        self.assertLess(short["input_ids"].shape[1], long["input_ids"].shape[1])
        self.p.fill_(-1.1)  # bin -1
        low = self.check("move", 1)
        self.assertEqual(low["input_ids"].shape, short["input_ids"].shape)
        self.assertEqual((low["input_ids"] == ord("−")).sum().item(), 46)
        self.p[0, :8] = torch.tensor([0, 9, 10, 99, 100, 127, 128, 255]) / 128 - 1
        self.check("move", 1)

    def test_fallback_on_mismatched_inputs_and_no_cache_pollution(self):
        self.check("move", 1)
        for image, p, mask in (
            (self.rgb[:, :-1], self.p, self.mask),
            (self.rgb.astype(np.float32), self.p, self.mask),
            (self.rgb, self.p[:, :46], self.mask),
            (self.rgb, self.p, self.mask.roll(1, 1)),
        ):
            self.assertIsNone(self.cache.prepare(image, p, mask, "move"))
        self.proc.processor.change_grid = True
        self.assertIsNone(self.cache.prepare(self.rgb, self.p, self.mask, "move"))
        self.proc.processor.change_grid = False
        self.check("move", 1)

    def test_ambiguous_numeric_instruction_and_failed_calibration(self):
        ambiguous = "move" + " 128" * 46
        for _ in range(2):
            self.assertIsNone(self.cache.prepare(self.rgb, self.p, self.mask, ambiguous))
        self.assertEqual(self.proc.processor.calls, 1)
        self.proc.processor.tokenizer.pad_token_id = 42  # reference processor pads with zero
        for _ in range(2):
            self.assertIsNone(self.cache.prepare(self.rgb, self.p, self.mask, "move"))
        self.assertEqual(self.proc.processor.calls, 2)


if __name__ == "__main__":
    unittest.main()
