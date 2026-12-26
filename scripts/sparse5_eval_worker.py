#!/usr/bin/env python3
"""Persistent GPU inference worker for Lambda0 Sparse5 (id=6, 46D/53D) closed-loop eval.

Communicates with a MuJoCo simulator process over binary length-prefixed stdin/stdout pipes
so `openlambda/.venv` (PyTorch + Qwen3.5 + FLA) and `PartyMimic/.venv` (MuJoCo + ONNX) stay
completely isolated without a TCP server. Set L9_ACTION_BACKEND to cudagraph for the
10-step action graph, or combined to include Qwen prefill and per-query K/V.

Wire protocol (both directions):
  [4-byte big-endian uint32 header_len][UTF-8 JSON header][optional raw payload bytes]
  predict_batch uses seeds[B], proprio46[B,46] and raw uint8 RGB[B,H,W,3].
  Optional RTC prefix_len (batch: prefix_lengths[B]) appends physical action
  rows after all RGB bytes, packed in request order as little-endian float32
  [sum(lengths),53]. Each prefix uses its observation's Sparse5 coordinates.
  Rows share the instruction and ODE step count. Output is float32[B,50,53].
All diagnostic logging goes strictly to stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lambda0.data.normalization import DatasetNormalizer
from lambda0.inference.sparse5_graph import Sparse5ActionGraph
from lambda0.inference.sparse5_template import Sparse5TemplateCache
from lambda0.models.action_specs import (
    ACTION_SPACE_SPECS,
    MAX_PROPRIO_DIM,
    ROBOT_PARTYMIMIC_SPARSE5,
)
from lambda0.models.modeling_lambda0 import Lambda0
from lambda0.models.processing_lambda0 import Lambda0Processor
from lambda0.training.engine import resolve_dtype

BACKENDS = ("eager", "cudagraph", "combined")


def _rtc_config(model_path: Path) -> tuple[int, str]:
    """Cross-check online exports, while allowing standalone and EMA model folders."""
    metadata = {}
    for filename, delay_key in (
        ("training_config.json", "rtc_max_delay"),
        ("config.json", "rtc_training_max_delay"),
    ):
        path = model_path / filename
        if not path.is_file():
            continue
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected a JSON object in {path}.")
        # Older exports have only the training setting. New EMA exports carry
        # all three fields in config.json without a sibling training config.
        for field in (delay_key, "rtc_delay_schedule", "rtc_no_prefix_probability"):
            if field not in cfg:
                continue
            key = "rtc_max_delay" if field == delay_key else field
            value = cfg[field]
            if key == "rtc_max_delay" and (type(value) is not int or not 0 <= value < 50):
                raise ValueError(f"{filename} requires integer {field} in [0,49].")
            if key == "rtc_no_prefix_probability" and (
                type(value) not in (int, float) or not 0 <= value <= 1
            ):
                raise ValueError(f"Invalid {field} in {filename}.")
            if key in metadata and value != metadata[key]:
                raise ValueError(f"RTC metadata mismatch for {key} between training_config.json and config.json.")
            metadata[key] = value
    maximum = metadata.get("rtc_max_delay", 0)
    schedule = metadata.get("rtc_delay_schedule", "uniform")
    if schedule not in ("uniform", "sparse5_banded") or (schedule == "sparse5_banded" and maximum > 18):
        raise ValueError(f"Invalid RTC schedule {schedule!r} for maximum prefix {maximum}.")
    return maximum, schedule


def _check_lengths(lengths, n, maximum):
    if (
        not isinstance(lengths, list) or len(lengths) != n
        or any(type(p) is not int or not 0 <= p <= maximum for p in lengths)
    ):
        raise ValueError(f"Expected {n} integer RTC prefix lengths in [0,{maximum}].")


def _physical_prefixes(prefixes, lengths, n, maximum):
    """Validate before normalizing. Keep only real rows for each request."""
    if prefixes is None:
        if lengths is not None:
            raise ValueError("prefix_lengths requires action_prefix_phys.")
        return None, [0] * n
    rows = np.asarray(prefixes, dtype=np.float32)
    if (
        rows.ndim != 3 or rows.shape[0] != n or rows.shape[2] != 53
        or rows.shape[1] > 50 or not np.isfinite(rows).all()
    ):
        raise ValueError("Expected finite [B,P,53] physical action prefixes.")
    if lengths is None:
        lengths = [rows.shape[1]] * n
    _check_lengths(lengths, n, min(maximum, rows.shape[1]))
    return rows, lengths


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _read_packet(stream) -> tuple[dict[str, Any], bytes] | None:
    raw_len = stream.read(4)
    if not raw_len:
        return None
    if len(raw_len) < 4:
        raise EOFError("Truncated packet length header")
    (header_len,) = struct.unpack(">I", raw_len)
    header = json.loads(_read_exact(stream, header_len).decode("utf-8"))
    payload_len = int(header.get("payload_bytes", 0))
    payload = _read_exact(stream, payload_len) if payload_len > 0 else b""
    return header, payload


def _write_packet(stream, header: dict[str, Any], payload: bytes = b"") -> None:
    if payload:
        header = {**header, "payload_bytes": len(payload)}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    stream.write(struct.pack(">I", len(header_bytes)))
    stream.write(header_bytes)
    if payload:
        stream.write(payload)
    stream.flush()


class _MockPolicy:
    """Deterministic zero-action mock for fast CPU protocol/pipeline unit tests."""

    rtc_training_max_delay = 49
    rtc_delay_schedule = "mock"

    def __init__(self, normalizer: DatasetNormalizer | None):
        self.normalizer = normalizer

    def predict(
        self,
        rgb: np.ndarray,
        proprio46: np.ndarray,
        instruction: str,
        *,
        ode_steps: int,
        seed: int,
        action_prefix_phys: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        if self.normalizer is not None:
            action = self.normalizer.denormalize_action(np.zeros((50, 53), dtype=np.float32))
        else:
            action = np.zeros((50, 53), dtype=np.float32)
            # Valid identity 6D rotations (first two columns of I_3) + standing pelvis Z
            action[:, 2] = 0.78
            for off in (3, 9, 18, 27, 36, 45):
                action[:, off + 0] = 1.0
                action[:, off + 4] = 1.0
            action[:, 17] = 0.75
            action[:, 26] = 0.75
            action[:, 35] = 0.05
            action[:, 44] = 0.05
        if action_prefix_phys is not None:
            rows, lengths = _physical_prefixes(
                np.asarray(action_prefix_phys)[None], None, 1, self.rtc_training_max_delay
            )
            action[:lengths[0]] = rows[0]
        return action.astype(np.float32), (time.perf_counter() - t0) * 1000.0

    def predict_batch(self, rgb, proprio46, instruction, *, ode_steps, seeds,
                      action_prefix_phys=None, prefix_lengths=None):
        action, ms = self.predict(
            rgb[0], proprio46[0], instruction, ode_steps=ode_steps, seed=seeds[0]
        )
        actions = np.repeat(action[None], len(seeds), axis=0)
        rows, lengths = _physical_prefixes(
            action_prefix_phys, prefix_lengths, len(seeds), self.rtc_training_max_delay
        )
        for i, p in enumerate(lengths):
            if p:
                actions[i, :p] = rows[i, :p]
        return actions, ms


class _Lambda0Sparse5Policy:
    """Lambda0 id=6 (46D dual-path proprio -> 50x53D) inference wrapper."""

    action_graph: Sparse5ActionGraph | None = None
    templates: Sparse5TemplateCache | None = None
    last_backend = "eager"
    rtc_training_max_delay = 0
    rtc_delay_schedule = "uniform"

    def __init__(
        self,
        model_path: Path,
        stats_path: Path,
        *,
        device: str,
        dtype: str,
        dataset_name: str | None = None,
        require_fla: bool = False,
    ):
        from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available

        self.rtc_training_max_delay, self.rtc_delay_schedule = _rtc_config(model_path)
        self.fla_fast_path = bool(is_fast_path_available)
        if require_fla and not self.fla_fast_path:
            raise RuntimeError(
                "Requested --require-fast-linear-attention, but FLA/causal-conv1d fast path is unavailable."
            )

        stats_raw = json.loads(stats_path.read_text(encoding="utf-8"))
        ds_name = dataset_name or str(stats_raw["dataset_name"])
        self.normalizer = DatasetNormalizer(
            stats_path,
            ds_name,
            expected_action_space=ROBOT_PARTYMIMIC_SPARSE5.name,
            expected_coordinate_contract="sparse5_chunk_xy_quotient_v1",
            expected_normalization_contract="quantile_q01_q99_v1",
            action_dim=ROBOT_PARTYMIMIC_SPARSE5.action_dim,
            proprio_dim=ROBOT_PARTYMIMIC_SPARSE5.proprio_dim,
        )

        self.device = torch.device(device)
        torch_dtype = resolve_dtype(dtype)
        if self.device.type == "cuda" and torch_dtype is None:
            torch_dtype = torch.bfloat16

        self.model = Lambda0.from_pretrained_or_vlm(
            str(model_path),
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
            strict_checkpoint_loading=True,
            action_space_specs=None,  # extends to include id=6 if loading midtrain-100k
        )
        if ROBOT_PARTYMIMIC_SPARSE5.id not in self.model.action_space.specs:
            self.model.action_space.extend_specs(ACTION_SPACE_SPECS)
            self.model.max_action_dim = self.model.action_space.max_action_dim
            self.model.max_proprio_dim = self.model.action_space.max_proprio_dim

        self.model = self.model.to(device=self.device)
        self.model.eval()
        self.processor = Lambda0Processor.from_pretrained(str(model_path))
        self.max_proprio_dim = int(getattr(self.model, "max_proprio_dim", MAX_PROPRIO_DIM))
        self.state_mode = str(self.model.config.state_conditioning_mode)
        self.state_bins = int(self.model.config.state_discrete_bins)
        self.action_space_id = torch.tensor(
            [ROBOT_PARTYMIMIC_SPARSE5.id], dtype=torch.long, device=self.device
        )
        self.embodiment_id = torch.tensor([1], dtype=torch.long, device=self.device)
        self.image_mask = torch.ones((1, 1), dtype=torch.bool)

    def predict(
        self,
        rgb: np.ndarray,
        proprio46: np.ndarray,
        instruction: str,
        *,
        ode_steps: int,
        seed: int,
        action_prefix_phys: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        actions, ms = self.predict_batch(
            rgb[None], np.asarray(proprio46).reshape(1, -1), instruction,
            ode_steps=ode_steps, seeds=[int(seed)],
            action_prefix_phys=None if action_prefix_phys is None else np.asarray(action_prefix_phys)[None],
        )
        return actions[0], ms

    @torch.no_grad()
    def predict_batch(
        self,
        rgb: np.ndarray,
        proprio46: np.ndarray,
        instruction: str,
        *,
        ode_steps: int,
        seeds: list[int],
        action_prefix_phys: np.ndarray | None = None,
        prefix_lengths: list[int] | None = None,
    ) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        n = len(seeds)
        rows, lengths = _physical_prefixes(
            action_prefix_phys, prefix_lengths, n, self.rtc_training_max_delay
        )
        if not n or rgb.ndim != 4 or rgb.shape[0] != n or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected one uint8 (H, W, 3) RGB frame per seed.")
        p46 = np.asarray(proprio46, dtype=np.float32)
        if p46.shape != (n, 46) or not np.isfinite(p46).all():
            raise ValueError(f"Expected finite ({n}, 46) HUMANO-order proprio, got {p46.shape}")
        proprio_pad = torch.zeros((n, self.max_proprio_dim), dtype=torch.float32)
        proprio_pad[:, :46] = torch.from_numpy(self.normalizer.normalize_proprio(p46))
        proprio_mask = torch.zeros_like(proprio_pad, dtype=torch.bool)
        proprio_mask[:, :46] = True

        # Validate the image layout on the host. The graph may be shared
        # across instructions, but not across grids or image positions.
        graph = self.action_graph
        mm = None
        if graph is not None and graph.vlm is not None:
            if self.templates is not None and ode_steps == 10:
                mm = self.templates.prepare(rgb, proprio_pad, proprio_mask, instruction)
            if mm is None or not graph.vlm.accepts(mm):
                graph = None
                mm = None
        if mm is None:
            # Exact CHW [0, 1] float32 image layout matching InfiniteDataReader -> Lambda0Processor
            img_chw = torch.from_numpy(rgb.copy(order="C")).permute(0, 3, 1, 2).float() / 255.0
            mm = self.processor.prepare_batch(
                img_chw.unsqueeze(1),
                self.image_mask.expand(n, 1),
                [instruction] * n,
                proprio=proprio_pad,
                proprio_valid_mask=proprio_mask,
                state_conditioning_mode=self.state_mode,
                state_discrete_bins=self.state_bins,
            )
        gen_inputs = {
            k: v.to(device=self.device, non_blocking=True)
            for k, v in mm.items()
            if isinstance(v, torch.Tensor)
        }
        gen_inputs["proprio"] = proprio_pad.to(device=self.device)
        gen_inputs["proprio_valid_mask"] = proprio_mask.to(device=self.device)
        gen_inputs["action_space_id"] = self.action_space_id.expand(n)
        gen_inputs["embodiment_id"] = self.embodiment_id.expand(n)

        if self.rtc_training_max_delay:
            # The graph signature must not depend on the current prefix
            # length. Cold starts use the same buffers with length zero.
            fixed = np.zeros((n, 50, 53), dtype=np.float32)
            for i, p in enumerate(lengths):
                if p:
                    fixed[i, :p] = self.normalizer.normalize_action(rows[i, :p])
            if not np.isfinite(fixed).all():
                raise ValueError("Nonfinite normalized RTC prefix.")
            gen_inputs["action_prefix"] = torch.from_numpy(fixed).to(self.device)
            gen_inputs["prefix_lengths"] = torch.tensor(lengths, dtype=torch.long, device=self.device)

        generators = [torch.Generator(device=self.device).manual_seed(seed) for seed in seeds]
        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else torch.amp.autocast("cpu", enabled=False)
        )
        with autocast_ctx:
            if graph is not None and graph.accepts(gen_inputs, ode_steps):
                pred = graph.predict(gen_inputs, generators[0], ode_steps)
                self.last_backend = "combined" if graph.vlm is not None else "cudagraph"
            else:
                pred = self.model.generate_actions(
                    **gen_inputs,
                    steps=int(ode_steps),
                    num_samples=1,
                    generator=generators[0] if n == 1 else generators,
                )
                self.last_backend = "eager"
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        pred_norm = pred[:, :, :53].detach().float().cpu().numpy()
        pred_phys = self.normalizer.denormalize_action(pred_norm).astype(np.float32)
        for i, p in enumerate(lengths):
            if p:
                if not np.array_equal(pred_norm[i, :p], fixed[i, :p]):
                    raise ValueError("RTC sampler changed a committed prefix.")
                # Avoid rounding the committed physical rows through q01/q99.
                pred_phys[i, :p] = rows[i, :p]
        return pred_phys, (time.perf_counter() - t0) * 1000.0


def _warmup(policy, backend: str, steps: int) -> str | None:
    """Finish lazy kernel initialization and graph capture before sending ready."""
    if policy.device.type != "cuda":
        return "requires CUDA" if backend != "eager" else None
    rgb = np.zeros((360, 640, 3), dtype=np.uint8)
    state = np.zeros(46, dtype=np.float32)
    state[45] = -1.0
    task = "put the basket from the ground onto the table, then put the apple on the table into the basket"
    if backend == "eager" or steps != 10:
        policy.predict(rgb, state, task, ode_steps=2, seed=0)
        return None if backend == "eager" else "requires 10 ODE steps"

    # Calibrate the template with textured RGB. Uniform colors can hide a
    # different resize path. Do not consume the model or caller's RNG state.
    if backend == "combined":
        rgb = np.random.default_rng(17).integers(0, 256, size=rgb.shape, dtype=np.uint8)

    # Compare the capture and a replay with a different seed and observation.
    # Never silently use a numerically different backend for evaluation.
    def samples():
        for i in range(2):
            image = 255 - rgb if i and backend == "combined" else rgb + i
            prefix = None
            if i and policy.rtc_training_max_delay:
                prefix = policy.normalizer.denormalize_action(
                    np.full((policy.rtc_training_max_delay, 53), 0.25, dtype=np.float32)
                )
            yield policy.predict(
                image, state + i * 0.01, task, ode_steps=steps, seed=i, action_prefix_phys=prefix
            )[0]

    reference = list(samples())
    try:
        with torch.cuda.device(policy.device):
            if backend == "combined":
                if policy.state_mode != "discrete_vlm" or policy.state_bins != 256:
                    raise ValueError("Combined inference requires 256-bin discrete states.")
                policy.templates = Sparse5TemplateCache(policy.processor)
            policy.action_graph = Sparse5ActionGraph(policy.model, combined=backend == "combined")
            for expected, actual in zip(reference, samples(), strict=True):
                if policy.last_backend != backend or not np.array_equal(expected, actual):
                    raise ValueError("warmup mismatch against eager inference")
    except (ValueError, RuntimeError, ImportError, AttributeError, TypeError) as exc:
        policy.templates = None
        policy.action_graph = None
        return str(exc)
    return None


def _split_payload(policy, header, payload, rgb_bytes, n):
    if header["cmd"] == "predict":
        if "prefix_lengths" in header:
            raise ValueError("predict takes prefix_len.")
        lengths = [header.get("prefix_len", 0)]
    else:
        if "prefix_len" in header:
            raise ValueError("predict_batch takes prefix_lengths.")
        lengths = header.get("prefix_lengths", [0] * n)
    _check_lengths(lengths, n, policy.rtc_training_max_delay)
    if len(payload) != rgb_bytes + 4 * 53 * sum(lengths):
        raise ValueError("RGB and RTC prefix payload size mismatch.")
    rgb = np.frombuffer(payload, dtype=np.uint8, count=rgb_bytes)
    if not any(lengths):
        return rgb, {}
    packed = np.frombuffer(payload, dtype="<f4", offset=rgb_bytes).reshape(-1, 53)
    if not np.isfinite(packed).all():
        raise ValueError("Nonfinite physical RTC prefix.")
    if header["cmd"] == "predict":
        return rgb, {"action_prefix_phys": packed}
    rows = np.zeros((n, max(lengths), 53), dtype=np.float32)
    start = 0
    for i, p in enumerate(lengths):
        rows[i, :p] = packed[start:start + p]
        start += p
    return rgb, {"action_prefix_phys": rows, "prefix_lengths": lengths}


def _predict_packet(policy, header, payload, default_steps):
    height, width = int(header["height"]), int(header["width"])
    if min(height, width) <= 0:
        raise ValueError("RGB dimensions must be positive.")
    p46 = np.asarray(header["proprio46"], dtype=np.float32)
    instruction = str(header["instruction"])
    steps = int(header.get("ode_steps", default_steps))
    if header["cmd"] == "predict":
        rgb, extra = _split_payload(policy, header, payload, height * width * 3, 1)
        return policy.predict(
            rgb.reshape(height, width, 3), p46, instruction, ode_steps=steps, seed=int(header.get("seed", 0)),
            **extra,
        )
    seeds = header["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds):
        raise ValueError("predict_batch requires a nonempty integer seeds array.")
    if p46.shape != (len(seeds), 46) or not np.isfinite(p46).all():
        raise ValueError("predict_batch requires one finite 46D proprio row per seed.")
    rgb, extra = _split_payload(policy, header, payload, len(seeds) * height * width * 3, len(seeds))
    return policy.predict_batch(
        rgb.reshape(len(seeds), height, width, 3), p46, instruction, ode_steps=steps, seeds=seeds, **extra,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--stats", type=Path, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--ode-steps", type=int, default=10)
    parser.add_argument("--require-fast-linear-attention", action="store_true")
    parser.add_argument("--mock-policy", action="store_true")
    parser.add_argument(
        "--action-backend", choices=BACKENDS,
        default=os.environ.get("L9_ACTION_BACKEND", "eager"),
        help="Capture actions only (cudagraph) or add template caching, VLM and K/V (combined).",
    )
    args = parser.parse_args()
    if args.action_backend not in BACKENDS:
        parser.error(f"L9_ACTION_BACKEND must be one of {BACKENDS}")

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    if args.mock_policy:
        norm = None
        if args.stats is not None and args.stats.is_file():
            raw = json.loads(args.stats.read_text(encoding="utf-8"))
            norm = DatasetNormalizer(
                args.stats,
                args.dataset_name or str(raw["dataset_name"]),
                expected_action_space=ROBOT_PARTYMIMIC_SPARSE5.name,
                expected_coordinate_contract="sparse5_chunk_xy_quotient_v1",
                expected_normalization_contract="quantile_q01_q99_v1",
                action_dim=53,
                proprio_dim=46,
            )
        policy = _MockPolicy(norm)
        ready = {
            "status": "ready",
            "mock": True,
            "fla_fast_path": False,
            "device": "cpu",
            "state_conditioning_mode": "discrete_vlm",
            "state_discrete_bins": 256,
            "proprio_dim": 46,
            "action_dim": 53,
            "dual_path_id6": True,
            "rtc": False,
            "vram_gb": 0.0,
        }
    else:
        if args.model is None or args.stats is None:
            raise SystemExit("--model and --stats are required unless --mock-policy is set.")
        policy = _Lambda0Sparse5Policy(
            args.model.resolve(),
            args.stats.resolve(),
            device=args.device,
            dtype=args.dtype,
            dataset_name=args.dataset_name,
            require_fla=args.require_fast_linear_attention,
        )
        fallback = _warmup(policy, args.action_backend, args.ode_steps)
        if fallback:
            print(f"Sparse5 CUDA graph disabled: {fallback}", file=sys.stderr)
        if policy.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(policy.device)
        vram_gb = (
            round(torch.cuda.memory_allocated(policy.device) / (1024**3), 3)
            if policy.device.type == "cuda"
            else 0.0
        )
        ready = {
            "status": "ready",
            "mock": False,
            "action_backend": args.action_backend if policy.action_graph is not None else "eager",
            "action_backend_fallback": fallback,
            "model": str(args.model.resolve()),
            "stats": str(args.stats.resolve()),
            "fla_fast_path": policy.fla_fast_path,
            "device": str(policy.device),
            "state_conditioning_mode": policy.state_mode,
            "state_discrete_bins": policy.state_bins,
            "proprio_dim": 46,
            "action_dim": 53,
            "dual_path_id6": True,
            "rtc": bool(policy.rtc_training_max_delay),
            "vram_gb": vram_gb,
        }

    ready.update(
        rtc_training_max_delay=policy.rtc_training_max_delay,
        rtc_delay_schedule=policy.rtc_delay_schedule,
    )
    _write_packet(stdout, ready)

    while True:
        pkt = _read_packet(stdin)
        if pkt is None:
            break
        header, payload = pkt
        cmd = header.get("cmd")
        if cmd == "shutdown":
            _write_packet(stdout, {"status": "bye"})
            break
        if cmd in ("predict", "predict_batch"):
            try:
                actions, infer_ms = _predict_packet(policy, header, payload, args.ode_steps)
            except (KeyError, ValueError, TypeError, OverflowError) as exc:
                _write_packet(stdout, {"status": "error", "message": str(exc)})
                continue
            vram_gb = (
                round(torch.cuda.max_memory_allocated(policy.device) / (1024**3), 3)
                if not args.mock_policy and policy.device.type == "cuda"
                else 0.0
            )
            _write_packet(
                stdout,
                {
                    "status": "ok",
                    "infer_ms": round(infer_ms, 2),
                    "action_backend": getattr(policy, "last_backend", "mock"),
                    "vram_gb": vram_gb,
                    "shape": list(actions.shape),
                },
                payload=np.ascontiguousarray(actions, dtype=np.float32).tobytes(),
            )
        else:
            _write_packet(stdout, {"status": "error", "message": f"Unknown cmd: {cmd}"})


if __name__ == "__main__":
    main()
