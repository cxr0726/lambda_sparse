"""Run PartyMimic synchronously from a published checkpoint in isolated processes."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import torch

# Keep the distributed wait longer than the bounded rank-zero job.
EVAL_TIMEOUT = 2 * 60 * 60


def _launch(checkpoint: Path, output: Path, device: str) -> None:
    env = os.environ.copy()
    root = (
        Path.cwd()
        if Path("scripts/sparse5_eval_worker.py").is_file()
        else Path(__file__).resolve().parents[3]
    )
    project = Path(env.get("L9_OPENLAMBDA_ROOT", root)).resolve()
    pm = Path(env.get("L9_PARTYMIMIC_ROOT", project.parent / "PartyMimic")).resolve()
    # Popen changes cwd to PartyMimic. Keep relative overrides anchored to the
    # training directory, without dereferencing the venv's Python symlink.
    python = Path(env.get("L9_PARTYMIMIC_PYTHON", pm / ".venv/bin/python")).absolute()
    if env.get("L9_RUNTIME_ROOT"):
        env["L9_RUNTIME_ROOT"] = str(Path(env["L9_RUNTIME_ROOT"]).expanduser().resolve())
    script = pm / "tools/eval/eval_l9_checkpoint.py"
    for path in (python, script, project / "scripts/sparse5_eval_worker.py"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing L-9 eval dependency: {path}")
    # Preserve CUDA_VISIBLE_DEVICES but never let either child join the training group.
    for key in list(env):
        if key in {
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "GROUP_RANK",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
        } or key.startswith(("TORCHELASTIC_", "ACCELERATE_")):
            del env[key]
    env.update(
        L9_OPENLAMBDA_PYTHON=sys.executable,
        PYTHONPATH=str(pm / "src"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
    )
    env.setdefault("MUJOCO_GL", "egl")
    cmd = [
        str(python),
        "-u",
        str(script),
        "--model",
        str(checkpoint),
        "--output",
        str(output),
        "--openlambda-root",
        str(project),
        "--device",
        env.get("L9_EVAL_DEVICE", device),
    ]
    with (
        (output / checkpoint.name / "runner.log").open("a", encoding="utf-8") as log,
        subprocess.Popen(
            cmd, cwd=pm, env=env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT
        ) as proc,
    ):
        try:
            status = proc.wait(timeout=EVAL_TIMEOUT)
        except BaseException:
            # Also terminate the GPU worker on timeout or Ctrl-C.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
        if status:
            raise subprocess.CalledProcessError(status, cmd)


def evaluate_saved_checkpoint(accelerator, checkpoint: Path, output_dir: Path, logger) -> None:
    """Block all training ranks. Infrastructure errors leave a retryable checkpoint."""
    accelerator.wait_for_everyone()
    try:
        if not accelerator.is_main_process:
            return
        checkpoint = checkpoint.resolve()
        output = output_dir.resolve() / "vla_eval"
        directory = output / checkpoint.name
        directory.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Pausing training for L-9 train rollouts at %s. Follow %s", checkpoint, output / "eval.log"
        )
        if accelerator.device.type == "cuda":
            torch.cuda.empty_cache()
        _launch(checkpoint, output, str(accelerator.device))
        summary = (directory / "summary.json").read_text(encoding="utf-8")
        logger.info("L-9 %s complete: %s", checkpoint.name, summary)
    except Exception as exc:
        logger.exception(
            "L-9 evaluation failed for %s. Check vla_eval/%s/runner.log. Continuing training.",
            checkpoint,
            checkpoint.name,
        )
        try:
            with (output_dir / "vla_eval/eval.log").open("a", encoding="utf-8") as log:
                print(f"INCOMPLETE {checkpoint.name} | {exc} | continuing training", file=log)
        except OSError:
            logger.exception("Could not append L-9 failure to eval.log")
    finally:
        accelerator.wait_for_everyone()
