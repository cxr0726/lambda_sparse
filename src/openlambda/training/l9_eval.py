"""Run PartyMimic synchronously from a published checkpoint in isolated processes."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import torch

# Keep the distributed wait longer than the bounded rank-zero job.
EVAL_TIMEOUT = 2 * 60 * 60


def rtc_eval_options(task: str, maximum: int) -> dict[str, str]:
    """Expose inherited protocol overrides in the preflight and training logs."""
    prefix = task.upper()
    protocol = os.getenv(f"{prefix}_EVAL_PROTOCOL", "rtc_sync")
    if protocol not in ("strict25", "legacy15", "rtc_sync", "rtc_async"):
        raise ValueError(f"Unknown {prefix}_EVAL_PROTOCOL={protocol!r}")
    backend = os.getenv("L9_ACTION_BACKEND", "combined")
    if backend not in ("eager", "cudagraph", "combined"):
        raise ValueError(f"Unknown L9_ACTION_BACKEND={backend!r}")
    if protocol in ("rtc_sync", "rtc_async"):
        delay = int(os.getenv(f"{prefix}_RTC_SIM_DELAY", "7" if protocol == "rtc_async" else "0"))
        lock = int(os.getenv(f"{prefix}_RTC_LOCK_BUFFER", "10"))
        if delay + lock > maximum:
            raise ValueError(
                f"{prefix} eval prefix {delay + lock} exceeds trained maximum {maximum}. "
                f"Set {prefix}_RTC_LOCK_BUFFER or {prefix}_RTC_SIM_DELAY before training."
            )
    return {"protocol": protocol, "backend": backend}


def evaluation_paths(task: str, *, data_root=None) -> dict[str, Path]:
    """Resolve and check both projects before the simulator changes directories."""
    if task not in ("l9", "t2", "pick_hold"):
        raise ValueError(f"Unknown checkpoint evaluation task {task!r}")
    env = os.environ
    prefix = task.upper()
    root = (
        Path.cwd()
        if Path("scripts/sparse5_eval_worker.py").is_file()
        else Path(__file__).resolve().parents[3]
    )

    def location(key, default):
        # A previous L9 launcher may have exported paths to a different checkout.
        return Path(env.get(f"{prefix}_{key}") or default).expanduser()

    project = location("OPENLAMBDA_ROOT", root).resolve()
    default_pm = project.parent / "PartyMimic"
    if (task != "l9" or not default_pm.is_dir()) and (project.parent / "partymimic_sparse").is_dir():
        default_pm = project.parent / "partymimic_sparse"
    pm = location("PARTYMIMIC_ROOT", default_pm).resolve()
    # Never resolve the venv's Python symlink to the base interpreter.
    python = location("PARTYMIMIC_PYTHON", pm / ".venv/bin/python").absolute()
    script = "eval_l9_checkpoint.py" if task == "l9" else f"eval_{task}_vla.py"
    paths = {
        "openlambda_root": project,
        "partymimic_root": pm,
        "partymimic_python": python,
        "script": pm / "tools/eval" / script,
        "worker": project / "scripts/sparse5_eval_worker.py",
    }
    if task in ("t2", "pick_hold"):
        paths["runtime_root"] = location("RUNTIME_ROOT", pm).resolve()
        paths["openlambda_python"] = location("OPENLAMBDA_PYTHON", sys.executable).absolute()
    if task == "t2":
        paths["manifest"] = Path(
            env.get("T2_MANIFEST", pm / "manifests/huscale_t2_eval.json")
        ).expanduser().resolve()
    if task == "pick_hold":
        # The trainer's data root wins over inherited launcher settings.
        paths["data_root"] = Path(
            data_root or location("DATA_ROOT", project / "data/pick_and_hold_480")
        ).expanduser().resolve()
        paths["eval_root"] = paths["data_root"] / "pick_hold_480/meta/eval"
        if not paths["eval_root"].is_dir():
            raise FileNotFoundError(f"Missing Pick-and-Hold evaluation prefixes: {paths['eval_root']}")
    for key, path in paths.items():
        if not key.endswith("_root") and not path.is_file():
            raise FileNotFoundError(f"Missing {prefix} eval dependency: {path}")
    return paths


def _launch(checkpoint: Path, output: Path, device: str, *, task="l9", data_root=None) -> None:
    env = os.environ.copy()
    paths = evaluation_paths(task, data_root=data_root)
    project, pm = paths["openlambda_root"], paths["partymimic_root"]
    python, script = paths["partymimic_python"], paths["script"]
    if task == "l9" and env.get("L9_RUNTIME_ROOT"):
        env["L9_RUNTIME_ROOT"] = str(Path(env["L9_RUNTIME_ROOT"]).expanduser().resolve())
    if task in ("t2", "pick_hold"):
        for key in ("openlambda_root", "partymimic_root", "runtime_root", "openlambda_python",
                    "manifest" if task == "t2" else "data_root"):
            env[f"{task.upper()}_{key.upper()}"] = str(paths[key])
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
        L9_OPENLAMBDA_PYTHON=str(paths.get("openlambda_python", sys.executable)),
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
        env.get(f"{task.upper()}_EVAL_DEVICE", device),
    ]
    state_path = checkpoint / "state.json"
    if task == "pick_hold":
        cmd.extend(["--data-root", str(paths["data_root"]), "--protocol", "strict25"])
    elif state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("rtc_max_delay", 0) > 0:
            # Make the protocol explicit so older simulator checkouts fail loudly.
            # Both task clients use the same Sparse5 worker/backend selector.
            options = rtc_eval_options(task, state["rtc_max_delay"])
            env["L9_ACTION_BACKEND"] = options["backend"]
            cmd.extend(["--protocol", options["protocol"]])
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


def evaluate_saved_checkpoint(
    accelerator, checkpoint: Path, output_dir: Path, logger, *, task="l9", data_root=None
) -> None:
    """Block all training ranks. Infrastructure errors leave a retryable checkpoint."""
    label = "L-9" if task == "l9" else task.upper()
    accelerator.wait_for_everyone()
    try:
        if not accelerator.is_main_process:
            return
        checkpoint = checkpoint.resolve()
        output = output_dir.resolve() / "vla_eval"
        directory = output / checkpoint.name
        directory.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Pausing training for %s rollouts at %s. Follow %s", label, checkpoint, output / "eval.log"
        )
        if accelerator.device.type == "cuda":
            torch.cuda.empty_cache()
        _launch(checkpoint, output, str(accelerator.device), task=task, data_root=data_root)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        logger.info("%s %s complete: %s", label, checkpoint.name, summary)
    except Exception as exc:
        logger.exception(
            "%s evaluation failed for %s. Check vla_eval/%s/runner.log. Continuing training.",
            label,
            checkpoint,
            checkpoint.name,
        )
        try:
            with (output_dir / "vla_eval/eval.log").open("a", encoding="utf-8") as log:
                print(f"INCOMPLETE {checkpoint.name} | {exc} | continuing training", file=log)
        except OSError:
            logger.exception("Could not append %s failure to eval.log", label)
    finally:
        accelerator.wait_for_everyone()
