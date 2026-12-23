#!/usr/bin/env bash
# T2_DATA_ROOT contains the sibling directories t2_120 and t2_120_bundle.
set -euo pipefail

caller=$PWD
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cfg="$root/configs/lambda0/posttrain/partymimic_t2/sparse5_midtrain100k_lora_r32.train.json"
action=${1:-check}
if (( $# )); then shift; fi

# Keep caller-relative overrides meaningful when the two programs change cwd.
# Do not dereference a venv's Python symlink.
t2_absolute_path() {
    if [[ $1 == /* ]]; then printf '%s\n' "$1"; else printf '%s/%s\n' "$caller" "$1"; fi
}

pm=${T2_PARTYMIMIC_ROOT:-}
if [[ -z $pm ]]; then
    pm="$(dirname -- "$root")/partymimic_sparse"
    alternate="$(dirname -- "$root")/PartyMimic"
    if [[ ! -d $pm || ( ! -f "$pm/tools/eval/eval_t2_vla.py" && -f "$alternate/tools/eval/eval_t2_vla.py" ) ]]; then
        pm=$alternate
    fi
fi
pm=$(t2_absolute_path "$pm")
ol_python=$(t2_absolute_path "${T2_OPENLAMBDA_PYTHON:-$root/.venv/bin/python}")
pm_python=$(t2_absolute_path "${T2_PARTYMIMIC_PYTHON:-$pm/.venv/bin/python}")
data_root=$(t2_absolute_path "${T2_DATA_ROOT:-$root/data/t2_v1}")
bundle="$data_root/t2_120_bundle"
export T2_OPENLAMBDA_ROOT="$root" T2_PARTYMIMIC_ROOT="$pm"
export T2_OPENLAMBDA_PYTHON="$ol_python" T2_PARTYMIMIC_PYTHON="$pm_python"
export L9_OPENLAMBDA_PYTHON="$ol_python"
if [[ -n ${T2_MANIFEST:-} ]]; then
    T2_MANIFEST=$(t2_absolute_path "$T2_MANIFEST")
    export T2_MANIFEST
fi
export PYTHONPATH="$pm/src" PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

settings=$("$ol_python" - "$cfg" <<'PY'
import json
import sys
from pathlib import Path

cfg = Path(sys.argv[1])
config = json.loads(cfg.read_text())
print(config["seed"])
print((cfg.parent / config["output"]).resolve())
print(int(config["training"].get("t2_checkpoint_eval", False)))
PY
)
mapfile -t fields <<< "$settings"
export PYTHONHASHSEED="${fields[0]}"
output=$(t2_absolute_path "${T2_OUTPUT:-${fields[1]}}")
launch=("$ol_python" -m lambda0 train --config "$cfg" --data "$bundle" --data-root "$data_root" --output "$output")
evaluate=("$pm_python" -u "$pm/tools/eval/eval_t2_vla.py" --openlambda-root "$root")

case "$action" in
    prepare)
        if [[ -f "$bundle/manifest.json" ]]; then
            printf 'Keeping existing T2 bundle %s\n' "$bundle"
            exit 0
        fi
        if [[ -e $bundle || -L $bundle ]]; then
            printf 'Incomplete bundle already exists at %s\n' "$bundle" >&2
            exit 1
        fi
        exec "$ol_python" -m lambda0 prepare --seed "$PYTHONHASHSEED" \
            --source-config "$data_root/t2_120/meta/prepare_source.json" \
            --data-root "$data_root" --output "$bundle"
        ;;
    check)
        "${launch[@]}" "$@" --check-only
        "$ol_python" - "$data_root" "$bundle" <<'PY'
import json
import sys
from pathlib import Path
import pyarrow.parquet as pq

root, bundle = map(Path, sys.argv[1:])
for split in ("train", "validation"):
    meta = json.loads((bundle / split / "huscale_t2_sparse5.json").read_text())
    frames = 0
    for row in meta["datalist"]:
        i = row["episode_index"]
        fmt = dict(episode_index=i, episode_chunk=i // meta["chunks_size"], video_key=meta["video_key"])
        directory = root / meta["root_path"]
        table = directory / meta["data_path"].format(**fmt)
        video = directory / meta["video_path"].format(**fmt)
        if not video.is_file() or not video.stat().st_size or pq.read_metadata(table).num_rows != row["length"]:
            raise ValueError(f"Incomplete T2 episode {i}: {table}, {video}")
        frames += row["length"]
    print(f"{split}: {len(meta['datalist'])} episodes, {frames} frames")
PY
        enabled=${fields[2]}
        for arg in "$@"; do
            case "$arg" in
                --no-t2-checkpoint-eval) enabled=0 ;;
                --t2-checkpoint-eval) enabled=1 ;;
            esac
        done
        if [[ $enabled == 1 ]]; then
            cd -- "$pm"
            exec "${evaluate[@]}" --check-bundle "$bundle"
        fi
        ;;
    train)
        # The trainer refuses nonempty output directories with --resume none.
        exec "${launch[@]}" "$@" --resume none
        ;;
    resume)
        exec "${launch[@]}" "$@" --resume auto
        ;;
    eval|test)
        checkpoint=$(cd -- "${1:?Pass a checkpoint directory}" && pwd -P)
        shift
        if [[ $action == eval ]]; then
            panel=(--groups val,train --limit 12)
        else
            panel=(--groups unseen --limit 0)
        fi
        cd -- "$pm"
        exec "${evaluate[@]}" --model "$checkpoint" --output "$(dirname -- "$checkpoint")/vla_$action" \
            "${panel[@]}" --device "${T2_EVAL_DEVICE:-cuda:0}" "$@"
        ;;
    *)
        echo "Use prepare, check, train, resume, eval CKPT or test CKPT" >&2
        exit 2
        ;;
esac
