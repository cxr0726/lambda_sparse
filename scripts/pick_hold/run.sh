#!/usr/bin/env bash
# Closed-loop resets come from PartyMimic's independent 50-layout panel.
set -euo pipefail

action=${1:-check}
if (( $# )); then shift; fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cfg="$root/configs/lambda0/posttrain/partymimic_pick_hold/sparse5_midtrain100k_lora_r32.train.json"

# Make paths absolute before changing cwd. Resolving a Python symlink would bypass its venv.
pick_hold_path() {
    if [[ $1 == /* ]]; then printf '%s\n' "$1"; else printf '%s/%s\n' "$PWD" "$1"; fi
}
pm=${PICK_HOLD_PARTYMIMIC_ROOT:-}
if [[ -z $pm ]]; then
    pm="$(dirname -- "$root")/partymimic_sparse"
    if [[ ! -f "$pm/tools/eval/eval_pick_hold_vla.py" ]]; then
        pm="$(dirname -- "$root")/PartyMimic"
    fi
fi
pm=$(pick_hold_path "$pm")
ol_python=$(pick_hold_path "${PICK_HOLD_OPENLAMBDA_PYTHON:-$root/.venv/bin/python}")
pm_python=$(pick_hold_path "${PICK_HOLD_PARTYMIMIC_PYTHON:-$pm/.venv/bin/python}")
runtime=$(pick_hold_path "${PICK_HOLD_RUNTIME_ROOT:-$pm}")
data=$(pick_hold_path "${PICK_HOLD_DATA_ROOT:-$root/data/pick_and_hold_480}")
bundle="$data/pick_hold_480_bundle"
export PICK_HOLD_OPENLAMBDA_ROOT="$root" PICK_HOLD_PARTYMIMIC_ROOT="$pm"
export PICK_HOLD_OPENLAMBDA_PYTHON="$ol_python" PICK_HOLD_PARTYMIMIC_PYTHON="$pm_python"
export PICK_HOLD_RUNTIME_ROOT="$runtime" PICK_HOLD_DATA_ROOT="$data" L9_OPENLAMBDA_PYTHON="$ol_python"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=297 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL="${MUJOCO_GL:-egl}"

launch=("$ol_python" -m lambda0 train --config "$cfg" --data "$bundle" --data-root "$data")
if [[ -n ${PICK_HOLD_OUTPUT:-} ]]; then
    launch+=(--output "$(pick_hold_path "$PICK_HOLD_OUTPUT")")
fi
evaluate=("$pm_python" -u "$pm/tools/eval/eval_pick_hold_vla.py" --openlambda-root "$root" --data-root "$data")
case "$action" in
    check)
        "${launch[@]}" "$@" --check-only
        "$ol_python" "$root/scripts/pick_hold/check_data.py" --data-root "$data"
        enabled=1
        for arg in "$@"; do
            case "$arg" in
                --no-pick-hold-checkpoint-eval) enabled=0 ;;
                --pick-hold-checkpoint-eval) enabled=1 ;;
            esac
        done
        if (( ! enabled )); then exit 0; fi
        cd -- "$pm"
        PYTHONPATH="$pm/src" exec "${evaluate[@]}" --check-bundle "$bundle"
        ;;
    train|resume)
        resume=none
        if [[ $action == resume ]]; then resume=auto; fi
        exec "${launch[@]}" "$@" --resume "$resume"
        ;;
    eval)
        checkpoint=$(cd -- "${1:?Pass a checkpoint directory}" && pwd -P)
        shift
        cd -- "$pm"
        PYTHONPATH="$pm/src" exec "${evaluate[@]}" --model "$checkpoint" \
            --output "$(dirname -- "$checkpoint")/vla_eval" --protocol strict25 --max-steps 650 \
            --device "${PICK_HOLD_EVAL_DEVICE:-cuda:0}" "$@"
        ;;
    *)
        echo "Use check, train, resume or eval CKPT" >&2
        exit 2
        ;;
esac
