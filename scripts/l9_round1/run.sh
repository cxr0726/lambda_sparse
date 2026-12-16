#!/usr/bin/env bash
# Launch the checked-in experiment. No generated configs or training overrides.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
cfg=configs/lambda0/posttrain/partymimic_l9/sparse5_lora32_recovery_round1.train.json
export L9_OPENLAMBDA_ROOT="$PWD"
export L9_OPENLAMBDA_PYTHON="${L9_OPENLAMBDA_PYTHON:-$PWD/.venv/bin/python}"
export L9_PARTYMIMIC_ROOT="${L9_PARTYMIMIC_ROOT:-$(dirname "$PWD")/PartyMimic}"
export L9_PARTYMIMIC_PYTHON="${L9_PARTYMIMIC_PYTHON:-$L9_PARTYMIMIC_ROOT/.venv/bin/python}"
export PYTHONPATH="$L9_PARTYMIMIC_ROOT/src" PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ol="$L9_OPENLAMBDA_PYTHON"
launch=("$ol" -m lambda0 train --config "$cfg")
pm=("$L9_PARTYMIMIC_PYTHON" -u "$L9_PARTYMIMIC_ROOT/tools/eval/eval_l9_checkpoint.py")

# Diagnostics use the trainer's path convention, even when a populated output
# directory would prevent resolving a fresh training run. Hashing follows seed.
settings=$("$ol" - "$cfg" <<'PY'
import json
import sys
from pathlib import Path
from lambda0.runtime.paths import resolve_path

path = Path(sys.argv[1]).resolve()
config = json.loads(path.read_text())
print(config["seed"])
for key in ("model", "data", "data_root", "output"):
    print(resolve_path(config[key], path.parent))
print(int(config["training"]["l9_checkpoint_eval"]))
PY
)
mapfile -t fields <<<"$settings"
export PYTHONHASHSEED="${fields[0]}"
model=${fields[1]}
bundle=${fields[2]}
data_root=${fields[3]}
out=${fields[4]}
eval_enabled=${fields[5]}

case "${1:-check}" in
  train) exec "${launch[@]}" ;;
  resume) exec "${launch[@]}" --resume auto ;;
  check)
    "${launch[@]}" --check-only
    "$ol" scripts/check_sparse5_recovery.py --bundle "$bundle" --data-root "$data_root" \
      --reference-bundle "$model/data_bundle" --num-workers 2 --batches 8
    if [[ $eval_enabled == 1 ]]; then
      "${pm[@]}" --check-bundle "$bundle"
    fi ;;
  smoke) "${pm[@]}" --model "$model" --smoke --output "${out}_base" ;;
  base) "${pm[@]}" --model "$model" --output "${out}_base" ;;
  eval) "${pm[@]}" --model "${2:?Pass the checkpoint directory}" --output "$out/vla_eval" ;;
  final) "${pm[@]}" --model "${2:?Pass the checkpoint directory}" --groups unseen20 --output "${out}_unseen20" ;;
  *) echo "Use check, smoke, base, train, resume, eval CKPT or final CKPT" >&2; exit 2 ;;
esac
