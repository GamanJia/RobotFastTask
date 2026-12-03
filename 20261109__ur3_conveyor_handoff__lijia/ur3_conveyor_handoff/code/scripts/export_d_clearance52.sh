#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
export http_proxy=http://10.242.0.218:7897 https_proxy=http://10.242.0.218:7897
export PATH="$PWD/env/local/bin:$PATH"
batch=runs/fast_manipulation/e15d/11-11_clearance
simulation_python="$PWD/.venvs/isaac61/bin/python"
dataset_python="$PWD/.venvs/pi05_train/bin/python"
manifest="$batch/short52_manifest.json"
splits="$batch/short52_splits"

until "$simulation_python" code/tools/prepare_d_short_pilot.py --batch "$batch" --count 52 --count-only; do
    sleep 30
done
"$simulation_python" code/tools/prepare_d_short_pilot.py --batch "$batch" --count 52 --output "$manifest"
"$simulation_python" code/tools/split_c_manifest.py "$manifest" --output "$splits"
for partition in train validation; do
    destination="$PWD/data/lerobot/d_clearance52_20261111_$partition"
    "$dataset_python" code/tools/convert_c_lerobot.py --manifest "$splits/$partition.json" \
        --output "$destination" --repo-id "local/d_clearance52_20261111_$partition"
    "$dataset_python" code/tools/validate_c_lerobot.py "$destination"
    "$dataset_python" code/tools/check_c_openpi_loader.py "$destination"
done
"$dataset_python" code/tools/check_c_openpi_model_inputs.py \
    --train data/lerobot/d_clearance52_20261111_train \
    --validation data/lerobot/d_clearance52_20261111_validation \
    --output data/lerobot/pi05_d_clearance52_20261111_assets
echo 'Corrected D52 export and pi0.5 input validation completed.'
