#!/usr/bin/env bash
set -euo pipefail
runtime_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_command="${ISAAC_PYTHON:-python3}"
if [[ ! -x "$python_command" ]] && ! command -v "$python_command" >/dev/null 2>&1; then
  printf 'Set ISAAC_PYTHON to the Python executable or python.sh from your Isaac Sim 6.1 environment.\n' >&2
  exit 2
fi
export ISAACLAB_PATH="$runtime_dir/vendor/IsaacLab"
package_pythonpath="$runtime_dir"
for package_dir in "$ISAACLAB_PATH"/source/*; do
  [[ -d "$package_dir" ]] && package_pythonpath="$package_pythonpath:$package_dir"
done
export PYTHONPATH="$package_pythonpath${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
export OMNI_KIT_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
if [[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
fi
if [[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"
fi
# Match the working Linux launcher without assuming a venv installation path.
libgomp_path="$("$python_command" -c 'import importlib.util,pathlib; s=importlib.util.find_spec("torch"); print(pathlib.Path(s.origin).parent/"lib/libgomp.so.1" if s and s.origin else "")' 2>/dev/null || true)"
if [[ -f "$libgomp_path" ]]; then
  export LD_PRELOAD="$libgomp_path${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec "$python_command" "$runtime_dir/portable_launch.py" "$@"
