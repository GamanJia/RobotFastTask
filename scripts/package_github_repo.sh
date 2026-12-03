#!/usr/bin/env bash
# ==============================================================================
# Safe, read-only GitHub repository packager for /data1/zw/robotics/llj
# - Does NOT create .git inside the live workspace (zero impact on active GPU runs)
# - Exports only clean source code, configs, patches, manifests, and docs per .gitignore
# - Audits total repo size, large files (>2 MB), and secret/password patterns
# - Initializes a clean standalone Git repo (main branch) ready to push to GitHub
# ==============================================================================
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-/data1/zw/robotics/llj_github_ready}"
TAR_OUT="${2:-}"

echo "[1/5] Preparing clean GitHub staging directory: ${OUT_DIR}"
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

# Use a temporary git index inside OUT_DIR? Better: copy .gitignore and use python/rsync/git-check-ignore
# We leverage git check-ignore in a tiny temp git dir WITHOUT creating .git inside SRC_DIR!
TMP_GIT="$(mktemp -d)"
trap 'rm -rf "${TMP_GIT}"' EXIT
git init -q "${TMP_GIT}"
cp "${SRC_DIR}/.gitignore" "${TMP_GIT}/.gitignore"

python3 - "${SRC_DIR}" "${OUT_DIR}" "${TMP_GIT}" <<'PY'
import os, shutil, subprocess, sys
from pathlib import Path

src = Path(sys.argv[1]).resolve()
dst = Path(sys.argv[2]).resolve()
tmp_git = Path(sys.argv[3]).resolve()

# Fast directory-level pruning matching .gitignore so we never descend into TB-scale datasets/runs/venvs
PRUNE_DIRS = {
    ".git", ".cache", ".config", ".logs", ".packages", ".tmp", ".venv-isaac61", ".venvs",
    "__pycache__", ".pytest_cache", ".mypy_cache", "wandb", "models",
    "runs", "datasets", "jev_dataset", "assets", "releases", "third_party", "env",
    "evaluation", "ur3_cov65_20261127", "fullparameter", "ur3_tda_sa_20261126",
    "ur3_dit_fm_20261128", "ur3_phase2_leadc_20261129", "cloth_coverage_20261201",
    "data_acceptance", "diagnostics", "history", "project_cleanup_20261116",
    "report_20261130", "handoff_astra_20261202", "textures", "vendor",
    "legacy_qjl_raw_20261102", "hard_parcel_v2", "soft_parcel_v2", "visual_jev_3task_v2",
}

candidates = []
for root, dirs, files in os.walk(src, followlinks=False):
    rel_root = Path(root).relative_to(src)
    rel_str = rel_root.as_posix()

    # Prune heavy/excluded subtrees immediately
    kept_dirs = []
    for d in sorted(dirs):
        p = Path(root) / d
        if p.is_symlink():
            continue
        if d in PRUNE_DIRS or d.startswith(".venv") or d.startswith("_sim_work") or d.startswith("fingertip-batches") or d.startswith("real-setup"):
            continue
        # Inside data/cloth_unified_v1, keep only splits/
        if rel_str == "data/cloth_unified_v1" and d != "splits":
            continue
        # Inside handoff/data, prune everything
        if rel_str == "20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff" and d == "data":
            continue
        # Inside imagewam_20261127 and visual_jev_20261130, prune all output subdirs
        if rel_str in (
            "20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/imagewam_20261127",
            "20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/visual_jev_20261130",
        ):
            continue
        kept_dirs.append(d)
    dirs[:] = kept_dirs

    for f in sorted(files):
        fp = Path(root) / f
        if fp.is_symlink():
            continue
        rel_f = (rel_root / f).as_posix() if rel_str != "." else f
        candidates.append(rel_f)

# Filter via actual git check-ignore against .gitignore
proc = subprocess.run(
    ["git", "-C", str(tmp_git), "check-ignore", "--stdin", "-z"],
    input=("\0".join(candidates) + "\0").encode("utf-8"),
    stdout=subprocess.PIPE,
    check=False,
)
ignored = set(x for x in proc.stdout.decode("utf-8", errors="ignore").split("\0") if x)

copied = 0
total_bytes = 0
large_files = []
for rel_f in candidates:
    if rel_f in ignored:
        continue
    sp = src / rel_f
    dp = dst / rel_f
    dp.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sp, dp)
    sz = sp.stat().st_size
    total_bytes += sz
    copied += 1
    if sz > 2 * 1024 * 1024:
        large_files.append((sz, rel_f))

print(f"Exported {copied} files ({total_bytes / (1024*1024):.2f} MiB)")
if large_files:
    print("WARNING — files > 2 MiB:")
    for sz, rf in sorted(large_files, reverse=True):
        print(f"  {sz/(1024*1024):.2f} MiB  {rf}")
PY

echo "[2/5] Auditing for accidental credentials / passwords..."
SECRET_HITS=$(grep -rnI --exclude="package_github_repo.sh" -E "(PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|密码[：:]|passwd[[:space:]]*[:=])" "${OUT_DIR}" || true)
if [ -n "${SECRET_HITS}" ]; then
  echo "ERROR: Potential credential hit found in exported files:" >&2
  echo "${SECRET_HITS}" >&2
  exit 1
fi
echo "Secret scan: PASS (0 hits)"

echo "[3/5] Checking max file size (< 5 MiB)..."
BIG_FILES=$(find "${OUT_DIR}" -type f -size +5M || true)
if [ -n "${BIG_FILES}" ]; then
  echo "WARNING: Files > 5 MiB present:"
  echo "${BIG_FILES}"
else
  echo "Large-file check: PASS (0 files > 5 MiB)"
fi

echo "[4/5] Initializing clean standalone Git repository (branch: main)..."
git -C "${OUT_DIR}" init -q -b main
git -C "${OUT_DIR}" add -A
git -C "${OUT_DIR}" -c user.name="UR3 Conveyor Team" -c user.email="team@ur3-conveyor.local" \
  commit -q -m "chore: package UR3 dual-arm conveyor tri-task repo (2026-12-03)"

FILE_COUNT=$(git -C "${OUT_DIR}" ls-files | wc -l)
REPO_SIZE=$(du -sh "${OUT_DIR}" | awk '{print $1}')
echo "Git commit ready: ${FILE_COUNT} tracked files, total size ${REPO_SIZE} (including .git)"

if [ -n "${TAR_OUT}" ]; then
  echo "[5/5] Creating tarball: ${TAR_OUT}"
  tar -czf "${TAR_OUT}" -C "$(dirname "${OUT_DIR}")" "$(basename "${OUT_DIR}")"
  ls -lh "${TAR_OUT}"
else
  echo "[5/5] Skipping tarball (pass optional 2nd arg to create .tar.gz)."
fi

echo ""
echo "=== DONE! Ready to push to GitHub ==="
echo "cd ${OUT_DIR}"
echo "git remote add origin <YOUR_GITHUB_REPO_URL>"
echo "git push -u origin main"
