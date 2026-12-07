#!/usr/bin/env bash
# 从 HuggingFace (datasets/GamanJia/FastTask) 下载真机模型权重并校验 SHA-256
# 用法:
#   bash inference/download_models.sh          # 下载全部三任务权重 + subgoal_lut
#   bash inference/download_models.sh soft     # 只下软袋主力/备选 + subgoal_lut
#   bash inference/download_models.sh cloth    # 只下展衣双专家 + subgoal_lut
#   bash inference/download_models.sh hard     # 只下硬盒 + subgoal_lut
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${REPO_ROOT}/models"
HF_REPO="GamanJia/FastTask"
TARGET="${1:-all}"

if ! command -v hf >/dev/null 2>&1; then
  echo "未找到 hf 命令，请先安装: pip install -U huggingface_hub" >&2
  exit 1
fi

case "${TARGET}" in
  all)
    echo "开始下载全部权重和指令向量到 ${MODELS_DIR} ..."
    hf download "${HF_REPO}" --repo-type dataset --local-dir "${MODELS_DIR}"
    (cd "${MODELS_DIR}" && sha256sum -c SHA256SUMS.txt)
    ;;
  soft)
    echo "开始下载软袋权重与指令向量 ..."
    hf download "${HF_REPO}" --repo-type dataset --local-dir "${MODELS_DIR}" \
      --include "soft_parcel/*" "subgoal_lut/*" "SHA256SUMS.txt"
    (cd "${MODELS_DIR}" && grep "^.*  soft_parcel/" SHA256SUMS.txt | sha256sum -c -)
    ;;
  cloth)
    echo "开始下载展衣权重与指令向量 ..."
    hf download "${HF_REPO}" --repo-type dataset --local-dir "${MODELS_DIR}" \
      --include "cloth/*" "subgoal_lut/*" "SHA256SUMS.txt"
    (cd "${MODELS_DIR}" && grep "^.*  cloth/" SHA256SUMS.txt | sha256sum -c -)
    ;;
  hard)
    echo "开始下载硬盒权重与指令向量 ..."
    hf download "${HF_REPO}" --repo-type dataset --local-dir "${MODELS_DIR}" \
      --include "hard_parcel/*" "subgoal_lut/*" "SHA256SUMS.txt"
    (cd "${MODELS_DIR}" && grep "^.*  hard_parcel/" SHA256SUMS.txt | sha256sum -c -)
    ;;
  *)
    echo "未知参数: ${TARGET}（可选: all | soft | cloth | hard）" >&2
    exit 1
    ;;
esac

echo "下载与校验完成。"
