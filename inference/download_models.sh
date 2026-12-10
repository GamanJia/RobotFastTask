#!/usr/bin/env bash
# 从 HuggingFace (datasets/GamanJia/FastTask) 下载最新真机模型权重并校验 SHA-256
# 用法:
#   bash inference/download_models.sh          # 下载全部三任务权重 + subgoal_lut
#   bash inference/download_models.sh soft     # 只下 V3 薄软包 + subgoal_lut
#   bash inference/download_models.sh hard     # 只下 V3 薄硬盒 + subgoal_lut
#   bash inference/download_models.sh cloth    # 只下展衣双专家 + subgoal_lut
#
# 国内环境免代理加速示例:
#   HF_ENDPOINT=https://hf-mirror.com HF_HUB_ENABLE_HF_TRANSFER=1 bash inference/download_models.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${REPO_ROOT}/models"
HF_REPO="GamanJia/FastTask"
TARGET="${1:-all}"

if command -v hf >/dev/null 2>&1; then
  DL_CMD=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  DL_CMD=(huggingface-cli download)
else
  echo "未找到 hf / huggingface-cli 命令，请先安装: pip install -U huggingface_hub hf_transfer" >&2
  exit 1
fi

case "${TARGET}" in
  all)
    echo "开始下载全部最新权重和指令向量到 ${MODELS_DIR} ..."
    "${DL_CMD[@]}" "${HF_REPO}" --repo-type dataset --local-dir "${MODELS_DIR}"
    (cd "${MODELS_DIR}" && sha256sum -c SHA256SUMS.txt)
    ;;
  soft)
    echo "开始下载 V3 薄软包权重与指令向量 ..."
    "${DL_CMD[@]}" "${HF_REPO}" --repo-type dataset --local-dir "${MODELS_DIR}" \
      --include "soft_parcel/*" "subgoal_lut/*" "visual_jev_2b_v22/*" "SHA256SUMS.txt"
    (cd "${MODELS_DIR}" && grep -E "  (soft_parcel|visual_jev_2b_v22)/" SHA256SUMS.txt | sha256sum -c -)
    ;;
  hard)
    echo "开始下载 V3 薄硬盒权重与指令向量 ..."
    "${DL_CMD[@]}" "${HF_REPO}" --repo-type dataset --local-dir "${MODELS_DIR}" \
      --include "hard_parcel/*" "subgoal_lut/*" "visual_jev_2b_v22/*" "SHA256SUMS.txt"
    (cd "${MODELS_DIR}" && grep -E "  (hard_parcel|visual_jev_2b_v22)/" SHA256SUMS.txt | sha256sum -c -)
    ;;
  cloth)
    echo "开始下载展衣双专家权重与指令向量 ..."
    "${DL_CMD[@]}" "${HF_REPO}" --repo-type dataset --local-dir "${MODELS_DIR}" \
      --include "cloth/*" "subgoal_lut/*" "visual_jev_2b_v22/*" "SHA256SUMS.txt"
    (cd "${MODELS_DIR}" && grep -E "  (cloth|visual_jev_2b_v22)/" SHA256SUMS.txt | sha256sum -c -)
    ;;
  *)
    echo "未知参数: ${TARGET}（可选: all | soft | hard | cloth）" >&2
    exit 1
    ;;
esac

echo "下载与 SHA-256 校验全部通过。"
