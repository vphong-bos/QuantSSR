#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CUSTOM_ROOT="${OPENMMLAB_CUSTOM_ROOT:-${REPO_ROOT}/custom_openmmlab}"
MMCV_DST="${CUSTOM_ROOT}/mmcv-1.7.2-custom"
MMDET_DST="${CUSTOM_ROOT}/mmdet-2.26.0-custom"

MMCV_GIT_DEFAULT="https://github.com/open-mmlab/mmcv.git"
MMDET_GIT_DEFAULT="https://github.com/open-mmlab/mmdetection.git"
MMCV_GIT_REF="${OPENMMLAB_MMCV_GIT_REF:-v1.7.2}"
MMDET_GIT_REF="${OPENMMLAB_MMDET_GIT_REF:-v2.26.0}"

copy_tree() {
    local src="$1"
    local dst="$2"

    rm -rf "${dst}"
    mkdir -p "${dst}"

    if command -v rsync >/dev/null 2>&1; then
        rsync -a --delete "${src}/" "${dst}/"
    else
        cp -a "${src}/." "${dst}/"
    fi
}

clone_git_ref() {
    local git_repo="$1"
    local git_ref="$2"
    local dst="$3"

    rm -rf "${dst}"
    git clone --depth 1 --branch "${git_ref}" "${git_repo}" "${dst}"
    rm -rf "${dst}/.git"
}

if [[ -n "${OPENMMLAB_SRC_ROOT:-}" ]]; then
    if [[ ! -d "${OPENMMLAB_SRC_ROOT}/mmcv" || ! -d "${OPENMMLAB_SRC_ROOT}/mmdet" ]]; then
        echo "[ERROR] OPENMMLAB_SRC_ROOT must contain clean mmcv/ and mmdet/ source trees."
        exit 1
    fi

    echo "Copying clean OpenMMLab sources from ${OPENMMLAB_SRC_ROOT}"
    copy_tree "${OPENMMLAB_SRC_ROOT}/mmcv" "${MMCV_DST}"
    copy_tree "${OPENMMLAB_SRC_ROOT}/mmdet" "${MMDET_DST}"
else
    MMCV_GIT_REPO="${OPENMMLAB_MMCV_GIT_REPO:-${MMCV_GIT_DEFAULT}}"
    MMDET_GIT_REPO="${OPENMMLAB_MMDET_GIT_REPO:-${MMDET_GIT_DEFAULT}}"

    echo "Cloning clean mmcv ${MMCV_GIT_REF} from ${MMCV_GIT_REPO}"
    clone_git_ref "${MMCV_GIT_REPO}" "${MMCV_GIT_REF}" "${MMCV_DST}"
    echo "Cloning clean mmdet ${MMDET_GIT_REF} from ${MMDET_GIT_REPO}"
    clone_git_ref "${MMDET_GIT_REPO}" "${MMDET_GIT_REF}" "${MMDET_DST}"
fi

echo "Prepared clean OpenMMLab sources:"
echo "  mmcv  -> ${MMCV_DST}"
echo "  mmdet -> ${MMDET_DST}"
