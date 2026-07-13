#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_ROOT="${REPO_ROOT}/patches/openmmlab"
CUSTOM_ROOT="${OPENMMLAB_CUSTOM_ROOT:-${REPO_ROOT}/custom_openmmlab}"
MMCV_DST="${CUSTOM_ROOT}/mmcv-1.7.2-custom"
MMDET_DST="${CUSTOM_ROOT}/mmdet-2.26.0-custom"

MMCV_GIT_DEFAULT="${REPO_ROOT}/../QuantizedSSR/mmcv-1.7.2-custom"
MMDET_GIT_DEFAULT="${REPO_ROOT}/../QuantizedSSR/mmdet-2.26.0-custom"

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

export_git_head() {
    local git_repo="$1"
    local dst="$2"

    rm -rf "${dst}"
    mkdir -p "${dst}"
    git -C "${git_repo}" archive --format=tar HEAD | tar -xf - -C "${dst}"
}

apply_patch_file() {
    local dst="$1"
    local patch_file="$2"

    patch --forward -p1 -d "${dst}" < "${patch_file}"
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

    if [[ ! -d "${MMCV_GIT_REPO}/.git" || ! -d "${MMDET_GIT_REPO}/.git" ]]; then
        echo "[ERROR] No clean source root was provided and the fallback git repos were not found."
        echo "        Set OPENMMLAB_SRC_ROOT=/path/to/clean/openmmlab"
        echo "        or provide OPENMMLAB_MMCV_GIT_REPO / OPENMMLAB_MMDET_GIT_REPO."
        exit 1
    fi

    echo "Exporting clean mmcv HEAD from ${MMCV_GIT_REPO}"
    export_git_head "${MMCV_GIT_REPO}" "${MMCV_DST}"
    echo "Exporting clean mmdet HEAD from ${MMDET_GIT_REPO}"
    export_git_head "${MMDET_GIT_REPO}" "${MMDET_DST}"
fi

echo "Applying QuantSSR OpenMMLab patches"
apply_patch_file "${MMCV_DST}" "${PATCH_ROOT}/mmcv-1.7.2.patch"
apply_patch_file "${MMDET_DST}" "${PATCH_ROOT}/mmdet-2.26.0.patch"

echo "Prepared patched sources:"
echo "  mmcv  -> ${MMCV_DST}"
echo "  mmdet -> ${MMDET_DST}"
