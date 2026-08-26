#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/workspace/quant_pipeline/QuantSSR}"
SSR_DIR="${REPO_ROOT}/ssr"
DATASET_SRC="${DATASET_SRC:-/workspace/datasets/vuthanhphong/ssr-dataset/dataset}"
DATA_DIR="${SSR_DIR}/data"
DATASET_DST="${DATA_DIR}/dataset"
PY310_ENV="${REPO_ROOT}/py310_ssr"

OPENMMLAB_CUSTOM_ROOT="${OPENMMLAB_CUSTOM_ROOT:-${REPO_ROOT}/custom_openmmlab}"
OPENMMLAB_ARCHIVE_DIR="${OPENMMLAB_ARCHIVE_DIR:-${REPO_ROOT}}"
PATCH_ROOT="${PATCH_ROOT:-${REPO_ROOT}/patches/openmmlab}"

MMCV_CUSTOM_DIR="${OPENMMLAB_CUSTOM_ROOT}/mmcv-1.7.2-custom"
MMDET_CUSTOM_DIR="${OPENMMLAB_CUSTOM_ROOT}/mmdet-2.26.0-custom"
MMCV_PATCH="${PATCH_ROOT}/mmcv-1.7.2.patch"
MMDET_PATCH="${PATCH_ROOT}/mmdet-2.26.0.patch"

PYTORCH_VERSION="${PYTORCH_VERSION:-2.9.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.24.1}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.9.1}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
AIMET_TORCH_SPEC="${AIMET_TORCH_SPEC:-aimet-torch>=2.38}"

fail() {
  echo "[ERROR] $*" >&2
  exit 1
}

echo "Ensuring repo root exists..."
mkdir -p "${REPO_ROOT}"

echo "Installing system packages..."
apt-get update -y
apt-get install -y \
  python3.10 \
  python3.10-dev \
  python3.10-distutils \
  python3.10-venv \
  libgl1 \
  libglib2.0-0 \
  curl \
  git \
  patch \
  unzip

echo "Validating required local OpenMMLab patches..."
for patch_file in "${MMCV_PATCH}" "${MMDET_PATCH}"; do
  [[ -f "${patch_file}" ]] || fail "Required patch file not found: ${patch_file}"
  git apply --numstat "${patch_file}" >/dev/null || \
    fail "Malformed patch file: ${patch_file}"
done

echo "Creating virtual environment at ${PY310_ENV}..."
rm -rf "${PY310_ENV}"
python3.10 -m venv "${PY310_ENV}"
source "${PY310_ENV}/bin/activate"

echo "Installing base packaging tools..."
python -m pip install -U "pip<25" "setuptools<81" wheel

echo "Cleaning conflicting packages..."
python -m pip uninstall -y \
  torch torchvision torchaudio \
  mmcv mmcv-full mmcv-lite mmdet \
  aimet-torch || true

echo "Installing core Python packages..."
python -m pip install lazy_loader

# NSIM-438: AIMET 2.38 is the first verified version that correctly handles
# QuantizedLora during sim.export(). 2.37 is not sufficient.
echo "Installing ${AIMET_TORCH_SPEC}..."
python -m pip install "${AIMET_TORCH_SPEC}"

python -m pip install onnxruntime-gpu==1.23.0 onnxruntime-extensions

echo "Verifying AIMET version..."
python - <<'PY'
from importlib.metadata import version
from packaging.version import Version

v = Version(version("aimet-torch"))
print("aimet-torch:", v)
assert v >= Version("2.38"), f"aimet-torch >= 2.38 is required, got {v}"
PY

echo "Installing utility packages..."
python -m pip install \
  joblib \
  threadpoolctl \
  scipy \
  tqdm \
  cachetools \
  loguru \
  shapely \
  descartes \
  ipython \
  seaborn

echo "Installing legacy-compatible opencv..."
python -m pip install --force-reinstall --no-deps "opencv-python-headless<4.13"

echo "Installing PyTorch ${PYTORCH_VERSION} CUDA stack from ${PYTORCH_INDEX_URL}..."
python -m pip install \
  torch=="${PYTORCH_VERSION}" \
  torchvision=="${TORCHVISION_VERSION}" \
  torchaudio=="${TORCHAUDIO_VERSION}" \
  --index-url "${PYTORCH_INDEX_URL}"

echo "Preparing CUDA build environment..."
export CUDA_HOME
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

if ! command -v nvcc >/dev/null 2>&1; then
  fail "nvcc was not found. Run this setup in a CUDA devel container or install the CUDA toolkit."
fi

python -m pip install -U "setuptools<81" wheel ninja cython packaging

export MMCV_WITH_OPS=1
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST
export MAX_JOBS="${MAX_JOBS:-1}"

restore_openmmlab_archive() {
  local archive_tmp extract_tmp
  local archive_parts=()

  # Support both naming schemes used by the repository:
  #   custom_openmmlab.zip.part-aa, .part-ab, ...
  #   custom_openmmlab.zip.aa,      .ab,      ...
  shopt -s nullglob
  archive_parts=("${OPENMMLAB_ARCHIVE_DIR}"/custom_openmmlab.zip.part-a*)
  if (( ${#archive_parts[@]} == 0 )); then
    archive_parts=("${OPENMMLAB_ARCHIVE_DIR}"/custom_openmmlab.zip.a*)
  fi
  shopt -u nullglob

  if (( ${#archive_parts[@]} == 0 )); then
    echo "[ERROR] Bundled OpenMMLab archive parts were not found in ${OPENMMLAB_ARCHIVE_DIR}." >&2
    echo "[ERROR] Expected custom_openmmlab.zip.part-a* or custom_openmmlab.zip.a*." >&2
    return 1
  fi

  archive_tmp="$(mktemp "${TMPDIR:-/tmp}/ssr-openmmlab.XXXXXX.zip")"
  extract_tmp="$(mktemp -d "${TMPDIR:-/tmp}/ssr-openmmlab.XXXXXX")"

  echo "Reassembling bundled OpenMMLab sources from ${#archive_parts[@]} archive parts..."

  if ! cat "${archive_parts[@]}" > "${archive_tmp}"; then
    echo "[ERROR] Failed to concatenate bundled OpenMMLab archive parts." >&2
    rm -f "${archive_tmp}"
    rm -rf "${extract_tmp}"
    return 1
  fi

  if ! unzip -tq "${archive_tmp}" >/dev/null; then
    echo "[ERROR] Reassembled OpenMMLab ZIP is invalid." >&2
    rm -f "${archive_tmp}"
    rm -rf "${extract_tmp}"
    return 1
  fi

  if ! unzip -q "${archive_tmp}" 'custom_openmmlab/*' -d "${extract_tmp}"; then
    echo "[ERROR] Failed to extract bundled OpenMMLab sources." >&2
    rm -f "${archive_tmp}"
    rm -rf "${extract_tmp}"
    return 1
  fi

  if [[ ! -d "${extract_tmp}/custom_openmmlab/mmcv-1.7.2-custom" || \
        ! -d "${extract_tmp}/custom_openmmlab/mmdet-2.26.0-custom" ]]; then
    echo "[ERROR] Bundled archive does not contain both expected source trees." >&2
    rm -f "${archive_tmp}"
    rm -rf "${extract_tmp}"
    return 1
  fi

  # Always restore pristine bundled sources. Do not reuse a possibly modified
  # custom_openmmlab tree, because the local patches are generated against the
  # exact bundled source formatting.
  mkdir -p "${OPENMMLAB_CUSTOM_ROOT}"
  rm -rf "${MMCV_CUSTOM_DIR}" "${MMDET_CUSTOM_DIR}"

  mv "${extract_tmp}/custom_openmmlab/mmcv-1.7.2-custom" "${MMCV_CUSTOM_DIR}"
  mv "${extract_tmp}/custom_openmmlab/mmdet-2.26.0-custom" "${MMDET_CUSTOM_DIR}"

  rm -f "${archive_tmp}"
  rm -rf "${extract_tmp}"

  echo "Restored pristine bundled OpenMMLab sources to ${OPENMMLAB_CUSTOM_ROOT}."
}

echo "Restoring bundled OpenMMLab source trees..."
restore_openmmlab_archive || fail "Failed to restore bundled OpenMMLab sources."

echo "Installing MMCV from bundled source: ${MMCV_CUSTOM_DIR}"
python -m pip install \
  --no-cache-dir \
  --no-build-isolation \
  --no-use-pep517 \
  -v "${MMCV_CUSTOM_DIR}"

echo "Installing MMDetection from bundled source: ${MMDET_CUSTOM_DIR}"
python -m pip install \
  --no-cache-dir \
  --no-build-isolation \
  --no-use-pep517 \
  -v "${MMDET_CUSTOM_DIR}"

echo "Installing remaining dependencies..."
python -m pip install \
  numpy==1.24.4 \
  llvmlite==0.40.1 \
  numba==0.57.1 \
  ptflops \
  pydeps \
  tach \
  colorama \
  pycocotools \
  pytest-html \
  openpyxl \
  "rich>=14.2.0" \
  pyquaternion \
  flowlib \
  nuscenes-devkit==1.2.0 \
  lyft-dataset-sdk==0.0.8 \
  torch-fidelity==0.3.0 \
  torcheval==0.0.7 \
  torchmetrics==1.3.1 \
  torchsummary==1.5.1 \
  "accelerate<0.32" \
  "transformers<4.41" \
  scikit-image==0.21.0 \
  scikit-learn==1.3.2

# The MMCV patch also modifies mmdet3d/__init__.py, so mmdet3d must exist
# before the patch is applied.
python -m pip install mmdet3d==1.0.0rc6 mmsegmentation==0.30.0 --no-deps
python -m pip install trimesh

SITE_PACKAGES_DIR="$(python - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)"

[[ -d "${SITE_PACKAGES_DIR}/mmcv" ]] || fail "MMCV was not installed into ${SITE_PACKAGES_DIR}."
[[ -d "${SITE_PACKAGES_DIR}/mmdet" ]] || fail "MMDetection was not installed into ${SITE_PACKAGES_DIR}."
[[ -d "${SITE_PACKAGES_DIR}/mmdet3d" ]] || fail "MMDetection3D was not installed into ${SITE_PACKAGES_DIR}."

# NSIM-442: parsing a patch is not enough. Verify that every hunk matches the
# exact source tree installed above before modifying site-packages.
echo "Dry-running OpenMMLab patches against installed sources..."
for patch_file in "${MMCV_PATCH}" "${MMDET_PATCH}"; do
  echo "Checking $(basename "${patch_file}")..."
  patch \
    --dry-run \
    --batch \
    --forward \
    -p1 \
    -d "${SITE_PACKAGES_DIR}" \
    < "${patch_file}" || \
    fail "Patch does not match the installed bundled OpenMMLab sources: ${patch_file}"
done

echo "Applying local OpenMMLab patches in ${SITE_PACKAGES_DIR}..."
patch --batch --forward -p1 -d "${SITE_PACKAGES_DIR}" < "${MMCV_PATCH}"
patch --batch --forward -p1 -d "${SITE_PACKAGES_DIR}" < "${MMDET_PATCH}"

if find "${SITE_PACKAGES_DIR}" -name '*.rej' -print -quit | grep -q .; then
  echo "[ERROR] Patch reject files were generated:" >&2
  find "${SITE_PACKAGES_DIR}" -name '*.rej' -print >&2
  exit 1
fi

# Regression guard for the original 4-vs-5-argument runtime failure.
echo "Verifying patched multi_scale_deformable_attn_pytorch interface..."
python - <<'PY'
import ast
import inspect
from pathlib import Path
import mmcv.ops.multi_scale_deform_attn as msda

source_file = Path(inspect.getsourcefile(msda)).resolve()
tree = ast.parse(source_file.read_text())

expected = [
    "value",
    "value_spatial_shapes",
    "sampling_locations",
    "attention_weights",
    "bilinear_weight_fake_quant",
]

found = None
for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "multi_scale_deformable_attn_pytorch":
        found = [arg.arg for arg in node.args.args]
        break

if found is None:
    raise RuntimeError(f"multi_scale_deformable_attn_pytorch not found in {source_file}")

print("multi_scale_deformable_attn_pytorch args:", found)
assert found == expected, (
    "MMCV patch regression: expected the 5-argument patched interface.\n"
    f"Expected: {expected}\n"
    f"Actual:   {found}\n"
    f"Source:   {source_file}"
)

print("MMCV deformable-attention patch verification: OK")
PY

echo "Installing extra deps..."
python -m pip install \
  "matplotlib>=3.6" \
  pillow \
  packaging \
  pyyaml \
  --no-deps

echo "Force reinstalling NumPy (final step)..."
python -m pip uninstall -y numpy || true
python -m pip install --no-cache-dir --no-deps numpy==1.26.4

echo "Optional dataset link/copy setup..."
mkdir -p "${DATA_DIR}"
if [[ -d "${DATASET_SRC}" ]]; then
  rm -rf "${DATASET_DST}"
  ln -s "${DATASET_SRC}" "${DATASET_DST}" || cp -r "${DATASET_SRC}" "${DATASET_DST}"
  echo "Dataset linked/copied to ${DATASET_DST}"
else
  echo "Dataset source not found at ${DATASET_SRC}, skipping dataset setup."
fi

echo "Verifying NumPy..."
python - <<'PY'
import numpy
import sys

print("python exe:", sys.executable)
print("numpy version:", numpy.__version__)
print("numpy path:", numpy.__file__)
assert numpy.__version__ == "1.26.4", f"Expected 1.26.4, got {numpy.__version__}"
PY

echo "Verifying GPU environment..."
python - <<'PY'
import sys
from importlib.metadata import version
from packaging.version import Version

import numpy
import cv2
import torch
import torchvision
import torchaudio
import mmcv
import mmdet

print("python:", sys.version)
print("numpy:", numpy.__version__)
print("cv2:", cv2.__version__)
print("torch:", torch.__version__)
print("torch cuda build:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("cuda device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("cuda device 0:", torch.cuda.get_device_name(0))
    print("cuda capability 0:", torch.cuda.get_device_capability(0))
    print("torch cuda arch list:", torch.cuda.get_arch_list())
    x = torch.zeros(1, device="cuda") + 1
    torch.cuda.synchronize()
    print("cuda probe:", x.item())

print("torchvision:", torchvision.__version__)
print("torchaudio:", torchaudio.__version__)
print("aimet-torch:", version("aimet-torch"))
print("mmcv:", mmcv.__version__)
print("mmdet:", mmdet.__version__)
print("mmcv path:", mmcv.__file__)
print("mmdet path:", mmdet.__file__)

assert Version(version("aimet-torch")) >= Version("2.38")
PY

echo "After activation, export PY_DEPS_DIR=\"${SITE_PACKAGES_DIR}\""
echo "Done."