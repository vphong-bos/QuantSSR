#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSR_DIR="${REPO_ROOT}/ssr"
DATASET_SRC="${DATASET_SRC:-/workspace/datasets/vuthanhphong/ssr-dataset/dataset}"
DATA_DIR="${SSR_DIR}/data"
DATASET_DST="${DATA_DIR}/dataset"
PY310_ENV="${REPO_ROOT}/py310_ssr"
OPENMMLAB_CUSTOM_ROOT="${OPENMMLAB_CUSTOM_ROOT:-${REPO_ROOT}/custom_openmmlab}"
OPENMMLAB_PREP_SCRIPT="${REPO_ROOT}/utils/prepare_openmmlab_custom.sh"
PATCH_ROOT="${REPO_ROOT}/patches/openmmlab"
PYTORCH_VERSION="${PYTORCH_VERSION:-2.9.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.24.1}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.9.1}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"

echo "Ensuring repo root exists..."
mkdir -p "${REPO_ROOT}"

echo "Installing system packages..."
apt-get update -y
apt-get install -y   python3.10   python3.10-dev   python3.10-distutils   python3.10-venv   libgl1   libglib2.0-0   curl   git   patch

echo "Validating local OpenMMLab patch files..."
for patch_file in \
  "${PATCH_ROOT}/mmcv-1.7.2.patch" \
  "${PATCH_ROOT}/mmdet-2.26.0.patch"; do
  if [[ ! -f "${patch_file}" ]]; then
    echo "[ERROR] Required patch file not found: ${patch_file}"
    exit 1
  fi
  if ! git apply --numstat "${patch_file}" >/dev/null; then
    echo "[ERROR] Malformed patch file: ${patch_file}"
    exit 1
  fi
done

echo "Creating virtual environment at ${PY310_ENV}..."
rm -rf "${PY310_ENV}"
python3.10 -m venv "${PY310_ENV}"
source "${PY310_ENV}/bin/activate"

echo "Installing base packaging tools..."
python -m pip install -U "pip<25" "setuptools<81" wheel

echo "Cleaning conflicting packages..."
python -m pip uninstall -y torch torchvision torchaudio mmcv mmcv-full mmcv-lite mmdet || true

echo "Installing core Python packages..."
python -m pip install lazy_loader
python -m pip install aimet-torch
python -m pip install onnxruntime-gpu==1.23.0 onnxruntime-extensions

echo "Installing utility packages..."
python -m pip install   joblib   threadpoolctl   scipy   tqdm   cachetools   loguru   shapely   descartes   ipython   seaborn

echo "Installing legacy-compatible opencv..."
python -m pip install --force-reinstall --no-deps "opencv-python-headless<4.13"

echo "Installing PyTorch ${PYTORCH_VERSION} CUDA stack from ${PYTORCH_INDEX_URL}..."
python -m pip install   torch=="${PYTORCH_VERSION}"   torchvision=="${TORCHVISION_VERSION}"   torchaudio=="${TORCHAUDIO_VERSION}"   --index-url "${PYTORCH_INDEX_URL}"

echo "Preparing clean MMCV/MMDetection source trees..."
export CUDA_HOME
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "[ERROR] nvcc was not found. The patched mmcv build requires a CUDA toolkit."
  echo "[ERROR] Run this setup in a CUDA devel container or install the CUDA toolkit, then retry."
  exit 1
fi

python -m pip install -U "setuptools<81" wheel ninja cython packaging

export MMCV_WITH_OPS=1
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST
export MAX_JOBS="${MAX_JOBS:-1}"

bash "${OPENMMLAB_PREP_SCRIPT}"

MMCV_CUSTOM_DIR="${OPENMMLAB_CUSTOM_ROOT}/mmcv-1.7.2-custom"
MMDET_CUSTOM_DIR="${OPENMMLAB_CUSTOM_ROOT}/mmdet-2.26.0-custom"
SITE_PACKAGES_DIR="${PY310_ENV}/lib/python3.10/site-packages"

if [[ ! -d "${MMCV_CUSTOM_DIR}" || ! -d "${MMDET_CUSTOM_DIR}" ]]; then
  echo "[ERROR] Expected clean source exports at:"
  echo "        ${MMCV_CUSTOM_DIR}"
  echo "        ${MMDET_CUSTOM_DIR}"
  exit 1
fi

echo "Installing original mmcv from ${MMCV_CUSTOM_DIR}..."
python -m pip install --no-cache-dir --no-build-isolation --no-use-pep517 -v "${MMCV_CUSTOM_DIR}"

echo "Installing original mmdet from ${MMDET_CUSTOM_DIR}..."
python -m pip install --no-cache-dir --no-build-isolation --no-use-pep517 -v "${MMDET_CUSTOM_DIR}"

echo "Installing remaining dependencies..."
python -m pip install numpy==1.24.4 llvmlite==0.40.1 numba==0.57.1 ptflops pydeps tach colorama pycocotools pytest-html openpyxl "rich>=14.2.0" pyquaternion flowlib nuscenes-devkit==1.2.0 lyft-dataset-sdk==0.0.8 torch-fidelity==0.3.0 torcheval==0.0.7 torchmetrics==1.3.1 torchsummary==1.5.1 "accelerate<0.32" "transformers<4.41" scikit-image==0.21.0 scikit-learn==1.3.2
python -m pip install mmdet3d==1.0.0rc6 mmsegmentation==0.30.0 --no-deps
python -m pip install trimesh

if [[ ! -d "${SITE_PACKAGES_DIR}/mmcv" || ! -d "${SITE_PACKAGES_DIR}/mmdet" || ! -d "${SITE_PACKAGES_DIR}/mmdet3d" ]]; then
  echo "[ERROR] Expected OpenMMLab packages in ${SITE_PACKAGES_DIR} before patching."
  exit 1
fi

echo "Applying local OpenMMLab patches in ${SITE_PACKAGES_DIR}..."
patch --batch --forward -p1 -d "${SITE_PACKAGES_DIR}" < "${PATCH_ROOT}/mmcv-1.7.2.patch"
patch --batch --forward -p1 -d "${SITE_PACKAGES_DIR}" < "${PATCH_ROOT}/mmdet-2.26.0.patch"

echo "Installing extra deps..."
python -m pip install   "matplotlib>=3.6"   pillow   packaging   pyyaml   --no-deps

echo "Force reinstalling NumPy (final step)..."
python -m pip uninstall -y numpy || true
python -m pip install --no-cache-dir --no-deps numpy==1.26.4

echo "Optional dataset link/copy setup..."
mkdir -p "${DATA_DIR}"
if [ -d "${DATASET_SRC}" ]; then
  rm -rf "${DATASET_DST}"
  ln -s "${DATASET_SRC}" "${DATASET_DST}" || cp -r "${DATASET_SRC}" "${DATASET_DST}"
  echo "Dataset linked/copied to ${DATASET_DST}"
else
  echo "Dataset source not found at ${DATASET_SRC}, skipping dataset setup."
fi

echo "Verifying NumPy..."
python - <<'INNERPY'
import numpy, sys
print('python exe:', sys.executable)
print('numpy version:', numpy.__version__)
print('numpy path:', numpy.__file__)
assert numpy.__version__ == '1.26.4', f'Expected 1.26.4, got {numpy.__version__}'
INNERPY

echo "Verifying GPU environment..."
python - <<'INNERPY'
import sys
import numpy
import cv2
import torch, torchvision, torchaudio
import mmcv, mmdet

print('python:', sys.version)
print('numpy:', numpy.__version__)
print('cv2:', cv2.__version__)
print('torch:', torch.__version__)
print('torch cuda build:', torch.version.cuda)
print('cuda available:', torch.cuda.is_available())
print('cuda device count:', torch.cuda.device_count())
if torch.cuda.is_available():
    print('cuda device 0:', torch.cuda.get_device_name(0))
    print('cuda capability 0:', torch.cuda.get_device_capability(0))
    print('torch cuda arch list:', torch.cuda.get_arch_list())
    x = torch.zeros(1, device='cuda') + 1
    torch.cuda.synchronize()
    print('cuda probe:', x.item())
print('torchvision:', torchvision.__version__)
print('torchaudio:', torchaudio.__version__)
print('mmcv:', mmcv.__version__)
print('mmdet:', mmdet.__version__)
print('mmcv path:', mmcv.__file__)
print('mmdet path:', mmdet.__file__)
INNERPY

echo "After activation, export PY_DEPS_DIR=\"${PY310_ENV}/lib/python3.10/site-packages\""
echo "Done."
