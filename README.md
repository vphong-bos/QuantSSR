# QuantSSR doc

The repository implements quantization for SSR using PyTorch, AIMET, ONNX Runtime, and a patched OpenMMLab stack. This document explains the current `QuantSSR` flow in the same step-by-step style as the `QuantPDL` README, with concrete commands for this workspace and this environment.

This document explains the main quantization/export entrypoints in `QuantSSR`:

* **AIMET build/export**: `build_quantized_model.py`
* **AIMET model load/rebuild**: `load_ssr_quantized_model.py`
* **Evaluation**: `run_eval.py`
* **Demo/visualization**: `run_demo.py`

The repo's flow is: start from the FP32 SSR checkpoint, prepare the patched OpenMMLab dependency stack, load the representative calibration data from nuScenes, build an INT8-ready model, and then run demo or evaluation. This doc explains how to run the current `QuantSSR` flow on the current GPU server layout.

## QuantSSR workflow summary (updated)

1. Build the local Python 3.10 environment.
   - Create `py310_ssr`.
   - Install AIMET, PyTorch CUDA wheels, and the rest of the Python packages.
2. Rebuild the required OpenMMLab dependencies from clean sources.
   - Export clean `mmcv` and `mmdet`.
   - Apply the local patches from `patches/openmmlab/`.
   - Install the patched packages into the active environment.
3. Prepare SSR data.
   - FP32 checkpoint in `ssr/data/ckpts/`.
   - Embeddings in `ssr/data/embeddings/`.
   - nuScenes dataset in `ssr/data/dataset/nuscenes/`.
4. Build the quantized model.
   - Run `build_quantized_model.py` with the calibration and export options.
5. Validate the result.
   - Run `run_demo.py` for visualization.
   - Run `run_eval.py` for quantitative checking.

## 1) Paths used in this doc

Use these defaults from your current workspace:

- Repo root: `/workspace/quant_pipeline/QuantSSR`
- Python env: `/workspace/quant_pipeline/QuantSSR/py310_ssr`
- OpenMMLab patched source root: `/workspace/quant_pipeline/QuantSSR/custom_openmmlab`
- SSR data root: `/workspace/quant_pipeline/QuantSSR/ssr/data`
- nuScenes root expected by config: `/workspace/quant_pipeline/QuantSSR/ssr/data/dataset/nuscenes`
- Quantized export dir: `/workspace/quant_pipeline/QuantSSR/quantized_export`
- Default sibling clean source repos:
  - `/workspace/quant_pipeline/QuantizedSSR/mmcv-1.7.2-custom`
  - `/workspace/quant_pipeline/QuantizedSSR/mmdet-2.26.0-custom`

If you want different locations, update the variables in Step 2.

## 2) Set environment variables

```bash
export REPO_ROOT="/workspace/quant_pipeline/QuantSSR"
export PY310_ENV="${REPO_ROOT}/py310_ssr"
export OPENMMLAB_CUSTOM_ROOT="${REPO_ROOT}/custom_openmmlab"
export DATA_ROOT="${REPO_ROOT}/ssr/data"
export NUSCENES_DIR="${DATA_ROOT}/dataset/nuscenes"
export QUANT_OUT_DIR="${REPO_ROOT}/quantized_export"

export DATASET_SRC="/workspace/datasets/vuthanhphong/ssr-dataset/dataset"

export CUDA_HOME="/usr/local/cuda-13.0"
export PYTORCH_VERSION="2.9.1"
export TORCHVISION_VERSION="0.24.1"
export TORCHAUDIO_VERSION="2.9.1"
export PYTORCH_INDEX_URL="https://download.pytorch.org/whl/cu130"
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS="1"
```

## 3) One-command environment setup

If you want the repo to do the full environment setup for you:

```bash
bash "${REPO_ROOT}/setup_gpu_env.sh"
```

This script handles:

- system package installation
- Python 3.10 virtualenv creation
- AIMET and PyTorch dependency installation
- patched OpenMMLab source reconstruction
- patched `mmcv` and `mmdet` installation
- final environment verification

## 4) Prepare checkpoints, embeddings, and nuScenes data

Expected repo layout:

```text
QuantSSR
|-- ssr
|   |-- data
|   |   |-- ckpts
|   |   |   `-- ssr_pt.pth
|   |   |-- embeddings
|   |   |   `-- tensor_dict.pth
|   |   `-- dataset
|   |       |-- can_bus
|   |       `-- nuscenes
|   |           |-- maps
|   |           |-- samples
|   |           |-- sweeps
|   |           |-- v1.0-mini
|   |           |-- vad_nuscenes_infos_temporal_train.pkl
|   |           `-- vad_nuscenes_infos_temporal_val.pkl
```

Unzip the model:

```bash
cd "${REPO_ROOT}"
cat ssr/data.zip.part-a* > ssr/data.zip
unzip ssr/data.zip -d ssr
```

## 5) Download the required data for model quantization.

```bash
cd "${REPO_ROOT}"
source "${PY310_ENV}/bin/activate"
python download_data.py
python -c "import sys; sys.path.insert(0, '.'); sys.argv=['vad_nuscenes_converter.py','nuscenes','--root-path','./ssr/data/dataset/nuscenes','--out-dir','./ssr/data/dataset/nuscenes','--extra-tag','vad_nuscenes','--version','v1.0-trainval','--canbus','./ssr/data/dataset/']; import vad_nuscenes_converter as v; v.nuscenes_data_prep(root_path='./ssr/data/dataset/nuscenes', can_bus_root_path='./ssr/data/dataset/', info_prefix='vad_nuscenes', version='v1.0-trainval', dataset_name='NuScenesDataset', out_dir='./ssr/data/dataset/nuscenes', max_sweeps=10)"
```

When using the third command building the dataset, this error could raise: the version of mmdet3d and mmcv are not matched, please go to: /workspace/quant_pipeline/QuantSSR/py310_ssr/lib/python3.10/site-packages/mmdet3d/__init__.py and comment out these line:
```bash
assert (mmcv_version >= digit_version(mmcv_minimum_version)
      and mmcv_version <= digit_version(mmcv_maximum_version)), \
   f'MMCV=={mmcv.__version__} is used but incompatible. ' \
   f'Please install mmcv>={mmcv_minimum_version}, <={mmcv_maximum_version}.'
```

## 5) Build the quantized model

```bash
cd "${REPO_ROOT}"
source "${PY310_ENV}/bin/activate"
export PY_DEPS_DIR="${PY310_ENV}/lib/python3.10/site-packages"
export DATAROOT="/workspace/quant_pipeline/QuantSSR/ssr/data"

python build_quantized_model.py \
  --config_path config/fully_symmetric.json \
  --config ssr/projects/configs/SSR_e2e.py \
  --checkpoint "${DATAROOT}/ckpts/ssr_pt.pth" \
  --calib_batches 1024 \
  --calib_max_samples 10000 \
  --auto_calib_representative \
  --auto_calib_exact_samples 1000 \
  --enable_bn_fold \
  --export_onnx
```

## 7) Run demo

```bash
cd "${REPO_ROOT}"
source "${PY310_ENV}/bin/activate"
export PY_DEPS_DIR="${PY310_ENV}/lib/python3.10/site-packages"

python run_demo.py \
  --config_path config/fully_symmetric.json \
  --config ssr/projects/configs/SSR_e2e.py \
  --fp32_checkpoint_path ssr/data/ckpts/ssr_pt.pth \
  --quant_checkpoint_path quantized_export/vad_detector_int8/vad_detector_int8.pth \
  --encodings_path quantized_export/vad_detector_int8/vad_detector_int8_torch.encodings \
  --enable_bn_fold \
  --visualize \
  --bev_map
```

The demo running took so much times 

## 8) Run evaluation

```bash
cd "${REPO_ROOT}"
source "${PY310_ENV}/bin/activate"
export PY_DEPS_DIR="${PY310_ENV}/lib/python3.10/site-packages"

python run_eval.py \
  --config ssr/projects/configs/SSR_e2e.py \
  --quant_weights quantized_export/vad_detector_int8/vad_detector_int8.pth \
  --config_path config/fully_symmetric.json \
  --encoding_path quantized_export/vad_detector_int8/vad_detector_int8_torch.encodings \
  --eval bbox \
  --device cuda \
  --provider CUDAExecutionProvider \
  --enable_bn_fold
```

Expected result (only 3 first metrics (plan_L2_1s, plan_L2_2s, plan_L3_2s) important, and only plan_L2_2s used for evaluation to choose best model): 

{'plan_L2_1s': 0.19488016126951113, 'plan_L2_2s': 0.36977744660664363, 'plan_L2_3s': 0.6370217038783493, 'plan_obj_col_1s': 0.0, 'plan_obj_col_2s': 0.0, 'plan_obj_col_3s': 6.511688674886516e-05, 'plan_obj_box_col_1s': 0.0017581558898222308, 'plan_obj_box_col_2s': 0.0021488571986716157, 'plan_obj_box_col_3s': 0.002995376732228766, 'fut_valid_flag': 1.0, 'plan_L2_stp3_1s': 0.25835076496265563, 'plan_obj_col_stp3_1s': 0.0, 'plan_obj_box_col_stp3_1s': 0.0017581558898222308, 'plan_L2_stp3_2s': 0.6620932291560111, 'plan_obj_col_stp3_2s': 0.0, 'plan_obj_box_col_stp3_2s': 0.0027349091619456923, 'plan_L2_stp3_3s': 1.3696016561285487, 'plan_obj_col_stp3_3s': 0.0001953506544246923, 'plan_obj_box_col_stp3_3s': 0.006251220941590154}

The qparams (scales in, scale out,...) inside created model could be variated based on the calib images choosed, this behavior is expected, but drop in evaluation metrics and quantized model output (in demo) different much from original model is critical, please contact phong.vu@bos-semi.com.
## 9) Common issues

1. `nvcc was not found`
   - Set `CUDA_HOME` correctly or run inside a CUDA devel container.

2. `mmcv` build takes a long time
   - Keep `MAX_JOBS=1` first, then increase later if the machine is stable.

3. `mmcv` editable install fails on modern pip/setuptools
   - Use the non-editable legacy install commands shown in Step 4.7.

4. Dataset path errors
   - Verify `${NUSCENES_DIR}` exists and contains the expected `v1.0-mini`, `maps`, `samples`, and annotation files.

5. Runtime import confusion
   - Always activate `py310_ssr` and export `PY_DEPS_DIR="${PY310_ENV}/lib/python3.10/site-packages"` before running the build, demo, or eval commands.
