#!/usr/bin/env python3
"""AIMET AMP quantization flow for SSR.

This mirrors the ViT notebook flow:
  1. Build the FP32 model and calibration dataloader.
  2. Write/use an all-symmetric AIMET config.
  3. Create QuantizationSimModel and compute INT8 encodings.
  4. Run AIMET automatic mixed precision with FP16/INT8 candidates.
  5. Recompute encodings and export AIMET artifacts plus QDQ ONNX.

Older SSR-only PTQ experiments are intentionally left out because they are not
part of the ViT AMP recipe.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import os.path as osp
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple
from contextlib import contextmanager


# -----------------------------------------------------------------------------
# Project path setup
# -----------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

for path in (
    os.environ.get("PY_DEPS_DIR"),
    str(WORKSPACE_ROOT / "QDebugger"),
    str(PROJECT_ROOT),
    str(WORKSPACE_ROOT),
):
    if path and path not in sys.path:
        sys.path.insert(0, path)


import numpy as np
import onnx
import torch
import torch.nn as nn
from mmcv import DictAction
from mmcv.runner import get_dist_info
from mmcv.utils import Registry
from mmdet.apis import set_random_seed
from onnx import numpy_helper, helper, TensorProto
from tqdm import tqdm

try:
    from aimet_torch.common.defs import CallbackFunc, QuantScheme, QuantizationDataType
except ImportError:  # pragma: no cover - older AIMET fallback
    from aimet_common.defs import CallbackFunc, QuantScheme, QuantizationDataType

from aimet_torch.batch_norm_fold import fold_all_batch_norms
from aimet_torch.amp.mixed_precision_algo import GreedyMixedPrecisionAlgo
from aimet_torch import onnx as aimet_onnx_export
from aimet_torch import onnx_utils as aimet_onnx_utils

try:
    from aimet_torch.mixed_precision import choose_mixed_precision
except ImportError:  # pragma: no cover - older AIMET fallback
    from aimet_torch.v2.mixed_precision import choose_mixed_precision

try:
    from aimet_torch.quantsim import QuantizationSimModel
except ImportError:  # pragma: no cover - older AIMET fallback
    from aimet_torch.v2.quantsim import QuantizationSimModel

try:
    from aimet_torch.nn import QuantizationMixin
except ImportError:  # pragma: no cover - older AIMET fallback
    from aimet_torch.v2.nn import QuantizationMixin

from evaluation.eval_dataset import build_eval_loader, extract_data
from ssr.projects.mmdet3d_plugin.SSR.model import load_default_model
from ssr.projects.mmdet3d_plugin.SSR.modules.temporal_self_attention import DummyQuant

from mmcv.cnn.bricks.drop import Dropout
from mmcv.cnn.bricks.wrappers import Linear
from mmdet.models.losses.focal_loss import FocalLoss
from mmdet.models.losses.iou_loss import GIoULoss
from mmdet.models.losses.smooth_l1_loss import L1Loss


warnings.filterwarnings("ignore")

# Required by some SSR/MMCV registry imports.
OBJECTSAMPLERS = Registry("Object sampler")


def find_activation_quantizer_template(sim):
    for name, module in sim.model.named_modules():
        if ".input_quantizers" in name:
            continue
        if ".output_quantizers" in name:
            continue
        if ".param_quantizers" in name:
            continue

        for attr in ["output_quantizers", "input_quantizers"]:
            if not hasattr(module, attr):
                continue

            for q in getattr(module, attr):
                if q is not None:
                    print(f"Using activation quantizer template from {name}.{attr}")
                    return copy.deepcopy(q)

    raise RuntimeError("Could not find activation quantizer template.")


def force_all_matmul_quantizers(sim):
    template = find_activation_quantizer_template(sim)
    count = 0

    for name, module in sim.model.named_modules():
        is_matmul_module = (
            isinstance(module, MatMulOp)
            or module.__class__.__name__ in ["MatMulOp", "QuantizedMatMulOp"]
            or "matmul_ops" in name
        )

        if not is_matmul_module:
            continue

        if not hasattr(module, "input_quantizers"):
            continue

        if not hasattr(module, "output_quantizers"):
            continue

        while len(module.input_quantizers) < 2:
            module.input_quantizers.append(None)

        if len(module.output_quantizers) == 0:
            module.output_quantizers = nn.ModuleList([None])

        for i in range(2):
            if module.input_quantizers[i] is None:
                module.input_quantizers[i] = copy.deepcopy(template)

            if hasattr(module.input_quantizers[i], "enabled"):
                module.input_quantizers[i].enabled = True

        if module.output_quantizers[0] is None:
            module.output_quantizers[0] = copy.deepcopy(template)

        if hasattr(module.output_quantizers[0], "enabled"):
            module.output_quantizers[0].enabled = True

        print(f"[OK] Forced MatMul quantizers: {name}")
        count += 1

    print(f"Forced quantizers for {count} MatMul modules.")


def force_all_linear_quantizers(sim):
    """Ensure every AIMET-quantized Linear/MMCV Linear has input/output quantizers.

    This covers torch.nn.Linear, MMCV Linear, and AIMET converted Linear wrappers.
    Weight/bias quantizers are not created here; AIMET creates parameter quantizers
    from the config. This function only guarantees activation input/output
    quantizers exist and are enabled.
    """
    template = find_activation_quantizer_template(sim)
    count = 0

    for name, module in sim.model.named_modules():
        cls_name = module.__class__.__name__
        is_linear_module = (
            isinstance(module, torch.nn.Linear)
            or isinstance(module, Linear)
            or "Linear" in cls_name
        )

        if not is_linear_module:
            continue

        if hasattr(module, "input_quantizers"):
            while len(module.input_quantizers) < 1:
                module.input_quantizers.append(None)
            if module.input_quantizers[0] is None:
                module.input_quantizers[0] = copy.deepcopy(template)
            if hasattr(module.input_quantizers[0], "enabled"):
                module.input_quantizers[0].enabled = True

        if hasattr(module, "output_quantizers"):
            if len(module.output_quantizers) == 0:
                module.output_quantizers = nn.ModuleList([None])
            if module.output_quantizers[0] is None:
                module.output_quantizers[0] = copy.deepcopy(template)
            if hasattr(module.output_quantizers[0], "enabled"):
                module.output_quantizers[0].enabled = True

        param_quantizers = getattr(module, "param_quantizers", None)
        if param_quantizers is not None:
            for pname, q in param_quantizers.items():
                if q is not None and hasattr(q, "enabled"):
                    q.enabled = True

        print(f"[OK] Forced Linear activation quantizers: {name} ({cls_name})")
        count += 1

    print(f"Forced activation quantizers for {count} Linear modules.")


WAYPOINT_DECODER_FFN_PREFIX = "pts_bbox_head.way_decoder.layers.0.ffns.0"


def force_waypoint_decoder_ffn_quantizers(sim):
    """Force QDQ for the first weight-bearing module in the waypoint FFN.

    AIMET exports this projection as an initialized MatMul followed by an
    initialized Add. The ONNX node path differs from AIMET's module hierarchy,
    so identify the module by its stable waypoint-FFN parent and weight
    quantizer instead of matching the exported node name.
    """
    candidates = []
    for name, module in sim.model.named_modules():
        if WAYPOINT_DECODER_FFN_PREFIX not in name:
            continue

        param_quantizers = getattr(module, "param_quantizers", None)
        if param_quantizers is None or "weight" not in param_quantizers:
            continue
        if not hasattr(module, "input_quantizers") or not hasattr(
            module, "output_quantizers"
        ):
            continue
        candidates.append((name, module))

    if not candidates:
        raise RuntimeError(
            "Could not find a quantized, weight-bearing module below "
            f"{WAYPOINT_DECODER_FFN_PREFIX}."
        )

    # named_modules() preserves module order, so this is the FFN's first Linear.
    name, module = candidates[0]
    template = find_activation_quantizer_template(sim)

    while len(module.input_quantizers) < 1:
        module.input_quantizers.append(None)
    if module.input_quantizers[0] is None:
        module.input_quantizers[0] = copy.deepcopy(template)
    if hasattr(module.input_quantizers[0], "enabled"):
        module.input_quantizers[0].enabled = True

    if len(module.output_quantizers) == 0:
        module.output_quantizers = nn.ModuleList([None])
    if module.output_quantizers[0] is None:
        module.output_quantizers[0] = copy.deepcopy(template)
    if hasattr(module.output_quantizers[0], "enabled"):
        module.output_quantizers[0].enabled = True

    for quantizer in module.param_quantizers.values():
        if quantizer is not None and hasattr(quantizer, "enabled"):
            quantizer.enabled = True

    print(f"[OK] Forced waypoint FFN MatMul/Add quantizers: {name}")
    return name


ENCODER_FFN_PREFIX = "pts_bbox_head.transformer.encoder.layers.0.ffns.0.layers"
EGO_FUT_DECODER_LINEAR_SUFFIXES = (
    "ego_fut_decoder.0",
    "ego_fut_decoder.2",
    "ego_fut_decoder.4",
)


def force_encoder_and_ego_decoder_quantizers(sim):
    """Force QDQ for requested initialized Linear MatMul/Add exports."""
    template = find_activation_quantizer_template(sim)
    targets = [
        (
            "encoder FFN",
            lambda name: ENCODER_FFN_PREFIX in name,
            None,
        ),
        *[
            (
                f"ego future decoder Linear {suffix}",
                lambda name, suffix=suffix: name == suffix or name.endswith(
                    f".{suffix}"
                ),
                1,
            )
            for suffix in EGO_FUT_DECODER_LINEAR_SUFFIXES
        ],
    ]
    forced = []

    for label, matches_target, limit in targets:
        matches = []
        for name, module in sim.model.named_modules():
            if not matches_target(name):
                continue

            param_quantizers = getattr(module, "param_quantizers", None)
            if param_quantizers is None or "weight" not in param_quantizers:
                continue
            if not hasattr(module, "input_quantizers") or not hasattr(
                module, "output_quantizers"
            ):
                continue
            matches.append((name, module))

        if not matches:
            raise RuntimeError(
                f"Could not find a quantized, weight-bearing module for {label}."
            )

        for name, module in matches[:limit]:
            while len(module.input_quantizers) < 1:
                module.input_quantizers.append(None)
            if module.input_quantizers[0] is None:
                module.input_quantizers[0] = copy.deepcopy(template)
            if hasattr(module.input_quantizers[0], "enabled"):
                module.input_quantizers[0].enabled = True

            if len(module.output_quantizers) == 0:
                module.output_quantizers = nn.ModuleList([None])
            if module.output_quantizers[0] is None:
                module.output_quantizers[0] = copy.deepcopy(template)
            if hasattr(module.output_quantizers[0], "enabled"):
                module.output_quantizers[0].enabled = True

            for quantizer in module.param_quantizers.values():
                if quantizer is not None and hasattr(quantizer, "enabled"):
                    quantizer.enabled = True

            print(f"[OK] Forced {label} MatMul/Add quantizers: {name}")
            forced.append(name)

    return forced


# -----------------------------------------------------------------------------
# AIMET custom module registration
# -----------------------------------------------------------------------------
QuantizationMixin.ignore(FocalLoss)
QuantizationMixin.ignore(L1Loss)
QuantizationMixin.ignore(GIoULoss)
QuantizationMixin.ignore(Dropout)


_ORIGINAL_TORCH_MATMUL = torch.matmul
_ORIGINAL_TENSOR_MATMUL = torch.Tensor.__matmul__


class MatMulOp(nn.Module):
    """
    Real nn.Module wrapper for matmul.

    Important:
    Use _ORIGINAL_TORCH_MATMUL inside forward to avoid recursion when
    torch.matmul is monkey-patched.
    """

    def forward(self, a, b):
        return _ORIGINAL_TORCH_MATMUL(a, b)


@QuantizationMixin.implements(MatMulOp)
class QuantizedMatMulOp(QuantizationMixin, MatMulOp):
    def __quant_init__(self):
        super().__quant_init__()

        self.input_quantizers = nn.ModuleList([None, None])
        self.output_quantizers = nn.ModuleList([None])

    def forward(self, a, b):
        if self.input_quantizers[0] is not None:
            a = self.input_quantizers[0](a)

        if self.input_quantizers[1] is not None:
            b = self.input_quantizers[1](b)

        with self._patch_quantized_parameters():
            y = super().forward(a, b)

        if self.output_quantizers[0] is not None:
            y = self.output_quantizers[0](y)

        return y


@QuantizationMixin.implements(Linear)
class QuantizedLinear(QuantizationMixin, Linear):
    """AIMET wrapper for MMCV's Linear alias."""

    def __quant_init__(self) -> None:
        super().__quant_init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x)


def register_aimet_linear_param_mappings() -> None:
    """Make AIMET export/AMP map MMCV Linear like torch.nn.Linear."""

    try:
        base_mapping = aimet_onnx_utils.onnx_subgraph_op_to_pytorch_module_param_name[
            torch.nn.Linear
        ]
        base_index_mapping = (
            aimet_onnx_utils.onnx_subgraph_op_to_pytorch_module_param_name_index_based[
                torch.nn.Linear
            ]
        )
    except KeyError:
        print("[WARN] AIMET Linear ONNX parameter mapping was not available.")
        return

    for linear_cls in (Linear, QuantizedLinear):
        aimet_onnx_utils.map_torch_types_to_onnx[linear_cls] = list(
            aimet_onnx_utils.map_torch_types_to_onnx[torch.nn.Linear]
        )
        aimet_onnx_utils.onnx_subgraph_op_to_pytorch_module_param_name[linear_cls] = dict(
            base_mapping
        )
        aimet_onnx_utils.onnx_subgraph_op_to_pytorch_module_param_name_index_based[
            linear_cls
        ] = dict(base_index_mapping)


register_aimet_linear_param_mappings()


def register_amp_custom_op_mappings() -> None:
    """Add ONNX op names for AIMET custom modules used in AMP grouping."""

    try:
        from aimet_torch._base.nn.modules.custom import MatMul
    except ImportError:
        return

    aimet_onnx_utils.map_torch_types_to_onnx[MatMul] = ["MatMul"]


register_amp_custom_op_mappings()


@QuantizationMixin.implements(DummyQuant)
class QuantizedDummyQuant(QuantizationMixin, DummyQuant):
    """AIMET wrapper for SSR's identity fake-quant marker."""

    def __quant_init__(self) -> None:
        super().__quant_init__()
        self.input_quantizers = torch.nn.ModuleList([None])
        self.output_quantizers = torch.nn.ModuleList([None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_quantizers[0] is not None:
            x = self.input_quantizers[0](x)

        with self._patch_quantized_parameters():
            y = super().forward(x)

        if self.output_quantizers[0] is not None:
            y = self.output_quantizers[0](y)
        return y


# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
DEFAULT_CONFIG_PATH = "ssr/projects/configs/SSR_e2e.py"
DEFAULT_CHECKPOINT_PATH = "ssr/data/ckpts/ssr_pt.pth"
DEFAULT_WORK_DIR = "mrquant/quantized_export_ssr"
DEFAULT_EXPORT_PREFIX = "ssr_amp"
TARGET_ONNX_OPS = {"Gemm", "MatMul", "Linear", "Conv", "Concat", "Add"}
QPARAM_TRANSPARENT_PRODUCER_OPS = {
    "Cast",
    "Flatten",
    "Identity",
    "Reshape",
    "Squeeze",
    "Transpose",
    "Unsqueeze",
}
QPARAM_TRANSPARENT_CONSUMER_OPS = QPARAM_TRANSPARENT_PRODUCER_OPS | {
    "Relu",
    "Clip",
}


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------
def log_section(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def resolve_project_path(path: Optional[str]) -> Optional[str]:
    if path is None:
        return None
    path_obj = Path(path)
    if path_obj.is_absolute():
        return str(path_obj)
    cwd_candidate = Path.cwd() / path_obj
    if cwd_candidate.exists():
        return str(cwd_candidate.resolve())
    return str((PROJECT_ROOT / path_obj).resolve())


def resolve_limit(value: Optional[int]) -> Optional[int]:
    if value is None or value <= 0:
        return None
    return value


def resolve_device(requested: str, allow_cpu_fallback: bool = False) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(requested)
    if device.type != "cuda":
        return device

    if not torch.cuda.is_available():
        message = (
            f"Requested CUDA device '{requested}', but CUDA is unavailable. "
            f"torch={torch.__version__}, torch_cuda={torch.version.cuda}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
        )
        if allow_cpu_fallback:
            print(f"{message}. Falling back to CPU.")
            return torch.device("cpu")
        raise RuntimeError(message)

    index = device.index if device.index is not None else torch.cuda.current_device()
    device = torch.device(f"cuda:{index}")
    props = torch.cuda.get_device_properties(index)
    probe = torch.zeros(1, device=device)
    probe = probe + 1
    torch.cuda.synchronize(device)
    print(f"Using CUDA device {index}: {props.name} (torch CUDA {torch.version.cuda})")
    return device


def set_all_seeds(seed: Optional[int], deterministic: bool, device: torch.device) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    set_random_seed(seed, deterministic=deterministic)


def quant_scheme_from_name(name: str) -> QuantScheme:
    scheme_map = {
        "tf": QuantScheme.post_training_tf,
        "tf_enhanced": QuantScheme.post_training_tf_enhanced,
    }
    return scheme_map.get(name, QuantScheme.post_training_tf_enhanced)


# -----------------------------------------------------------------------------
# SSR batch wrapper used for AIMET tracing/calibration
# -----------------------------------------------------------------------------
def move_to_device(obj: Any, device: torch.device, non_blocking: bool = True) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, list):
        return [move_to_device(x, device, non_blocking) for x in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(x, device, non_blocking) for x in obj)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device, non_blocking) for k, v in obj.items()}

    to = getattr(obj, "to", None)
    if callable(to):
        try:
            return to(device)
        except TypeError:
            return obj
    return obj


def batch_needs_extraction(batch: Dict[str, Any]) -> bool:
    img = batch.get("img") if isinstance(batch, dict) else None
    return (
        isinstance(img, list)
        and len(img) > 0
        and not torch.is_tensor(img[0])
        and hasattr(img[0], "data")
    )


def prepare_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    if batch_needs_extraction(batch):
        batch = extract_data(batch)
    return move_to_device(batch, device)


def extract_single_img(batch: Dict[str, Any]) -> torch.Tensor:
    img = batch["img"]
    if isinstance(img, list):
        if len(img) != 1:
            raise ValueError(f"Unexpected img list length: {len(img)}")
        img = img[0]
    if not torch.is_tensor(img):
        raise TypeError(f"Expected img to be a tensor, got {type(img)}")
    return img


def ensure_trace_img_shape(img: torch.Tensor) -> torch.Tensor:
    if img.ndim == 4:
        return img.unsqueeze(0)
    if img.ndim != 5:
        raise ValueError(f"Unexpected img shape for SSR trace mode: {tuple(img.shape)}")
    return img


class AutoMatMulWrapper(nn.Module):
    """
    Automatically replaces torch.matmul(...) and Tensor @ Tensor during forward
    with real MatMulOp modules.

    This makes MatMul visible to AIMET without manually editing every source file.
    """

    def __init__(self, model: nn.Module, max_matmul_ops: int = 2048):
        super().__init__()
        self.model = model
        self.matmul_ops = nn.ModuleList(
            [MatMulOp() for _ in range(max_matmul_ops)]
        )
        self.max_matmul_ops = max_matmul_ops
        self._matmul_index = 0

    def reset_matmul_index(self):
        self._matmul_index = 0

    def _next_matmul(self):
        if self._matmul_index >= self.max_matmul_ops:
            raise RuntimeError(
                f"Exceeded max_matmul_ops={self.max_matmul_ops}. "
                "Increase max_matmul_ops."
            )

        op = self.matmul_ops[self._matmul_index]
        self._matmul_index += 1
        return op

    def _torch_matmul_dispatch(self, a, b, *args, **kwargs):
        if args or kwargs:
            # Fall back for unusual matmul calls.
            return _ORIGINAL_TORCH_MATMUL(a, b, *args, **kwargs)

        return self._next_matmul()(a, b)

    def _tensor_matmul_dispatch(self, tensor_self, other):
        return self._next_matmul()(tensor_self, other)

    @contextmanager
    def patch_matmul(self):
        original_torch_matmul = torch.matmul
        original_tensor_matmul = torch.Tensor.__matmul__

        torch.matmul = self._torch_matmul_dispatch
        torch.Tensor.__matmul__ = self._tensor_matmul_dispatch

        try:
            yield
        finally:
            torch.matmul = original_torch_matmul
            torch.Tensor.__matmul__ = original_tensor_matmul

    def forward(self, *args, **kwargs):
        self.reset_matmul_index()

        with self.patch_matmul():
            return self.model(*args, **kwargs)
        
    def forward_dummy(self, *args, **kwargs):
        self.reset_matmul_index()

        with self.patch_matmul():
            return self.model.forward_dummy(*args, **kwargs)


class AimetTraceWrapper(nn.Module):
    """Expose SSR's metadata-heavy forward as a tensor-only AIMET entry point."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.runtime_batch: Optional[Dict[str, Any]] = None

    def set_batch(self, batch: Dict[str, Any]) -> None:
        self.runtime_batch = batch

    def reset_temporal_trace_state(self) -> None:
        prev_frame_info = getattr(self.model, "prev_frame_info", None)
        if isinstance(prev_frame_info, dict):
            prev_frame_info["prev_bev"] = None
            prev_frame_info["scene_token"] = None
            prev_frame_info["prev_pos"] = 0
            prev_frame_info["prev_angle"] = 0

    def forward(self, img: Optional[torch.Tensor] = None, **kwargs):
        if kwargs:
            return self.model(img=img, **kwargs)
        if self.runtime_batch is None:
            raise RuntimeError("runtime_batch must be set before AIMET trace forward")

        target_device = img.device if torch.is_tensor(img) else next(self.model.parameters()).device
        batch = dict(self.runtime_batch)
        batch.pop("img", None)
        batch = move_to_device(batch, target_device)

        if img is None:
            img = extract_single_img(self.runtime_batch)
            img = move_to_device(img, target_device)
        img = ensure_trace_img_shape(img)

        batch["img"] = [img]
        self.reset_temporal_trace_state()
        return self.model.forward_dummy(
            img=batch["img"],
            img_metas=batch["img_metas"],
            gt_bboxes_3d=batch["gt_bboxes_3d"],
            gt_labels_3d=batch["gt_labels_3d"],
            map_gt_bboxes_3d=batch["map_gt_bboxes_3d"],
            map_gt_labels_3d=batch["map_gt_labels_3d"],
            ego_fut_cmd=batch["ego_fut_cmd"],
            ego_his_trajs=batch["ego_his_trajs"],
            ego_fut_trajs=batch["ego_fut_trajs"],
            ego_lcf_feat=batch["ego_lcf_feat"],
            gt_attr_labels=batch["gt_attr_labels"],
            fut_valid_flag=batch["fut_valid_flag"],
        )


def run_trace_batch(model: nn.Module, prepared_batch: Dict[str, Any], device: torch.device):
    prepared_batch = move_to_device(prepared_batch, device)
    set_batch = getattr(model, "set_batch", None)
    if callable(set_batch):
        set_batch(prepared_batch)
    img = ensure_trace_img_shape(extract_single_img(prepared_batch)).to(device)
    return model(img)


# -----------------------------------------------------------------------------
# ViT-style AIMET config and callbacks
# -----------------------------------------------------------------------------
def write_all_symmetric_config(config_path: str) -> str:
    """Write the symmetric config used by the ViT notebook, with SSR op coverage."""

    config = {
        "defaults": {
            "ops": {
                "is_output_quantized": "True",
                "is_symmetric": "True",
            },
            "params": {
                "is_quantized": "True",
                "is_symmetric": "True",
            },
            "strict_symmetric": "False",
            "unsigned_symmetric": "False",
            "per_channel_quantization": "True",
        },
        "params": {
            "weight": {
                "is_quantized": "True",
                "is_symmetric": "True",
            },
            "bias": {
                "is_quantized": "False",
            },
        },
        "op_type": {
            "Conv": {
                "is_output_quantized": "True",
                "is_symmetric": "True",
                "per_channel_quantization": "True",
            },
            "Gemm": {
                "is_output_quantized": "True",
                "is_symmetric": "True",
                "per_channel_quantization": "True",
            },
            "MatMul": {
                "is_output_quantized": "True",
                "is_symmetric": "True",
            },
            "Add": {
                "is_output_quantized": "True",
                "is_symmetric": "True",
            },
            "Concat": {
                "is_output_quantized": "True",
                "is_symmetric": "True",
            },
            "Softmax": {
                "is_output_quantized": "True",
                "is_symmetric": "True",
            },
        },
        "supergroups": [],
        "model_input": {
            "is_input_quantized": "True",
        },
        "model_output": {
            "is_output_quantized": "True",
        },
    }

    os.makedirs(osp.dirname(config_path), exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    return config_path


@torch.no_grad()
def calibration_forward_pass(model: nn.Module, callback_args: Tuple[Any, ...]) -> None:
    data_loader, device, max_batches, max_samples = callback_args
    device = torch.device(device)
    max_batches = resolve_limit(max_batches)
    max_samples = resolve_limit(max_samples)

    model.eval()
    seen_samples = 0
    total = max_batches
    if total is None:
        try:
            total = len(data_loader)
        except TypeError:
            total = None

    progress = tqdm(total=total, desc="Calibration", unit="batch", dynamic_ncols=True)
    try:
        for batch_idx, batch in enumerate(data_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            prepared = prepare_batch(batch, device)
            run_trace_batch(model, prepared, device)

            batch_size = int(extract_single_img(prepared).shape[0])
            seen_samples += batch_size
            progress.update(1)

            if max_samples is not None and seen_samples >= max_samples:
                break
    finally:
        progress.close()

    print(f"Calibration complete: samples={seen_samples}")


def iter_tensor_pairs(lhs: Any, rhs: Any) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    if torch.is_tensor(lhs) and torch.is_tensor(rhs):
        if lhs.shape == rhs.shape and lhs.numel() > 0:
            yield lhs, rhs
        return

    if isinstance(lhs, dict) and isinstance(rhs, dict):
        for key in sorted(set(lhs.keys()) & set(rhs.keys())):
            yield from iter_tensor_pairs(lhs[key], rhs[key])
        return

    if isinstance(lhs, (list, tuple)) and isinstance(rhs, (list, tuple)):
        for lhs_item, rhs_item in zip(lhs, rhs):
            yield from iter_tensor_pairs(lhs_item, rhs_item)


@torch.no_grad()
def amp_proxy_eval_callback(model: nn.Module, callback_args: Tuple[Any, ...]) -> float:
    fp32_model, data_loader, device, max_batches, max_samples = callback_args
    device = torch.device(device)
    max_batches = resolve_limit(max_batches)
    max_samples = resolve_limit(max_samples)

    model.eval()
    fp32_model.eval()

    seen_samples = 0
    sum_sq_error = 0.0
    sum_sq_ref = 0.0
    compared_tensors = 0

    for batch_idx, batch in enumerate(data_loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        prepared = prepare_batch(batch, device)
        ref_outputs = run_trace_batch(fp32_model, prepared, device)
        test_outputs = run_trace_batch(model, prepared, device)

        for ref, test in iter_tensor_pairs(ref_outputs, test_outputs):
            ref = torch.nan_to_num(ref.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            test = torch.nan_to_num(test.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            sum_sq_error += float(torch.sum((test - ref) ** 2).item())
            sum_sq_ref += float(torch.sum(ref ** 2).item())
            compared_tensors += 1

        batch_size = int(extract_single_img(prepared).shape[0])
        seen_samples += batch_size
        if max_samples is not None and seen_samples >= max_samples:
            break

    if compared_tensors == 0:
        raise RuntimeError("AMP proxy evaluation found no comparable tensor outputs.")

    normalized_mse = sum_sq_error / max(sum_sq_ref, 1e-12)
    score = -normalized_mse
    print(
        "AMP proxy score "
        f"{score:.8f} (-normalized_mse), samples={seen_samples}, tensors={compared_tensors}"
    )
    return score


def build_amp_candidates() -> Sequence[Tuple[Tuple[int, QuantizationDataType], Tuple[int, QuantizationDataType]]]:
    return [
        ((16, QuantizationDataType.float), (16, QuantizationDataType.float)),
        ((8, QuantizationDataType.int), (8, QuantizationDataType.int)),
    ]


def set_all_active_quantizers_symmetric(model: nn.Module) -> None:
    """Guard for quantizers created by custom wrappers."""

    touched = 0
    for module in model.modules():
        for attr in ("input_quantizers", "output_quantizers"):
            quantizers = getattr(module, attr, None)
            if quantizers is None:
                continue
            for quantizer in quantizers:
                if quantizer is not None and hasattr(quantizer, "symmetric"):
                    quantizer.symmetric = True
                    touched += 1
        param_quantizers = getattr(module, "param_quantizers", None)
        if param_quantizers is None:
            continue
        for quantizer in param_quantizers.values():
            if quantizer is not None and hasattr(quantizer, "symmetric"):
                quantizer.symmetric = True
                touched += 1
    print(f"Symmetric quantizer safety pass touched {touched} quantizers")

def set_all_active_quantizers_enabled(model: nn.Module, enabled: bool) -> None:
    """Enable or disable all active quantizers in the model."""

    touched = 0
    for module in model.modules():
        for attr in ("input_quantizers", "output_quantizers"):
            quantizers = getattr(module, attr, None)
            if quantizers is None:
                continue
            for quantizer in quantizers:
                if quantizer is not None and hasattr(quantizer, "enabled"):
                    quantizer.enabled = enabled
                    touched += 1
        param_quantizers = getattr(module, "param_quantizers", None)
        if param_quantizers is None:
            continue
        for quantizer in param_quantizers.values():
            if quantizer is not None and hasattr(quantizer, "enabled"):
                quantizer.enabled = enabled
                touched += 1
    print(f"Enabled={enabled} safety pass touched {touched} quantizers")

def maybe_fold_batch_norms(model: nn.Module, dummy_input: torch.Tensor, enabled: bool) -> None:
    if not enabled:
        print("BatchNorm folding skipped")
        return

    print("Folding BatchNorm layers with AIMET...")
    try:
        fold_all_batch_norms(
            model=model,
            input_shapes=tuple(dummy_input.shape),
            dummy_input=dummy_input,
        )
    except TypeError:
        fold_all_batch_norms(model, input_shapes=tuple(dummy_input.shape))


def create_sim(model: nn.Module, dummy_input: torch.Tensor, args) -> QuantizationSimModel:
    kwargs = dict(
        model=model.to(dummy_input.device).eval(),
        quant_scheme=quant_scheme_from_name(args.quant_scheme),
        dummy_input=dummy_input,
        default_output_bw=args.default_output_bw,
        default_param_bw=args.default_param_bw,
        config_file=args.config_path,
    )

    try:
        return QuantizationSimModel(**kwargs, in_place=False)
    except TypeError as exc:
        if "in_place" not in str(exc):
            raise
        print("AIMET build does not accept in_place=False; using a copied model for QuantSim.")
        kwargs["model"] = copy.deepcopy(model).to(dummy_input.device).eval()
        return QuantizationSimModel(**kwargs)


def run_amp(sim: QuantizationSimModel, fp32_model: nn.Module, dummy_input: torch.Tensor, data_loader, args) -> Any:
    GreedyMixedPrecisionAlgo.ENABLE_CONVERT_OP_REDUCTION = bool(args.enable_amp_phase3)

    candidates = build_amp_candidates()
    forward_pass_callback = CallbackFunc(
        calibration_forward_pass,
        func_callback_args=(
            data_loader,
            args.device,
            args.calib_batches,
            args.calib_max_samples,
        ),
    )
    eval_callback = CallbackFunc(
        amp_proxy_eval_callback,
        func_callback_args=(
            fp32_model,
            data_loader,
            args.device,
            args.amp_eval_batches,
            args.amp_eval_max_samples,
        ),
    )

    os.makedirs(args.amp_results_dir, exist_ok=True)
    print(f"AMP candidates: {candidates}")
    print(f"AMP results dir: {args.amp_results_dir}")
    return choose_mixed_precision(
        sim,
        dummy_input,
        candidates,
        eval_callback,
        eval_callback,
        args.allowed_accuracy_drop,
        results_dir=args.amp_results_dir,
        clean_start=not args.reuse_amp_cache,
        forward_pass_callback=forward_pass_callback,
    )


# -----------------------------------------------------------------------------
# QDQ quant-parameter extraction
# -----------------------------------------------------------------------------
def to_jsonable_array(value: Any) -> Any:
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.ndim == 0:
        return arr.item()
    return arr.tolist()


def jsonable_to_numpy(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    try:
        return np.asarray(value)
    except Exception:
        return None


def make_initializer_map(model: onnx.ModelProto) -> Dict[str, np.ndarray]:
    return {initializer.name: numpy_helper.to_array(initializer) for initializer in model.graph.initializer}


def make_constant_map(model: onnx.ModelProto) -> Dict[str, np.ndarray]:
    constants: Dict[str, np.ndarray] = {}
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value":
                constants[node.output[0]] = numpy_helper.to_array(attr.t)
    return constants


def get_array(
    name: Optional[str],
    initializer_map: Dict[str, np.ndarray],
    constant_map: Dict[str, np.ndarray],
) -> Optional[np.ndarray]:
    if name is None:
        return None
    if name in initializer_map:
        return initializer_map[name]
    if name in constant_map:
        return constant_map[name]
    return None


def build_producer_consumer_maps(model: onnx.ModelProto):
    producer = {}
    consumers = {}
    for node in model.graph.node:
        for output in node.output:
            producer[output] = node
        for input_name in node.input:
            consumers.setdefault(input_name, []).append(node)
    return producer, consumers


def qdq_axis(qdq_node) -> Optional[int]:
    if qdq_node is None:
        return None
    for attr in qdq_node.attribute:
        if attr.name == "axis":
            return int(attr.i)
    return None


def read_qdq_params_from_node(
    qdq_node,
    initializer_map: Dict[str, np.ndarray],
    constant_map: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    if qdq_node is None or qdq_node.op_type not in {"QuantizeLinear", "DequantizeLinear"}:
        return {
            "qdq_node": None,
            "qdq_op_type": None,
            "axis": None,
            "scale_name": None,
            "zero_point_name": None,
            "scale": None,
            "zero_point": None,
        }

    scale_name = qdq_node.input[1] if len(qdq_node.input) > 1 else None
    zero_point_name = qdq_node.input[2] if len(qdq_node.input) > 2 else None
    return {
        "qdq_node": qdq_node.name,
        "qdq_op_type": qdq_node.op_type,
        "axis": qdq_axis(qdq_node),
        "scale_name": scale_name,
        "zero_point_name": zero_point_name,
        "scale": to_jsonable_array(get_array(scale_name, initializer_map, constant_map)),
        "zero_point": to_jsonable_array(get_array(zero_point_name, initializer_map, constant_map)),
    }


def find_input_dequantize_node(
    tensor_name: str,
    producer: Dict[str, Any],
    depth: int = 0,
    max_depth: int = 8,
) -> Tuple[Optional[Any], List[str]]:
    node = producer.get(tensor_name)
    if node is None:
        return None, []
    if node.op_type == "DequantizeLinear":
        return node, [tensor_name]
    if depth >= max_depth or node.op_type not in QPARAM_TRANSPARENT_PRODUCER_OPS or not node.input:
        return None, []

    found, path = find_input_dequantize_node(node.input[0], producer, depth + 1, max_depth)
    if found is None:
        return None, []
    return found, [tensor_name] + path


def find_output_quantize_nodes(
    tensor_name: str,
    consumers: Dict[str, List[Any]],
    depth: int = 0,
    max_depth: int = 8,
) -> List[Tuple[Any, List[str]]]:
    found = []
    for consumer in consumers.get(tensor_name, []):
        if consumer.op_type == "QuantizeLinear":
            found.append((consumer, [tensor_name]))
            continue
        if depth >= max_depth or consumer.op_type not in QPARAM_TRANSPARENT_CONSUMER_OPS:
            continue
        if len(consumer.output) != 1:
            continue
        for q_node, path in find_output_quantize_nodes(
            consumer.output[0],
            consumers,
            depth + 1,
            max_depth,
        ):
            found.append((q_node, [tensor_name] + path))
    return found


def input_quant_params(
    tensor_name: str,
    producer: Dict[str, Any],
    initializer_map: Dict[str, np.ndarray],
    constant_map: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    node, path = find_input_dequantize_node(tensor_name, producer)
    if node is not None:
        params = read_qdq_params_from_node(node, initializer_map, constant_map)
        if len(path) > 1:
            params["note"] = "Scale found by tracing through transparent producer ops: " + " -> ".join(path)
        return params
    return {
        "qdq_node": None,
        "qdq_op_type": None,
        "axis": None,
        "scale_name": None,
        "zero_point_name": None,
        "scale": None,
        "zero_point": None,
        "note": "Input is not produced by DequantizeLinear; likely not a quantized floating tensor.",
    }


def output_quant_params(
    tensor_name: str,
    consumers: Dict[str, List[Any]],
    initializer_map: Dict[str, np.ndarray],
    constant_map: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    params = []
    for consumer, path in find_output_quantize_nodes(tensor_name, consumers):
        item = read_qdq_params_from_node(consumer, initializer_map, constant_map)
        if len(path) > 1:
            item["note"] = "Scale found by tracing through transparent consumer ops: " + " -> ".join(path)
        params.append(item)

    if params:
        return params

    return [{
        "qdq_node": None,
        "qdq_op_type": None,
        "axis": None,
        "scale_name": None,
        "zero_point_name": None,
        "scale": None,
        "zero_point": None,
        "note": "Output does not directly feed QuantizeLinear; likely graph output or not quantized here.",
    }]


def tensor_source_is_constant(
    tensor_name: str,
    producer: Dict[str, Any],
    initializer_map: Dict[str, np.ndarray],
    constant_map: Dict[str, np.ndarray],
) -> bool:
    if tensor_name in initializer_map or tensor_name in constant_map:
        return True

    node = producer.get(tensor_name)
    if node is None:
        return False
    if node.op_type == "Constant":
        return True
    if node.op_type in {"QuantizeLinear", "DequantizeLinear"} | QPARAM_TRANSPARENT_PRODUCER_OPS and node.input:
        return tensor_source_is_constant(node.input[0], producer, initializer_map, constant_map)
    return False


def derive_bias_params(input_params: Dict[str, Any], weight_params: Dict[str, Any]) -> Dict[str, Any]:
    input_scale = jsonable_to_numpy(input_params.get("scale") if input_params else None)
    weight_scale = jsonable_to_numpy(weight_params.get("scale") if weight_params else None)
    if input_scale is None or weight_scale is None:
        return {
            "derived_scale": None,
            "derived_zero_point": None,
            "derived_note": "Could not derive int32 bias scale because input or weight scale is missing.",
        }

    try:
        return {
            "derived_scale": to_jsonable_array(input_scale * weight_scale),
            "derived_zero_point": 0,
            "derived_note": "Derived int32 bias scale as input_activation_scale * weight_scale.",
        }
    except Exception as exc:
        return {
            "derived_scale": None,
            "derived_zero_point": None,
            "derived_note": f"Failed to derive bias scale: {exc}",
        }


def collect_target_op_quant_params(onnx_path: str, target_ops: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
    target_ops = target_ops or TARGET_ONNX_OPS
    model = onnx.load(onnx_path)
    initializer_map = make_initializer_map(model)
    constant_map = make_constant_map(model)
    producer, consumers = build_producer_consumer_maps(model)

    report: List[Dict[str, Any]] = []
    for node_index, node in enumerate(model.graph.node):
        if node.op_type not in target_ops:
            continue

        item = {
            "node_index": node_index,
            "node_name": node.name or f"{node.op_type}_{node_index}",
            "op_type": node.op_type,
            "inputs": [],
            "outputs": [],
            "weight": None,
            "bias": None,
            "notes": [],
        }

        for input_index, input_name in enumerate(node.input):
            item["inputs"].append({
                "index": input_index,
                "tensor_name": input_name,
                "is_constant_source": tensor_source_is_constant(input_name, producer, initializer_map, constant_map),
                "quant_params": input_quant_params(input_name, producer, initializer_map, constant_map),
            })

        for output_index, output_name in enumerate(node.output):
            item["outputs"].append({
                "index": output_index,
                "tensor_name": output_name,
                "quant_params": output_quant_params(output_name, consumers, initializer_map, constant_map),
            })

        if node.op_type in {"Conv", "Gemm", "Linear"} and len(node.input) > 1:
            item["weight"] = {
                "tensor_name": node.input[1],
                "quant_params": input_quant_params(node.input[1], producer, initializer_map, constant_map),
            }

        if node.op_type == "MatMul" and len(node.input) > 1:
            # MatMul is used both for linear weights and activation-activation attention.
            # Treat input 1 as weight only when it comes from a constant/initializer.
            if tensor_source_is_constant(node.input[1], producer, initializer_map, constant_map):
                item["weight"] = {
                    "tensor_name": node.input[1],
                    "quant_params": input_quant_params(node.input[1], producer, initializer_map, constant_map),
                }

        if node.op_type in {"Conv", "Gemm", "Linear"} and len(node.input) > 2:
            bias_params = input_quant_params(node.input[2], producer, initializer_map, constant_map)
            derived = {}
            if item["inputs"] and item["weight"] is not None:
                derived = derive_bias_params(
                    item["inputs"][0]["quant_params"],
                    item["weight"]["quant_params"],
                )
            item["bias"] = {
                "tensor_name": node.input[2],
                "quant_params": bias_params,
                "derived_int32_quant_params": derived,
            }

        if node.op_type == "Add":
            constant_inputs = [inp for inp in item["inputs"] if inp["is_constant_source"]]
            if len(constant_inputs) == 1:
                const_input = constant_inputs[0]
                item["bias"] = {
                    "tensor_name": const_input["tensor_name"],
                    "quant_params": const_input["quant_params"],
                    "derived_int32_quant_params": {},
                    "note": "Add has one constant source input; treating it as a bias/constant addend.",
                }

        report.append(item)

    return report


def write_quant_param_report(report: List[Dict[str, Any]], json_out: str, csv_out: str) -> None:
    os.makedirs(osp.dirname(json_out), exist_ok=True)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    rows = []

    def append_row(node_item, tensor_kind, tensor_index, tensor_name, params, derived=None, note=None):
        params = params or {}
        derived = derived or {}
        rows.append({
            "node_index": node_item["node_index"],
            "node_name": node_item["node_name"],
            "op_type": node_item["op_type"],
            "tensor_kind": tensor_kind,
            "tensor_index": tensor_index,
            "tensor_name": tensor_name,
            "qdq_node": params.get("qdq_node"),
            "qdq_op_type": params.get("qdq_op_type"),
            "axis": params.get("axis"),
            "scale_name": params.get("scale_name"),
            "zero_point_name": params.get("zero_point_name"),
            "scale": json.dumps(params.get("scale")),
            "zero_point": json.dumps(params.get("zero_point")),
            "derived_scale": json.dumps(derived.get("derived_scale")),
            "derived_zero_point": json.dumps(derived.get("derived_zero_point")),
            "note": note or params.get("note"),
            "derived_note": derived.get("derived_note"),
        })

    for node_item in report:
        for input_item in node_item["inputs"]:
            append_row(
                node_item,
                "input_activation",
                input_item["index"],
                input_item["tensor_name"],
                input_item["quant_params"],
            )

        for output_item in node_item["outputs"]:
            for params in output_item["quant_params"]:
                append_row(
                    node_item,
                    "output_activation",
                    output_item["index"],
                    output_item["tensor_name"],
                    params,
                )

        if node_item["weight"] is not None:
            append_row(
                node_item,
                "weight",
                1,
                node_item["weight"]["tensor_name"],
                node_item["weight"]["quant_params"],
            )

        if node_item["bias"] is not None:
            append_row(
                node_item,
                "bias",
                2,
                node_item["bias"]["tensor_name"],
                node_item["bias"]["quant_params"],
                node_item["bias"].get("derived_int32_quant_params"),
                node_item["bias"].get("note"),
            )

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "node_index",
                "node_name",
                "op_type",
                "tensor_kind",
                "tensor_index",
                "tensor_name",
                "qdq_node",
                "qdq_op_type",
                "axis",
                "scale_name",
                "zero_point_name",
                "scale",
                "zero_point",
                "derived_scale",
                "derived_zero_point",
                "note",
                "derived_note",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def export_quant_param_report(onnx_path: str, args) -> Tuple[str, str]:
    report = collect_target_op_quant_params(onnx_path, TARGET_ONNX_OPS)
    report_dir = args.quant_param_report_dir or osp.join(args.work_dir, "quant_param_report")
    os.makedirs(report_dir, exist_ok=True)
    json_path = osp.join(report_dir, f"{args.export_prefix}_qdq_params.json")
    csv_path = osp.join(report_dir, f"{args.export_prefix}_qdq_params.csv")
    write_quant_param_report(report, json_path, csv_path)

    missing = 0
    total = 0
    for node_item in report:
        for input_item in node_item["inputs"]:
            total += 1
            missing += input_item["quant_params"].get("scale") is None
        for output_item in node_item["outputs"]:
            for params in output_item["quant_params"]:
                total += 1
                missing += params.get("scale") is None
        for key in ("weight", "bias"):
            if node_item[key] is None:
                continue
            total += 1
            missing += node_item[key]["quant_params"].get("scale") is None

    print(f"Quant-param report target ops: {len(report)}")
    print(f"Quant-param report tensor entries: {total}, missing_scale_entries: {missing}")
    print(f"Quant-param JSON report: {json_path}")
    print(f"Quant-param CSV report:  {csv_path}")
    return json_path, csv_path


# -----------------------------------------------------------------------------
# Export
# -----------------------------------------------------------------------------
def move_wrapped_model_for_export(
    model: nn.Module,
    prepared_batch: Dict[str, Any],
    dummy_input: torch.Tensor,
    device: torch.device,
) -> Tuple[Dict[str, Any], torch.Tensor]:
    model.to(device).eval()
    prepared_batch = move_to_device(prepared_batch, device)
    set_batch = getattr(model, "set_batch", None)
    if callable(set_batch):
        set_batch(prepared_batch)
    return prepared_batch, dummy_input.to(device)


def count_tensor_outputs(obj: Any) -> int:
    if torch.is_tensor(obj):
        return 1
    if isinstance(obj, dict):
        return sum(count_tensor_outputs(obj[key]) for key in sorted(obj.keys()))
    if isinstance(obj, (list, tuple)):
        return sum(count_tensor_outputs(item) for item in obj)
    return 0


@torch.no_grad()
def infer_output_names(model: nn.Module, dummy_input: torch.Tensor) -> Sequence[str]:
    outputs = model(dummy_input)
    count = count_tensor_outputs(outputs)
    if count <= 1:
        return ["output"]
    return [f"output_{idx}" for idx in range(count)]


def export_aimet_artifacts(
    sim: QuantizationSimModel,
    prepared_batch: Dict[str, Any],
    dummy_input: torch.Tensor,
    args,
) -> None:
    export_dir = osp.join(args.work_dir, args.export_prefix)
    os.makedirs(export_dir, exist_ok=True)

    export_device = torch.device(args.aimet_export_device)
    _, export_dummy = move_wrapped_model_for_export(
        sim.model,
        prepared_batch,
        dummy_input,
        export_device,
    )

    print(f"Exporting AIMET artifacts to: {export_dir}")
    sim.export(
        path=export_dir,
        filename_prefix=args.export_prefix,
        dummy_input=export_dummy,
    )


def export_qdq_onnx(
    sim: QuantizationSimModel,
    prepared_batch: Dict[str, Any],
    dummy_input: torch.Tensor,
    args,
) -> str:
    onnx_dir = osp.join(args.work_dir, "onnx")
    os.makedirs(onnx_dir, exist_ok=True)
    onnx_path = osp.join(onnx_dir, f"{args.export_prefix}.onnx")

    runtime_device = torch.device(args.device)
    _, export_dummy = move_wrapped_model_for_export(
        sim.model,
        prepared_batch,
        dummy_input,
        runtime_device,
    )
    output_names = infer_output_names(sim.model, export_dummy)

    print(f"Exporting QDQ ONNX to: {onnx_path}")
    export_kwargs = dict(
        input_names=["input"],
        output_names=output_names,
        opset_version=args.onnx_opset,
        export_int32_bias=True,
        dynamo=False,
        prequantize_constants=True,
    )
    try:
        aimet_onnx_export.export(sim.model.eval(), export_dummy, onnx_path, **export_kwargs)
    except TypeError:
        export_kwargs.pop("dynamo", None)
        try:
            aimet_onnx_export.export(sim.model.eval(), export_dummy, onnx_path, **export_kwargs)
        except TypeError:
            export_kwargs.pop("prequantize_constants", None)
            try:
                aimet_onnx_export.export(sim.model.eval(), export_dummy, onnx_path, **export_kwargs)
            except TypeError:
                export_kwargs.pop("export_int32_bias", None)
                aimet_onnx_export.export(sim.model.eval(), export_dummy, onnx_path, **export_kwargs)

    return onnx_path


def maybe_optimize_onnx(raw_path: str, args) -> None:
    if not args.optimize_onnx:
        return

    try:
        import onnxruntime as ort
    except ImportError:
        print("ONNX Runtime is not installed; skipping optimized ONNX export.")
        return

    opt_path = osp.join(osp.dirname(raw_path), f"{Path(raw_path).stem}_optimized.onnx")
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.optimized_model_filepath = opt_path
    _ = ort.InferenceSession(raw_path, sess_options, providers=["CPUExecutionProvider"])
    print(f"Optimized ONNX saved to: {opt_path}")




# -----------------------------------------------------------------------------
# ONNX post-processing: make MatMul QDQ explicit at the MatMul boundary
# -----------------------------------------------------------------------------
DIRECT_QDQ_TRANSPARENT_OPS = {
    "Cast",
    "Flatten",
    "Identity",
    "Reshape",
    "Slice",
    "Squeeze",
    "Transpose",
    "Unsqueeze",
}


def _onnx_attr_int(node, attr_name: str) -> Optional[int]:
    for attr in node.attribute:
        if attr.name == attr_name:
            return int(attr.i)
    return None


def _onnx_attr_ints(node, attr_name: str) -> Optional[List[int]]:
    for attr in node.attribute:
        if attr.name == attr_name:
            return list(attr.ints)
    return None


def _is_safe_float_cast(node) -> bool:
    """Return True only for Cast nodes that cast to a floating-point type."""
    if node.op_type != "Cast":
        return False
    to_type = _onnx_attr_int(node, "to")
    return to_type in {
        TensorProto.FLOAT,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
        TensorProto.DOUBLE,
    }


def _is_direct_qdq_transparent(node) -> bool:
    if node.op_type == "Cast":
        return _is_safe_float_cast(node)
    return node.op_type in DIRECT_QDQ_TRANSPARENT_OPS


def _direct_qdq_axis(qdq_node) -> Optional[int]:
    if qdq_node is None:
        return None
    for attr in qdq_node.attribute:
        if attr.name == "axis":
            return int(attr.i)
    return None


def _axis_after_transparent_path(
    dq_axis: Optional[int],
    walked_nodes_backward: Sequence[Any],
) -> Tuple[Optional[int], bool, str]:
    """
    Compute the per-channel axis after transparent ops.

    walked_nodes_backward is collected from target input backwards to the upstream
    DequantizeLinear. We reverse it to simulate forward movement from DQ output
    to MatMul input.

    Returns:
      axis, unsafe, reason
    """
    if dq_axis is None:
        return None, False, "per-tensor"

    axis = dq_axis
    for node in reversed(list(walked_nodes_backward)):
        if node.op_type == "Cast" or node.op_type == "Identity":
            continue

        if node.op_type == "Transpose":
            perm = _onnx_attr_ints(node, "perm")
            if perm is None:
                return axis, True, "Transpose without explicit perm; cannot remap per-channel axis safely"
            if axis not in perm:
                return axis, True, f"Per-channel axis {axis} not found in Transpose perm {perm}"
            axis = perm.index(axis)
            continue

        # These ops are value-preserving, but per-channel axis mapping may need
        # shape/rank reasoning. Keep the model correct by not inserting direct
        # QDQ for per-channel tensors through these ops.
        if node.op_type in {"Reshape", "Flatten", "Squeeze", "Unsqueeze", "Slice"}:
            return axis, True, f"Cannot safely remap per-channel axis through {node.op_type}"

        return axis, True, f"Unsupported transparent op for axis remap: {node.op_type}"

    return axis, False, "axis remapped safely"


def _find_upstream_dq_for_direct_input(
    tensor_name: str,
    producer: Dict[str, Any],
    max_hops: int = 16,
) -> Optional[Dict[str, Any]]:
    """
    Find quantization params for a tensor by walking backward through transparent ops.

    Handles patterns like:
        DequantizeLinear -> MatMul
        DequantizeLinear -> Transpose -> Cast -> MatMul
    """
    current = tensor_name
    walked_nodes = []
    walked_names = []

    for _ in range(max_hops):
        node = producer.get(current)
        if node is None:
            return None

        if node.op_type == "DequantizeLinear":
            if len(node.input) < 3:
                return None
            upstream_axis = _direct_qdq_axis(node)
            remapped_axis, unsafe_axis, reason = _axis_after_transparent_path(
                upstream_axis,
                walked_nodes,
            )
            return {
                "scale": node.input[1],
                "zero_point": node.input[2],
                "upstream_axis": upstream_axis,
                "axis": remapped_axis,
                "unsafe_axis": unsafe_axis,
                "axis_reason": reason,
                "source_dq": node.name,
                "walked_ops": list(reversed([n.op_type for n in walked_nodes])),
                "walked_tensors": list(reversed(walked_names)),
            }

        if not _is_direct_qdq_transparent(node):
            return None
        if len(node.input) == 0:
            return None

        walked_nodes.append(node)
        walked_names.append(current)
        current = node.input[0]

    return None


def _find_downstream_q_for_direct_output(
    tensor_name: str,
    consumers: Dict[str, List[Any]],
    max_hops: int = 16,
) -> Optional[Dict[str, Any]]:
    """
    Find existing output quantization params by walking forward through transparent ops.

    Handles patterns like:
        MatMul -> QuantizeLinear
        MatMul -> Transpose -> QuantizeLinear
    """
    frontier = [(tensor_name, [], [])]
    visited = set()

    for _ in range(max_hops):
        next_frontier = []
        for current, walked_ops, walked_tensors in frontier:
            if current in visited:
                continue
            visited.add(current)

            for node in consumers.get(current, []):
                if node.op_type == "QuantizeLinear":
                    if len(node.input) < 3:
                        continue
                    return {
                        "scale": node.input[1],
                        "zero_point": node.input[2],
                        "axis": _direct_qdq_axis(node),
                        "source_q": node.name,
                        "walked_ops": walked_ops,
                        "walked_tensors": walked_tensors,
                    }

                if not _is_direct_qdq_transparent(node):
                    continue
                if len(node.output) != 1:
                    continue
                next_frontier.append(
                    (node.output[0], walked_ops + [node.op_type], walked_tensors + [current])
                )
        frontier = next_frontier
        if not frontier:
            break

    return None


def _is_direct_dq_input(tensor_name: str, producer: Dict[str, Any]) -> bool:
    node = producer.get(tensor_name)
    return node is not None and node.op_type == "DequantizeLinear"


def _has_direct_q_output(tensor_name: str, consumers: Dict[str, List[Any]]) -> bool:
    return any(node.op_type == "QuantizeLinear" for node in consumers.get(tensor_name, []))


def _make_direct_qdq_pair(
    base_name: str,
    input_tensor: str,
    scale_name: str,
    zero_point_name: str,
    axis: Optional[int] = None,
    dq_output_name: Optional[str] = None,
):
    q_out = f"{base_name}_q_out"
    dq_out = dq_output_name or f"{base_name}_dq_out"
    attrs = {}
    if axis is not None:
        attrs["axis"] = int(axis)

    q_node = helper.make_node(
        "QuantizeLinear",
        inputs=[input_tensor, scale_name, zero_point_name],
        outputs=[q_out],
        name=f"{base_name}_QuantizeLinear",
        **attrs,
    )
    dq_node = helper.make_node(
        "DequantizeLinear",
        inputs=[q_out, scale_name, zero_point_name],
        outputs=[dq_out],
        name=f"{base_name}_DequantizeLinear",
        **attrs,
    )
    return q_node, dq_node, dq_out


def force_direct_qdq_for_op_io_model(
    model: onnx.ModelProto,
    target_op_types: Set[str],
    label: str,
    target_node_names: Optional[Set[str]] = None,
    process_inputs: bool = True,
    process_outputs: bool = True,
) -> Tuple[int, int, int, int]:
    """Insert explicit QDQ at every target-op input and output when qparams can be reused."""
    producer, consumers = build_producer_consumer_maps(model)
    new_nodes = []
    inserted_inputs = 0
    skipped_inputs = 0
    inserted_outputs = 0
    skipped_outputs = 0
    label_tag = label.upper()

    for node_idx, node in enumerate(model.graph.node):
        if node.op_type not in target_op_types or (
            target_node_names is not None and node.name not in target_node_names
        ):
            new_nodes.append(node)
            continue

        new_node = copy.deepcopy(node)
        prefix_nodes = []
        suffix_nodes = []
        node_label = node.name or f"{label}_{node_idx}"

        if process_inputs:
            for input_idx, input_tensor in enumerate(list(new_node.input)):
                if _is_direct_dq_input(input_tensor, producer):
                    continue

                qparams = _find_upstream_dq_for_direct_input(input_tensor, producer)
                if qparams is None:
                    print(
                        f"[{label_tag} DIRECT QDQ][SKIP INPUT] {node_label} input {input_idx}: "
                        f"no upstream DequantizeLinear through safe transparent ops for tensor={input_tensor}"
                    )
                    skipped_inputs += 1
                    continue

                if qparams["unsafe_axis"]:
                    print(
                        f"[{label_tag} DIRECT QDQ][SKIP INPUT] {node_label} input {input_idx}: "
                        f"per-channel axis is unsafe after transparent path; "
                        f"reason={qparams['axis_reason']}, tensor={input_tensor}, "
                        f"walked={qparams['walked_ops']}"
                    )
                    skipped_inputs += 1
                    continue

                base_name = f"{node_label}_input{input_idx}_direct_qdq"
                q_node, dq_node, dq_out = _make_direct_qdq_pair(
                    base_name=base_name,
                    input_tensor=input_tensor,
                    scale_name=qparams["scale"],
                    zero_point_name=qparams["zero_point"],
                    axis=qparams["axis"],
                )
                prefix_nodes.extend([q_node, dq_node])
                new_node.input[input_idx] = dq_out
                inserted_inputs += 1
                print(
                    f"[{label_tag} DIRECT QDQ][INSERT INPUT] {node_label} input {input_idx}: "
                    f"{input_tensor} -> QDQ -> {dq_out}, "
                    f"scale={qparams['scale']}, zp={qparams['zero_point']}, "
                    f"axis={qparams['axis']}, walked={qparams['walked_ops']}"
                )

        if process_outputs:
            for output_idx, output_tensor in enumerate(list(new_node.output)):
                if _has_direct_q_output(output_tensor, consumers):
                    continue

                qparams = _find_downstream_q_for_direct_output(output_tensor, consumers)
                if qparams is None:
                    print(
                        f"[{label_tag} DIRECT QDQ][SKIP OUTPUT] {node_label} output {output_idx}: "
                        f"no downstream QuantizeLinear through safe transparent ops for tensor={output_tensor}"
                    )
                    skipped_outputs += 1
                    continue

                pre_qdq_tensor = f"{output_tensor}_pre_direct_qdq"
                new_node.output[output_idx] = pre_qdq_tensor
                base_name = f"{node_label}_output{output_idx}_direct_qdq"
                q_node, dq_node, _ = _make_direct_qdq_pair(
                    base_name=base_name,
                    input_tensor=pre_qdq_tensor,
                    scale_name=qparams["scale"],
                    zero_point_name=qparams["zero_point"],
                    axis=qparams["axis"],
                    dq_output_name=output_tensor,
                )
                suffix_nodes.extend([q_node, dq_node])
                inserted_outputs += 1
                print(
                    f"[{label_tag} DIRECT QDQ][INSERT OUTPUT] {node_label} output {output_idx}: "
                    f"{pre_qdq_tensor} -> QDQ -> {output_tensor}, "
                    f"scale={qparams['scale']}, zp={qparams['zero_point']}, "
                    f"axis={qparams['axis']}, walked={qparams['walked_ops']}"
                )

        new_nodes.extend(prefix_nodes)
        new_nodes.append(new_node)
        new_nodes.extend(suffix_nodes)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return inserted_inputs, skipped_inputs, inserted_outputs, skipped_outputs


def force_direct_qdq_for_matmul_io_model(model: onnx.ModelProto) -> Tuple[int, int, int, int]:
    return force_direct_qdq_for_op_io_model(model, {"MatMul", "Gemm"}, "MatMul")


def force_direct_qdq_outputs_from_input_qparams(
    model: onnx.ModelProto,
    target_node_names: Set[str],
    label: str,
) -> Tuple[int, int]:
    """Add output QDQ when AIMET did not serialize a downstream output encoding.

    This is intentionally limited to known decomposed Linear nodes. The dynamic
    input encoding is already calibrated and provides a valid activation QDQ
    boundary when AIMET leaves the node output floating.
    """
    producer, consumers = build_producer_consumer_maps(model)
    new_nodes = []
    inserted_outputs = 0
    skipped_outputs = 0
    label_tag = label.upper()

    for node_idx, node in enumerate(model.graph.node):
        if node.name not in target_node_names:
            new_nodes.append(node)
            continue

        new_node = copy.deepcopy(node)
        suffix_nodes = []
        node_label = node.name or f"{label}_{node_idx}"
        fallback_qparams = None
        input_producers = [producer.get(input_tensor) for input_tensor in new_node.input]

        # A fused Linear bias Add must inherit activation scale from the preceding
        # MatMul, not the newly quantized bias constant on the other Add input.
        for input_producer in input_producers:
            if input_producer is None or input_producer.op_type != "MatMul":
                continue
            for matmul_input in input_producer.input:
                qparams = _find_upstream_dq_for_direct_input(matmul_input, producer)
                if qparams is not None and not qparams["unsafe_axis"]:
                    fallback_qparams = qparams
                    break
            if fallback_qparams is not None:
                break

        if fallback_qparams is None:
            for input_tensor in new_node.input:
                qparams = _find_upstream_dq_for_direct_input(input_tensor, producer)
                if qparams is not None and not qparams["unsafe_axis"]:
                    fallback_qparams = qparams
                    break

        for output_idx, output_tensor in enumerate(list(new_node.output)):
            if _has_direct_q_output(output_tensor, consumers):
                continue
            if fallback_qparams is None:
                print(
                    f"[{label_tag} DIRECT QDQ][SKIP FALLBACK OUTPUT] "
                    f"{node_label} output {output_idx}: no calibrated dynamic input "
                    "encoding is available"
                )
                skipped_outputs += 1
                continue

            pre_qdq_tensor = f"{output_tensor}_pre_input_scale_qdq"
            new_node.output[output_idx] = pre_qdq_tensor
            q_node, dq_node, _ = _make_direct_qdq_pair(
                base_name=f"{node_label}_output{output_idx}_input_scale_qdq",
                input_tensor=pre_qdq_tensor,
                scale_name=fallback_qparams["scale"],
                zero_point_name=fallback_qparams["zero_point"],
                axis=fallback_qparams["axis"],
                dq_output_name=output_tensor,
            )
            suffix_nodes.extend([q_node, dq_node])
            inserted_outputs += 1
            print(
                f"[{label_tag} DIRECT QDQ][INSERT FALLBACK OUTPUT] "
                f"{node_label} output {output_idx}: reused calibrated input scale="
                f"{fallback_qparams['scale']}, zp={fallback_qparams['zero_point']}"
            )

        new_nodes.append(new_node)
        new_nodes.extend(suffix_nodes)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return inserted_outputs, skipped_outputs


def force_constant_dequantizers_for_fused_linear_blocks(
    model: onnx.ModelProto,
    matmul_node_names: Set[str],
    add_node_names: Set[str],
    label: str,
) -> Tuple[int, int]:
    """Use pre-quantized INT8 initializers followed by DequantizeLinear.

    This matches normal AIMET Linear export: activation input is already DQ,
    while weight and bias are quantized constants consumed directly by DQ nodes.
    No runtime QuantizeLinear is inserted on constant inputs.
    """
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    new_nodes = []
    inserted = 0
    skipped = 0
    label_tag = label.upper()

    def add_quantized_constant(base_name: str, values: np.ndarray) -> Tuple[str, str, str]:
        max_abs = float(np.max(np.abs(values))) if values.size else 0.0
        scale_value = max(max_abs / 127.0, np.finfo(np.float32).tiny)
        quantized_values = np.clip(
            np.rint(values / scale_value), -127, 127
        ).astype(np.int8)
        quantized_name = f"{base_name}_q"
        scale_name = f"{base_name}_scale"
        zero_point_name = f"{base_name}_zero_point"
        model.graph.initializer.extend(
            [
                numpy_helper.from_array(quantized_values, quantized_name),
                numpy_helper.from_array(np.asarray(scale_value, dtype=np.float32), scale_name),
                numpy_helper.from_array(np.asarray(0, dtype=np.int8), zero_point_name),
            ]
        )
        return quantized_name, scale_name, zero_point_name

    for node_idx, node in enumerate(model.graph.node):
        is_matmul = node.name in matmul_node_names and node.op_type == "MatMul"
        is_add = node.name in add_node_names and node.op_type == "Add"
        if not is_matmul and not is_add:
            new_nodes.append(node)
            continue

        new_node = copy.deepcopy(node)
        prefix_nodes = []
        target_indices = [1] if is_matmul else [
            index for index, tensor_name in enumerate(new_node.input)
            if tensor_name in initializers
        ]
        for input_idx in target_indices:
            tensor_name = new_node.input[input_idx]
            initializer = initializers.get(tensor_name)
            if initializer is None:
                print(
                    f"[{label_tag} CONSTANT DQ][SKIP] {node.name} input {input_idx}: "
                    f"expected initializer, got {tensor_name}"
                )
                skipped += 1
                continue

            base_name = f"{node.name}_input{input_idx}_constant"
            quantized_name, scale_name, zero_point_name = add_quantized_constant(
                base_name,
                numpy_helper.to_array(initializer),
            )
            dq_output = f"{base_name}_dq_out"
            dq_node = helper.make_node(
                "DequantizeLinear",
                inputs=[quantized_name, scale_name, zero_point_name],
                outputs=[dq_output],
                name=f"{base_name}_DequantizeLinear",
            )
            prefix_nodes.append(dq_node)
            new_node.input[input_idx] = dq_output
            inserted += 1
            constant_kind = "weight" if is_matmul else "bias"
            print(
                f"[{label_tag} CONSTANT DQ][INSERT] {node.name} {constant_kind}: "
                f"{quantized_name} -> DequantizeLinear -> {dq_output}"
            )

        new_nodes.extend(prefix_nodes)
        new_nodes.append(new_node)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return inserted, skipped


def force_constant_dequantizers_for_all_ffn_and_ego_blocks(
    model: onnx.ModelProto,
) -> Tuple[int, int]:
    """Quantize constant weights/biases for every FFN and requested ego Linear."""
    ego_prefixes = tuple(
        f"/pts_bbox_head/ego_fut_decoder/ego_fut_decoder.{index}/"
        for index in (0, 2, 4)
    )
    matmul_nodes = {
        node.name
        for node in model.graph.node
        if node.op_type == "MatMul"
        and ("/ffns." in node.name or node.name.startswith(ego_prefixes))
    }
    add_nodes = {
        node.name
        for node in model.graph.node
        if node.op_type == "Add"
        and ("/ffns." in node.name or node.name.startswith(ego_prefixes))
    }
    if not matmul_nodes or not add_nodes:
        raise RuntimeError("Could not find FFN/ego MatMul and Add nodes for constant DQ.")
    return force_constant_dequantizers_for_fused_linear_blocks(
        model,
        matmul_nodes,
        add_nodes,
        "FFN and Ego Linear",
    )


ENCODER_FFN_DIRECT_QDQ_MATMUL_NODES = {
    "/pts_bbox_head/encoder/layers.0/ffns.0/layers/layers.0/layers.0.0/MatMul",
    "/pts_bbox_head/encoder/layers.0/ffns.0/layers/layers.1/MatMul",
}
ENCODER_FFN_DIRECT_QDQ_ADD_NODES = {
    "/pts_bbox_head/encoder/layers.0/ffns.0/layers/layers.1/Add",
}


def force_direct_qdq_for_encoder_ffn_matmul_io_model(
    model: onnx.ModelProto,
) -> Tuple[int, int, int, int]:
    """Force direct QDQ around encoder FFN MatMul and its bias Add."""
    expected_nodes = (
        ENCODER_FFN_DIRECT_QDQ_MATMUL_NODES | ENCODER_FFN_DIRECT_QDQ_ADD_NODES
    )
    available_names = {node.name for node in model.graph.node}
    missing_nodes = expected_nodes - available_names
    if missing_nodes:
        raise RuntimeError(
            "Expected encoder FFN MatMul/Add nodes were not found in exported ONNX: "
            f"{sorted(missing_nodes)}"
        )

    # Keep the decomposed Linear fused through its bias Add; only its final Add
    # output receives the forced QDQ boundary below.
    matmul_counts = force_direct_qdq_for_op_io_model(
        model,
        {"MatMul"},
        "Encoder FFN MatMul",
        target_node_names=ENCODER_FFN_DIRECT_QDQ_MATMUL_NODES,
        process_inputs=False,
        process_outputs=False,
    )
    add_counts = force_direct_qdq_for_op_io_model(
        model,
        {"Add"},
        "Encoder FFN Add",
        target_node_names=ENCODER_FFN_DIRECT_QDQ_ADD_NODES,
        process_inputs=False,
        process_outputs=False,
    )
    # Keep layers.1 as a fused Linear boundary: MatMul -> Add -> QDQ.
    fallback_inserted, fallback_skipped = force_direct_qdq_outputs_from_input_qparams(
        model,
        ENCODER_FFN_DIRECT_QDQ_ADD_NODES,
        "Encoder FFN Add",
    )
    inserted_inputs = matmul_counts[0] + add_counts[0]
    skipped_inputs = matmul_counts[1] + add_counts[1]
    inserted_outputs = matmul_counts[2] + add_counts[2] + fallback_inserted
    skipped_outputs = matmul_counts[3] + add_counts[3] + fallback_skipped
    return inserted_inputs, skipped_inputs, inserted_outputs, skipped_outputs


EGO_FUT_DECODER_4_DIRECT_QDQ_MATMUL_NODES = {
    "/pts_bbox_head/ego_fut_decoder/ego_fut_decoder.4/MatMul",
}
EGO_FUT_DECODER_4_DIRECT_QDQ_ADD_NODES = {
    "/pts_bbox_head/ego_fut_decoder/ego_fut_decoder.4/Add",
}


def force_direct_qdq_for_ego_fut_decoder_4_add_model(
    model: onnx.ModelProto,
) -> Tuple[int, int, int, int]:
    """Keep ego_fut_decoder.4 fused through Add and quantize its final output."""
    available_names = {node.name for node in model.graph.node}
    expected_nodes = (
        EGO_FUT_DECODER_4_DIRECT_QDQ_MATMUL_NODES
        | EGO_FUT_DECODER_4_DIRECT_QDQ_ADD_NODES
    )
    missing_nodes = expected_nodes - available_names
    if missing_nodes:
        raise RuntimeError(
            "Expected ego future decoder.4 Add node was not found in exported ONNX: "
            f"{sorted(missing_nodes)}"
        )

    inserted_outputs, skipped_outputs = force_direct_qdq_outputs_from_input_qparams(
        model,
        EGO_FUT_DECODER_4_DIRECT_QDQ_ADD_NODES,
        "Ego Future Decoder.4 Add",
    )
    return 0, 0, inserted_outputs, skipped_outputs


# These are the only structural operators whose missing QDQ boundaries need
# repair after AIMET export. Keep direct MatMul/Conv forcing scoped to its flags.
PROPAGATED_QDQ_TARGET_OPS = {"Reshape", "ScatterND"}


def _is_constant_or_dequantized_constant(
    tensor_name: str,
    producer: Dict[str, Any],
    initializer_names: Set[str],
) -> bool:
    """Return whether a tensor is a constant, including a constant DQ path."""
    if tensor_name in initializer_names:
        return True

    source = producer.get(tensor_name)
    if source is None:
        return False
    if source.op_type == "Constant":
        return True
    if source.op_type == "DequantizeLinear" and source.input:
        return _is_constant_or_dequantized_constant(
            source.input[0], producer, initializer_names
        )
    return False


def _is_fused_matmul_bias_add_edge(
    matmul: Any,
    output_tensor: str,
    consumers: Dict[str, List[Any]],
    producer: Dict[str, Any],
    initializer_names: Set[str],
) -> bool:
    """Detect a decomposed Linear edge: MatMul -> Add(constant bias)."""
    output_consumers = consumers.get(output_tensor, [])
    if len(output_consumers) != 1:
        return False

    add = output_consumers[0]
    if add.op_type != "Add" or output_tensor not in add.input:
        return False

    return any(
        input_tensor != output_tensor
        and _is_constant_or_dequantized_constant(
            input_tensor, producer, initializer_names
        )
        for input_tensor in add.input
    )


def collapse_qdq_between_fused_matmul_and_bias_add(model: onnx.ModelProto) -> int:
    """Remove an exclusive QDQ pair that splits a decomposed Linear in two."""
    producer, consumers = build_producer_consumer_maps(model)
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    nodes_to_remove = set()
    collapsed = 0

    for matmul in model.graph.node:
        if matmul.op_type != "MatMul" or not matmul.output:
            continue
        matmul_output = matmul.output[0]
        quantizers = consumers.get(matmul_output, [])
        if len(quantizers) != 1 or quantizers[0].op_type != "QuantizeLinear":
            continue

        quantizer = quantizers[0]
        if not quantizer.output:
            continue
        dequantizers = consumers.get(quantizer.output[0], [])
        if len(dequantizers) != 1 or dequantizers[0].op_type != "DequantizeLinear":
            continue

        dequantizer = dequantizers[0]
        if not dequantizer.output:
            continue
        adds = consumers.get(dequantizer.output[0], [])
        if len(adds) != 1 or adds[0].op_type != "Add":
            continue

        add = adds[0]
        dq_output = dequantizer.output[0]
        if not any(
            input_tensor != dq_output
            and _is_constant_or_dequantized_constant(
                input_tensor, producer, initializer_names
            )
            for input_tensor in add.input
        ):
            continue

        for input_idx, input_tensor in enumerate(add.input):
            if input_tensor == dq_output:
                add.input[input_idx] = matmul_output
        nodes_to_remove.update((id(quantizer), id(dequantizer)))
        collapsed += 1

    if nodes_to_remove:
        retained_nodes = [
            node for node in model.graph.node if id(node) not in nodes_to_remove
        ]
        del model.graph.node[:]
        model.graph.node.extend(retained_nodes)
    return collapsed


def force_propagated_activation_qdq_pass(model: onnx.ModelProto) -> Tuple[int, int]:
    """Repair QDQ boundaries for the affected structural activation operators."""
    producer, consumers = build_producer_consumer_maps(model)
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    new_nodes = []
    inserted_inputs = 0
    inserted_outputs = 0

    for node_idx, node in enumerate(model.graph.node):
        if node.op_type not in PROPAGATED_QDQ_TARGET_OPS:
            new_nodes.append(node)
            continue

        new_node = copy.deepcopy(node)
        prefix_nodes = []
        suffix_nodes = []
        node_label = node.name or f"Activation_{node_idx}"
        activation_qparams = None

        for input_tensor in new_node.input:
            input_producer = producer.get(input_tensor)
            if (
                new_node.op_type == "Add"
                and input_producer is not None
                and input_producer.op_type == "MatMul"
                and _is_fused_matmul_bias_add_edge(
                    input_producer,
                    input_tensor,
                    consumers,
                    producer,
                    initializer_names,
                )
            ):
                # Preserve Linear as MatMul(weight DQ) -> Add(bias DQ) -> QDQ.
                # Use the MatMul activation encoding for the final Add boundary,
                # never the bias encoding from the other Add input.
                for matmul_input in input_producer.input:
                    qparams = _find_upstream_dq_for_direct_input(
                        matmul_input, producer
                    )
                    if qparams is not None and not qparams["unsafe_axis"]:
                        activation_qparams = qparams
                        break
                continue

            qparams = _find_upstream_dq_for_direct_input(input_tensor, producer)
            if (
                activation_qparams is None
                and qparams is not None
                and not qparams["unsafe_axis"]
            ):
                activation_qparams = qparams

        # Output QDQ already gives every consumer a direct DQ input. Do not add
        # another QDQ before that consumer, which would create DQ -> Q pairs.

        # Only quantize outputs whose data input already has a calibrated encoding.
        if activation_qparams is not None:
            for output_idx, output_tensor in enumerate(list(new_node.output)):
                if (
                    new_node.op_type == "MatMul"
                    and _is_fused_matmul_bias_add_edge(
                        new_node,
                        output_tensor,
                        consumers,
                        producer,
                        initializer_names,
                    )
                ):
                    continue
                # A downstream Q through layout-only ops already establishes this
                # activation boundary; adding another QDQ would double-quantize it.
                if (
                    _has_direct_q_output(output_tensor, consumers)
                    or _find_downstream_q_for_direct_output(output_tensor, consumers) is not None
                ):
                    continue
                pre_qdq_tensor = f"{output_tensor}_pre_propagated_qdq"
                new_node.output[output_idx] = pre_qdq_tensor
                q_node, dq_node, _ = _make_direct_qdq_pair(
                    base_name=f"{node_label}_output{output_idx}_propagated_qdq",
                    input_tensor=pre_qdq_tensor,
                    scale_name=activation_qparams["scale"],
                    zero_point_name=activation_qparams["zero_point"],
                    axis=activation_qparams["axis"],
                    dq_output_name=output_tensor,
                )
                suffix_nodes.extend([q_node, dq_node])
                inserted_outputs += 1

        new_nodes.extend(prefix_nodes)
        new_nodes.append(new_node)
        new_nodes.extend(suffix_nodes)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return inserted_inputs, inserted_outputs


def force_propagated_activation_qdq_model(model: onnx.ModelProto) -> Tuple[int, int, int, int]:
    """Run bounded propagation so QDQ reaches operators after float islands."""
    collapsed = collapse_qdq_between_fused_matmul_and_bias_add(model)
    if collapsed:
        print(f"Collapsed {collapsed} fused MatMul -> QDQ -> Add boundaries.")
    total_inputs = 0
    total_outputs = 0
    for _ in range(4):
        inserted_inputs, inserted_outputs = force_propagated_activation_qdq_pass(model)
        total_inputs += inserted_inputs
        total_outputs += inserted_outputs
        if inserted_inputs == 0 and inserted_outputs == 0:
            break
    return total_inputs, 0, total_outputs, 0


def force_direct_qdq_for_conv_io_model(model: onnx.ModelProto) -> Tuple[int, int, int, int]:
    return force_direct_qdq_for_op_io_model(model, {"Conv"}, "Conv")


def _force_direct_qdq_for_op_io_inplace(
    onnx_path: str,
    apply_fn,
    label: str,
) -> None:
    log_section(f"ONNX Postprocess: Force Direct QDQ For {label} Inputs/Outputs")
    model = onnx.load(onnx_path)
    inserted_i, skipped_i, inserted_o, skipped_o = apply_fn(model)

    try:
        onnx.checker.check_model(model)
    except Exception as exc:
        print(f"[WARN] ONNX checker failed after direct {label} QDQ insertion: {exc}")
        print("[WARN] Saving model anyway because this pass is intended for debug/report extraction.")

    onnx.save(model, onnx_path)
    print(
        f"Direct {label} QDQ postprocess summary: "
        f"inserted_inputs={inserted_i}, skipped_inputs={skipped_i}, "
        f"inserted_outputs={inserted_o}, skipped_outputs={skipped_o}"
    )
    print(f"Updated ONNX in-place: {onnx_path}")


def force_direct_qdq_for_matmul_io_inplace(onnx_path: str) -> None:
    _force_direct_qdq_for_op_io_inplace(onnx_path, force_direct_qdq_for_matmul_io_model, "MatMul")


def force_direct_qdq_for_encoder_ffn_matmul_io_inplace(onnx_path: str) -> None:
    _force_direct_qdq_for_op_io_inplace(
        onnx_path,
        force_direct_qdq_for_encoder_ffn_matmul_io_model,
        "Encoder FFN MatMul",
    )


def force_direct_qdq_for_ego_fut_decoder_4_add_inplace(onnx_path: str) -> None:
    _force_direct_qdq_for_op_io_inplace(
        onnx_path,
        force_direct_qdq_for_ego_fut_decoder_4_add_model,
        "Ego Future Decoder.4 Add",
    )


def force_constant_dequantizers_for_all_ffn_and_ego_blocks_model(
    model: onnx.ModelProto,
) -> Tuple[int, int, int, int]:
    """Adapt constant-DQ counters to the common postprocess summary format."""
    inserted, skipped = force_constant_dequantizers_for_all_ffn_and_ego_blocks(model)
    return inserted, skipped, 0, 0


def force_constant_dequantizers_for_all_ffn_and_ego_blocks_inplace(onnx_path: str) -> None:
    _force_direct_qdq_for_op_io_inplace(
        onnx_path,
        force_constant_dequantizers_for_all_ffn_and_ego_blocks_model,
        "FFN and Ego Linear Constant DQ",
    )


def collapse_qdq_between_fused_matmul_and_bias_add_model(
    model: onnx.ModelProto,
) -> Tuple[int, int, int, int]:
    """Adapt fused-Linear collapse counters to the common postprocess format."""
    return 0, 0, collapse_qdq_between_fused_matmul_and_bias_add(model), 0


def collapse_qdq_between_fused_matmul_and_bias_add_inplace(onnx_path: str) -> None:
    _force_direct_qdq_for_op_io_inplace(
        onnx_path,
        collapse_qdq_between_fused_matmul_and_bias_add_model,
        "Fused MatMul Add QDQ Collapse",
    )


def force_propagated_activation_qdq_inplace(onnx_path: str) -> None:
    _force_direct_qdq_for_op_io_inplace(
        onnx_path,
        force_propagated_activation_qdq_model,
        "Propagated Activation",
    )


def force_direct_qdq_for_conv_io_inplace(onnx_path: str) -> None:
    _force_direct_qdq_for_op_io_inplace(onnx_path, force_direct_qdq_for_conv_io_model, "Conv")


# -----------------------------------------------------------------------------
# CLI and main
# -----------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description="Quantize SSR with AIMET AMP.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--allow_cpu_fallback", action="store_true")
    parser.add_argument("--work_dir", type=str, default=DEFAULT_WORK_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--cfg-options", nargs="+", action=DictAction)

    parser.add_argument("--config_path", type=str, default=None)
    parser.add_argument("--quant_scheme", type=str, default="tf_enhanced", choices=["tf", "tf_enhanced"])
    parser.add_argument("--default_output_bw", type=int, default=8)
    parser.add_argument("--default_param_bw", type=int, default=8)
    parser.add_argument("--calib_batches", type=int, default=100)
    parser.add_argument("--calib_max_samples", type=int, default=-1)
    parser.add_argument("--enable_bn_fold", action="store_true")

    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--allowed_accuracy_drop", type=float, default=0.005)
    parser.add_argument("--amp_results_dir", type=str, default=None)
    parser.add_argument("--reuse_amp_cache", action="store_true")
    parser.add_argument("--enable_amp_phase3", action="store_true")
    parser.add_argument("--amp_eval_batches", type=int, default=4)
    parser.add_argument("--amp_eval_max_samples", type=int, default=-1)

    parser.add_argument("--export_prefix", type=str, default=DEFAULT_EXPORT_PREFIX)
    parser.add_argument("--skip_aimet_export", action="store_true")
    parser.add_argument("--skip_onnx_export", action="store_true")
    parser.add_argument("--aimet_export_device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--onnx_opset", type=int, default=21)
    parser.add_argument("--optimize_onnx", action="store_true")
    parser.add_argument("--skip_quant_param_report", action="store_true")
    parser.add_argument("--quant_param_report_dir", type=str, default=None)
    return parser.parse_args(argv)


def main(args) -> None:
    args.config = resolve_project_path(args.config)
    args.checkpoint = resolve_project_path(args.checkpoint)
    args.work_dir = resolve_project_path(args.work_dir)
    args.config_path = resolve_project_path(args.config_path)
    if args.amp_results_dir is None:
        args.amp_results_dir = osp.join(args.work_dir, "amp")
    else:
        args.amp_results_dir = resolve_project_path(args.amp_results_dir)
    args.quant_param_report_dir = resolve_project_path(args.quant_param_report_dir)

    runtime_device = resolve_device(args.device, args.allow_cpu_fallback)
    args.device = str(runtime_device)
    if args.aimet_export_device == "cuda":
        args.aimet_export_device = args.device

    os.makedirs(args.work_dir, exist_ok=True)
    if args.config_path is None:
        args.config_path = osp.join(args.work_dir, "ssr_all_symmetric.json")
        write_all_symmetric_config(args.config_path)

    if not osp.exists(args.config):
        raise FileNotFoundError(f"SSR config not found: {args.config}")
    if not osp.exists(args.checkpoint):
        raise FileNotFoundError(f"SSR checkpoint not found: {args.checkpoint}")
    if not osp.exists(args.config_path):
        raise FileNotFoundError(f"AIMET config not found: {args.config_path}")

    set_all_seeds(args.seed, args.deterministic, runtime_device)

    log_section("Configuration")
    print(f"SSR config:        {args.config}")
    print(f"SSR checkpoint:    {args.checkpoint}")
    print(f"AIMET config:      {args.config_path}")
    print(f"Work dir:          {args.work_dir}")
    print(f"Runtime device:    {args.device}")

    log_section("Build Data And FP32 Model")
    cfg, dataset, data_loader = build_eval_loader(
        args.config,
        cfg_options=args.cfg_options,
        is_calib=True,
    )
    model, _ = load_default_model(
        cfg,
        args.checkpoint,
        dataset=dataset,
        fuse_conv_bn=False,
        map_location=args.device,
    )

    fp32_model = AutoMatMulWrapper(
        model,
        max_matmul_ops=2048,
    ).to(runtime_device).eval()

    fp32_model = AimetTraceWrapper(model=fp32_model).to(runtime_device).eval()

    first_batch = prepare_batch(next(iter(data_loader)), runtime_device)
    fp32_model.set_batch(first_batch)
    real_img = ensure_trace_img_shape(extract_single_img(first_batch))
    dummy_input = torch.zeros_like(real_img, device=runtime_device)
    print(f"Dummy input shape: {tuple(dummy_input.shape)}")

    log_section("Prepare AIMET QuantSim")
    maybe_fold_batch_norms(fp32_model, dummy_input, args.enable_bn_fold)
    sim = create_sim(fp32_model, dummy_input, args)
    set_all_active_quantizers_symmetric(sim.model)
    force_all_matmul_quantizers(sim)
    force_all_linear_quantizers(sim)

    log_section("Compute INT8 Encodings")
    start = time.time()
    sim.compute_encodings(
        forward_pass_callback=calibration_forward_pass,
        forward_pass_callback_args=(
            data_loader,
            args.device,
            args.calib_batches,
            args.calib_max_samples,
        ),
    )
    print(f"Initial encoding pass finished in {time.time() - start:.2f}s")

    if not args.no_amp:
        log_section("Run AIMET AMP")
        pareto_front = run_amp(sim, fp32_model, dummy_input, data_loader, args)
        try:
            print(f"AMP pareto entries: {len(pareto_front)}")
        except TypeError:
            print("AMP completed.")

        log_section("Recompute Encodings After AMP")
        start = time.time()
        sim.compute_encodings(
            forward_pass_callback=calibration_forward_pass,
            forward_pass_callback_args=(
                data_loader,
                args.device,
                args.calib_batches,
                args.calib_max_samples,
            ),
        )
        print(f"Final encoding pass finished in {time.time() - start:.2f}s")

    log_section("Export")
    if not args.skip_aimet_export:
        export_aimet_artifacts(sim, first_batch, dummy_input, args)
    if not args.skip_onnx_export:
        onnx_path = export_qdq_onnx(sim, first_batch, dummy_input, args)
        if not args.skip_quant_param_report:
            export_quant_param_report(onnx_path, args)
        maybe_optimize_onnx(onnx_path, args)

    rank, _ = get_dist_info()
    if rank == 0:
        log_section("Done")


if __name__ == "__main__":
    main(parse_args())
