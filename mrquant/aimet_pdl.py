#!/usr/bin/env python3
"""AIMET AMP/QDQ quantization flow for the PDL model.

This is the PDL counterpart of ``aimet_ssr.py``.  It keeps the ViT-style AIMET
recipe and intentionally leaves out the older PDL PTQ experiments:

  1. Build the FP32 PDL model and calibration loader.
  2. Create a symmetric AIMET QDQ config when one is not provided.
  3. Create QuantizationSimModel with a tensor-only trace wrapper.
  4. Force Conv input/output activation quantizers on before calibration.
  5. Compute encodings, optionally run AMP, recompute encodings, and export.

The important PDL-specific detail is step 4.  The custom PDL ``Conv2d`` AIMET
wrapper exposes input/output quantizer slots, but initializes them to ``None``.
This script fills those slots with real activation QDQ quantizers so exported
ONNX contains Conv input and Conv output activation scales.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import os.path as osp
import pickle
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple


# -----------------------------------------------------------------------------
# Project path setup
# -----------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
SSR_ROOT = THIS_DIR.parent
WORKSPACE_ROOT = SSR_ROOT.parent
PDL_ROOT = WORKSPACE_ROOT / "QuantPDL"

for path in (os.environ.get("PY_DEPS_DIR"), str(WORKSPACE_ROOT)):
    if path and path not in sys.path:
        sys.path.insert(0, path)

# Keep QuantPDL ahead of QuantizedSSR because both repos contain modules named
# ``model``, ``evaluation``, ``quantization``, and ``utils``.
if str(PDL_ROOT) in sys.path:
    sys.path.remove(str(PDL_ROOT))
sys.path.insert(0, str(PDL_ROOT))


import numpy as np
import onnx
import torch
import torch.nn as nn
from onnx import numpy_helper

try:
    from aimet_torch.common.defs import CallbackFunc, QuantScheme, QuantizationDataType
except ImportError:  # pragma: no cover - older AIMET fallback
    from aimet_common.defs import CallbackFunc, QuantScheme, QuantizationDataType

from aimet_torch import onnx as aimet_onnx_export
from aimet_torch.amp.mixed_precision_algo import GreedyMixedPrecisionAlgo
from aimet_torch.batch_norm_fold import fold_all_batch_norms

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

try:
    from aimet_torch.quantization.affine import QuantizeDequantize
except ImportError:  # pragma: no cover - older AIMET fallback
    from aimet_torch.v2.quantization.affine import QuantizeDequantize

# PDL imports.  The semantic/embeded imports are intentional side effects: they
# register the PDL DummyQuant wrappers when AIMET is available.
from model import embeded_head as _embeded_head  # noqa: F401
from model import semantic_head as _semantic_head  # noqa: F401
from model.conv2d import Conv2d
from model.pdl import DEEPLAB_V3_PLUS, PANOPTIC_DEEPLAB, build_model
from model.quantized_conv2d import QuantizedConv2d  # noqa: F401
from quantization.calibration_dataset import (
    create_calibration_loader,
    dedupe_image_paths,
    sample_calibration_images,
)
from quantization.quantize_function import AimetTraceWrapper
from utils.image_loader import load_images


warnings.filterwarnings("ignore")


# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
DEFAULT_WEIGHTS_PATH = PDL_ROOT / "weights" / "model_final_bd324a.pkl"
DEFAULT_WORK_DIR = THIS_DIR / "quantized_export_pdl"
DEFAULT_EXPORT_PREFIX = "panoptic_deeplab_amp"
TARGET_ONNX_OPS = {"Conv", "Gemm", "MatMul", "Linear", "Concat", "Add"}
QPARAM_TRANSPARENT_PRODUCER_OPS = {
    "BatchNormalization",
    "Cast",
    "Clip",
    "Flatten",
    "Identity",
    "Relu",
    "Reshape",
    "Squeeze",
    "Transpose",
    "Unsqueeze",
}
QPARAM_TRANSPARENT_CONSUMER_OPS = QPARAM_TRANSPARENT_PRODUCER_OPS


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------
def log_section(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def resolve_path(path: Optional[str], base: Path = WORKSPACE_ROOT) -> Optional[str]:
    if path is None:
        return None
    path_obj = Path(path)
    if path_obj.is_absolute():
        return str(path_obj)
    if path_obj.parts and path_obj.parts[0] in {"QuantPDL", "QuantizedSSR"}:
        return str((WORKSPACE_ROOT / path_obj).resolve())
    cwd_candidate = Path.cwd() / path_obj
    if cwd_candidate.exists():
        return str(cwd_candidate.resolve())
    return str((base / path_obj).resolve())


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


def resolve_export_device(requested: str, runtime_device: torch.device) -> torch.device:
    if requested in {"runtime", "same"}:
        return runtime_device
    return resolve_device(requested, allow_cpu_fallback=False)


def set_all_seeds(seed: Optional[int], device: torch.device) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def quant_scheme_from_name(name: str) -> QuantScheme:
    scheme_map = {
        "tf": QuantScheme.post_training_tf,
        "tf_enhanced": QuantScheme.post_training_tf_enhanced,
    }
    return scheme_map.get(name, QuantScheme.post_training_tf_enhanced)


def output_names_for_model(model: nn.Module, dummy_input: torch.Tensor, model_category_const: str) -> Sequence[str]:
    expected = (
        ["semantic_logits"]
        if model_category_const == DEEPLAB_V3_PLUS
        else ["semantic_logits", "center_heatmap", "offset_map"]
    )
    with torch.no_grad():
        outputs = model(dummy_input)
    actual_count = count_tensor_outputs(outputs)
    if actual_count == len(expected):
        return expected
    if actual_count <= 1:
        return ["output"]
    return [f"output_{idx}" for idx in range(actual_count)]


def count_tensor_outputs(obj: Any) -> int:
    if torch.is_tensor(obj):
        return 1
    if isinstance(obj, dict):
        return sum(count_tensor_outputs(obj[key]) for key in sorted(obj.keys()))
    if isinstance(obj, (list, tuple)):
        return sum(count_tensor_outputs(item) for item in obj)
    return 0


def move_to_device(obj: Any, device: torch.device, non_blocking: bool = True) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device=device, non_blocking=non_blocking)
    if isinstance(obj, list):
        return [move_to_device(item, device, non_blocking) for item in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(item, device, non_blocking) for item in obj)
    if isinstance(obj, dict):
        return {key: move_to_device(value, device, non_blocking) for key, value in obj.items()}
    return obj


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


# -----------------------------------------------------------------------------
# AIMET config and quantizer forcing
# -----------------------------------------------------------------------------
def write_pdl_symmetric_config(config_path: str) -> str:
    """Write a PDL-friendly symmetric config.

    Conv input quantization is intentionally forced on the modules after QuantSim
    creation instead of being expressed through ``op_type.Conv.is_input_quantized``.
    Some AIMET versions can report conflicting tensor settings when config-level
    input quantization meets model-input or adjacent-op rules.
    """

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


def quantizer_is_active(quantizer: Optional[nn.Module]) -> bool:
    if quantizer is None:
        return False
    enabled = getattr(quantizer, "enabled", None)
    if enabled is None:
        return True
    return bool(enabled)


def module_device(module: nn.Module, fallback: torch.device) -> torch.device:
    for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
        return tensor.device
    return fallback


def find_activation_quantizer_template(model: nn.Module) -> Optional[nn.Module]:
    for name, module in model.named_modules():
        if ".input_quantizers" in name or ".output_quantizers" in name:
            continue
        if ".param_quantizers" in name:
            continue

        for attr in ("output_quantizers", "input_quantizers"):
            quantizers = getattr(module, attr, None)
            if quantizers is None:
                continue
            for quantizer in quantizers:
                if quantizer is not None:
                    print(f"Using activation quantizer template from {name}.{attr}")
                    return copy.deepcopy(quantizer)
    return None


def make_activation_quantizer(
    template: Optional[nn.Module],
    device: torch.device,
    bitwidth: int,
    symmetric: bool = True,
) -> nn.Module:
    if template is not None:
        quantizer = copy.deepcopy(template)
    else:
        quantizer = QuantizeDequantize(shape=(), bitwidth=bitwidth, symmetric=symmetric)
    quantizer = quantizer.to(device)
    if hasattr(quantizer, "enabled"):
        quantizer.enabled = True
    if hasattr(quantizer, "symmetric"):
        quantizer.symmetric = symmetric
    return quantizer


def ensure_quantizer_list(module: nn.Module, attr: str) -> nn.ModuleList:
    quantizers = getattr(module, attr, None)
    if isinstance(quantizers, nn.ModuleList):
        return quantizers
    if quantizers is None:
        quantizers = nn.ModuleList()
    else:
        quantizers = nn.ModuleList(list(quantizers))
    setattr(module, attr, quantizers)
    return quantizers


def is_conv_module(module: nn.Module) -> bool:
    cls_name = module.__class__.__name__
    return (
        isinstance(module, nn.Conv2d)
        or isinstance(module, Conv2d)
        or cls_name in {"QuantizedConv2d"}
    )


def force_conv_input_output_quantizers(
    sim: QuantizationSimModel,
    default_output_bw: int,
    runtime_device: torch.device,
) -> Dict[str, int]:
    """Ensure every AIMET-quantized Conv layer has input and output QDQ."""

    template = find_activation_quantizer_template(sim.model)
    stats = {
        "conv_modules": 0,
        "input_created": 0,
        "output_created": 0,
        "input_enabled": 0,
        "output_enabled": 0,
        "param_enabled": 0,
        "without_quantizer_slots": 0,
    }

    for name, module in sim.model.named_modules():
        if ".input_quantizers" in name or ".output_quantizers" in name or ".param_quantizers" in name:
            continue
        if not is_conv_module(module):
            continue

        stats["conv_modules"] += 1
        if not hasattr(module, "input_quantizers") or not hasattr(module, "output_quantizers"):
            stats["without_quantizer_slots"] += 1
            print(f"[WARN] Conv module has no AIMET activation quantizer slots: {name}")
            continue

        device = module_device(module, runtime_device)

        input_quantizers = ensure_quantizer_list(module, "input_quantizers")
        while len(input_quantizers) < 1:
            input_quantizers.append(None)
        if input_quantizers[0] is None:
            input_quantizers[0] = make_activation_quantizer(template, device, default_output_bw)
            stats["input_created"] += 1
        if hasattr(input_quantizers[0], "enabled"):
            input_quantizers[0].enabled = True
        stats["input_enabled"] += int(quantizer_is_active(input_quantizers[0]))

        output_quantizers = ensure_quantizer_list(module, "output_quantizers")
        while len(output_quantizers) < 1:
            output_quantizers.append(None)
        if output_quantizers[0] is None:
            output_quantizers[0] = make_activation_quantizer(template, device, default_output_bw)
            stats["output_created"] += 1
        if hasattr(output_quantizers[0], "enabled"):
            output_quantizers[0].enabled = True
        stats["output_enabled"] += int(quantizer_is_active(output_quantizers[0]))

        param_quantizers = getattr(module, "param_quantizers", None)
        if param_quantizers is not None:
            for quantizer in param_quantizers.values():
                if quantizer is not None and hasattr(quantizer, "enabled"):
                    quantizer.enabled = True
                stats["param_enabled"] += int(quantizer_is_active(quantizer))

    print(
        "Conv quantizer forcing: "
        f"conv_modules={stats['conv_modules']}, "
        f"input_created={stats['input_created']}, "
        f"output_created={stats['output_created']}, "
        f"input_active={stats['input_enabled']}, "
        f"output_active={stats['output_enabled']}, "
        f"param_active={stats['param_enabled']}, "
        f"without_slots={stats['without_quantizer_slots']}"
    )
    return stats


def set_all_active_quantizers_symmetric(model: nn.Module) -> None:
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


# -----------------------------------------------------------------------------
# Calibration and AMP
# -----------------------------------------------------------------------------
def collect_calibration_data(args) -> Tuple[Any, List[str], int]:
    print("Collecting calibration images...")
    all_calib_images = load_images(args.calib_images, num_iters=-1, recursive=True)
    unique_calib_images = dedupe_image_paths(all_calib_images)
    duplicate_count = len(all_calib_images) - len(unique_calib_images)
    calib_images = sample_calibration_images(unique_calib_images, args.num_calib, args.seed)

    print(f"Found {len(all_calib_images)} candidate calibration images")
    if duplicate_count > 0:
        print(f"Removed {duplicate_count} duplicate calibration image paths before sampling")
    print(f"Found {len(unique_calib_images)} unique calibration images")
    print(f"Using {len(calib_images)} images for calibration")

    calib_size = args.calib_size if args.calib_size is not None else len(calib_images)
    if calib_size <= 0:
        raise ValueError("calib_size must be > 0")
    if calib_size > len(calib_images):
        print(
            "Requested calib_size is larger than the sampled calibration set; "
            "calibration will wrap and reuse images from the beginning."
        )
    print(f"compute_encodings will consume {calib_size} images")

    calib_loader = create_calibration_loader(
        calib_image_paths=calib_images,
        image_width=args.image_width,
        image_height=args.image_height,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    return calib_loader, calib_images, calib_size


@torch.no_grad()
def calibration_forward_pass(model: nn.Module, callback_args: Tuple[Any, ...]) -> None:
    dataloader, device, max_batches, max_samples = callback_args
    device = torch.device(device)
    max_batches = resolve_limit(max_batches)
    max_samples = resolve_limit(max_samples)

    if len(dataloader) == 0:
        raise ValueError("Calibration dataloader is empty.")

    processed_samples = 0
    processed_batches = 0
    loader_iter = iter(dataloader)
    wrap_allowed = max_samples is not None

    model.eval()
    while True:
        if max_batches is not None and processed_batches >= max_batches:
            break
        if max_samples is not None and processed_samples >= max_samples:
            break
        if max_batches is None and max_samples is None and processed_batches >= len(dataloader):
            break

        try:
            images = next(loader_iter)
        except StopIteration:
            if not wrap_allowed or processed_samples == 0:
                break
            loader_iter = iter(dataloader)
            images = next(loader_iter)

        images = images.to(device=device, dtype=torch.float32, non_blocking=True)
        _ = model(images)
        processed_batches += 1
        processed_samples += int(images.shape[0])

    if processed_samples == 0:
        raise RuntimeError("Calibration forward pass processed no samples.")
    print(f"Calibration pass processed batches={processed_batches}, samples={processed_samples}")


@torch.no_grad()
def amp_proxy_eval_callback(model: nn.Module, callback_args: Tuple[Any, ...]) -> float:
    fp32_model, dataloader, device, max_batches, max_samples = callback_args
    device = torch.device(device)
    max_batches = resolve_limit(max_batches)
    max_samples = resolve_limit(max_samples)

    model.eval()
    fp32_model.eval()
    sum_sq_error = 0.0
    sum_sq_ref = 0.0
    compared_tensors = 0
    processed_samples = 0

    for batch_idx, images in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device=device, dtype=torch.float32, non_blocking=True)
        ref_outputs = fp32_model(images)
        test_outputs = model(images)

        for ref, test in iter_tensor_pairs(ref_outputs, test_outputs):
            ref = torch.nan_to_num(ref.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            test = torch.nan_to_num(test.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            sum_sq_error += float(torch.sum((test - ref) ** 2).item())
            sum_sq_ref += float(torch.sum(ref ** 2).item())
            compared_tensors += 1

        processed_samples += int(images.shape[0])
        if max_samples is not None and processed_samples >= max_samples:
            break

    if compared_tensors == 0:
        raise RuntimeError("AMP proxy evaluation found no comparable tensor outputs.")

    normalized_mse = sum_sq_error / max(sum_sq_ref, 1e-12)
    score = -normalized_mse
    print(
        "AMP proxy score "
        f"{score:.8f} (-normalized_mse), samples={processed_samples}, tensors={compared_tensors}"
    )
    return score


def build_amp_candidates() -> Sequence[Tuple[Tuple[int, QuantizationDataType], Tuple[int, QuantizationDataType]]]:
    return [
        ((16, QuantizationDataType.float), (16, QuantizationDataType.float)),
        ((8, QuantizationDataType.int), (8, QuantizationDataType.int)),
    ]


def run_amp(
    sim: QuantizationSimModel,
    fp32_model: nn.Module,
    dummy_input: torch.Tensor,
    calib_loader,
    calib_size: int,
    args,
) -> Any:
    GreedyMixedPrecisionAlgo.ENABLE_CONVERT_OP_REDUCTION = bool(args.enable_amp_phase3)
    candidates = build_amp_candidates()

    forward_pass_callback = CallbackFunc(
        calibration_forward_pass,
        func_callback_args=(
            calib_loader,
            args.device,
            args.calib_batches,
            calib_size,
        ),
    )
    eval_callback = CallbackFunc(
        amp_proxy_eval_callback,
        func_callback_args=(
            fp32_model,
            calib_loader,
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


def create_sim(model: nn.Module, dummy_input: torch.Tensor, args) -> QuantizationSimModel:
    kwargs = dict(
        model=model.to(dummy_input.device).eval(),
        quant_scheme=quant_scheme_from_name(args.quant_scheme),
        dummy_input=dummy_input,
        default_output_bw=args.default_output_bw,
        default_param_bw=args.default_param_bw,
        config_file=args.config_file,
    )
    try:
        return QuantizationSimModel(**kwargs, in_place=False)
    except TypeError as exc:
        if "in_place" not in str(exc):
            raise
        print("AIMET build does not accept in_place=False; using a copied model for QuantSim.")
        kwargs["model"] = copy.deepcopy(model).to(dummy_input.device).eval()
        return QuantizationSimModel(**kwargs)


# -----------------------------------------------------------------------------
# Export
# -----------------------------------------------------------------------------
def export_aimet_artifacts(
    sim: QuantizationSimModel,
    dummy_input: torch.Tensor,
    export_device: torch.device,
    args,
) -> None:
    export_dir = osp.join(args.work_dir, args.export_prefix)
    os.makedirs(export_dir, exist_ok=True)

    sim.model.to(export_device).eval()
    export_dummy = dummy_input.to(export_device)
    print(f"Exporting AIMET artifacts to: {export_dir}")
    sim.export(
        path=export_dir,
        filename_prefix=args.export_prefix,
        dummy_input=export_dummy,
    )


def export_qdq_onnx(
    sim: QuantizationSimModel,
    dummy_input: torch.Tensor,
    export_device: torch.device,
    model_category_const: str,
    args,
) -> str:
    onnx_dir = osp.join(args.work_dir, "onnx")
    os.makedirs(onnx_dir, exist_ok=True)
    onnx_path = osp.join(onnx_dir, f"{args.export_prefix}.onnx")

    sim.model.to(export_device).eval()
    export_dummy = dummy_input.to(export_device)
    output_names = output_names_for_model(sim.model, export_dummy, model_category_const)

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

    print(f"Exported QDQ ONNX to: {onnx_path}")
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
        "note": "Output does not feed QuantizeLinear through the transparent-op search.",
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

    with open(csv_out, "w", encoding="utf-8", newline="") as f:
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
    report = collect_target_op_quant_params(onnx_path)
    report_dir = args.quant_param_report_dir or osp.join(args.work_dir, "reports")
    os.makedirs(report_dir, exist_ok=True)
    json_path = osp.join(report_dir, f"{args.export_prefix}_qdq_params.json")
    csv_path = osp.join(report_dir, f"{args.export_prefix}_qdq_params.csv")
    write_quant_param_report(report, json_path, csv_path)

    total = 0
    missing = 0
    for node_item in report:
        for input_item in node_item["inputs"]:
            total += 1
            missing += input_item["quant_params"].get("scale") is None
        for output_item in node_item["outputs"]:
            for params in output_item["quant_params"]:
                total += 1
                missing += params.get("scale") is None
        for key in ("weight", "bias"):
            if node_item[key] is not None:
                total += 1
                missing += node_item[key]["quant_params"].get("scale") is None

    print(f"Quant-param report written to: {json_path}")
    print(f"Quant-param report CSV: {csv_path}")
    print(f"Quant-param report tensor entries: {total}, missing_scale_entries: {missing}")
    return json_path, csv_path


# -----------------------------------------------------------------------------
# CLI and main
# -----------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description="Quantize PDL with AIMET AMP/QDQ.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--allow_cpu_fallback", action="store_true")
    parser.add_argument("--seed", type=int, default=16)

    parser.add_argument("--image_height", type=int, default=512, help="input image height")
    parser.add_argument("--image_width", type=int, default=1024, help="input image width")
    parser.add_argument(
        "--weights_path",
        type=str,
        default=str(DEFAULT_WEIGHTS_PATH),
        help="path to FP32 PDL weights",
    )
    parser.add_argument(
        "--model_category",
        type=str,
        default="PANOPTIC_DEEPLAB",
        choices=["DEEPLAB_V3_PLUS", "PANOPTIC_DEEPLAB"],
        help="semantic-only or full panoptic model",
    )
    parser.add_argument(
        "--calib_images",
        type=str,
        required=True,
        help="image file or folder used for AIMET calibration",
    )
    parser.add_argument("--num_calib", type=int, default=800, help="number of calibration images to sample")
    parser.add_argument(
        "--calib_size",
        type=int,
        default=None,
        help="total images to feed into compute_encodings; wraps around the loader if needed",
    )
    parser.add_argument(
        "--calib_batches",
        type=int,
        default=-1,
        help="optional batch cap for compute_encodings; <=0 means no batch cap",
    )
    parser.add_argument("--batch_size", type=int, default=1, help="AIMET calibration batch size")
    parser.add_argument("--num_workers", type=int, default=2, help="dataloader workers")

    parser.add_argument("--quant_scheme", type=str, default="tf_enhanced", choices=["tf", "tf_enhanced"])
    parser.add_argument("--default_output_bw", type=int, default=8, help="activation bitwidth")
    parser.add_argument("--default_param_bw", type=int, default=8, help="parameter bitwidth")
    parser.add_argument(
        "--config_file",
        type=str,
        default=None,
        help="AIMET config file; if omitted, a PDL symmetric QDQ config is written in work_dir",
    )
    parser.add_argument("--enable_bn_fold", action="store_true", help="apply AIMET BN folding before QuantSim")

    parser.add_argument("--no_amp", action="store_true", help="skip AIMET automatic mixed precision")
    parser.add_argument("--allowed_accuracy_drop", type=float, default=0.005)
    parser.add_argument("--amp_results_dir", type=str, default=None)
    parser.add_argument("--reuse_amp_cache", action="store_true")
    parser.add_argument("--enable_amp_phase3", action="store_true")
    parser.add_argument("--amp_eval_batches", type=int, default=4)
    parser.add_argument("--amp_eval_max_samples", type=int, default=-1)

    parser.add_argument("--work_dir", type=str, default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--export_prefix", type=str, default=DEFAULT_EXPORT_PREFIX)
    parser.add_argument("--skip_aimet_export", action="store_true")
    parser.add_argument("--skip_onnx_export", action="store_true")
    parser.add_argument(
        "--export_device",
        type=str,
        default="runtime",
        help="runtime, same, cpu, cuda, or cuda:N",
    )
    parser.add_argument("--onnx_opset", type=int, default=20)
    parser.add_argument("--optimize_onnx", action="store_true")
    parser.add_argument("--skip_quant_param_report", action="store_true")
    parser.add_argument("--quant_param_report_dir", type=str, default=None)
    parser.add_argument(
        "--save_quant_checkpoint",
        type=str,
        default=None,
        help="optional path to pickle the AIMET QuantizationSimModel",
    )
    return parser.parse_args(argv)


def main(args) -> None:
    if args.batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if args.num_calib < 1:
        raise ValueError("num_calib must be >= 1")

    args.weights_path = resolve_path(args.weights_path, PDL_ROOT)
    args.calib_images = resolve_path(args.calib_images, WORKSPACE_ROOT)
    args.work_dir = resolve_path(args.work_dir, WORKSPACE_ROOT)
    args.config_file = resolve_path(args.config_file, WORKSPACE_ROOT)
    args.amp_results_dir = resolve_path(args.amp_results_dir, WORKSPACE_ROOT)
    args.quant_param_report_dir = resolve_path(args.quant_param_report_dir, WORKSPACE_ROOT)
    args.save_quant_checkpoint = resolve_path(args.save_quant_checkpoint, WORKSPACE_ROOT)

    runtime_device = resolve_device(args.device, args.allow_cpu_fallback)
    args.device = str(runtime_device)
    export_device = resolve_export_device(args.export_device, runtime_device)

    os.makedirs(args.work_dir, exist_ok=True)
    if args.config_file is None:
        args.config_file = osp.join(args.work_dir, "pdl_conv_io_qdq_config.json")
        write_pdl_symmetric_config(args.config_file)
    if args.amp_results_dir is None:
        args.amp_results_dir = osp.join(args.work_dir, "amp")

    if not osp.exists(args.weights_path):
        raise FileNotFoundError(f"PDL weights not found: {args.weights_path}")
    if not osp.exists(args.calib_images):
        raise FileNotFoundError(f"Calibration path not found: {args.calib_images}")
    if not osp.exists(args.config_file):
        raise FileNotFoundError(f"AIMET config not found: {args.config_file}")

    if args.save_quant_checkpoint is not None:
        save_dir = osp.dirname(args.save_quant_checkpoint)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

    set_all_seeds(args.seed, runtime_device)

    log_section("Configuration")
    print(f"PDL root:          {PDL_ROOT}")
    print(f"Weights:           {args.weights_path}")
    print(f"Calibration data:  {args.calib_images}")
    print(f"AIMET config:      {args.config_file}")
    print(f"Work dir:          {args.work_dir}")
    print(f"Runtime device:    {args.device}")
    print(f"Export device:     {export_device}")
    print(f"AMP enabled:       {not args.no_amp}")

    log_section("Build Data And FP32 Model")
    calib_loader, _calib_images, calib_size = collect_calibration_data(args)

    print("Loading FP32 PDL model...")
    model, model_category_const = build_model(
        weights_path=args.weights_path,
        model_category=args.model_category,
        image_height=args.image_height,
        image_width=args.image_width,
        device=args.device,
    )
    model = model.to(runtime_device).eval()
    fp32_model = AimetTraceWrapper(
        model=model,
        model_category_const=model_category_const,
    ).to(runtime_device).eval()

    dummy_input = torch.randn(
        1,
        3,
        args.image_height,
        args.image_width,
        device=runtime_device,
    )
    print(f"Dummy input shape: {tuple(dummy_input.shape)}")

    log_section("Prepare AIMET QuantSim")
    maybe_fold_batch_norms(fp32_model, dummy_input, args.enable_bn_fold)
    sim = create_sim(fp32_model, dummy_input, args)
    force_conv_input_output_quantizers(sim, args.default_output_bw, runtime_device)
    set_all_active_quantizers_symmetric(sim.model)

    log_section("Compute INT8 Encodings")
    start = time.time()
    sim.compute_encodings(
        forward_pass_callback=calibration_forward_pass,
        forward_pass_callback_args=(
            calib_loader,
            args.device,
            args.calib_batches,
            calib_size,
        ),
    )
    print(f"Initial encoding pass finished in {time.time() - start:.2f}s")

    if not args.no_amp:
        log_section("Run AIMET AMP")
        pareto_front = run_amp(sim, fp32_model, dummy_input, calib_loader, calib_size, args)
        try:
            print(f"AMP pareto entries: {len(pareto_front)}")
        except TypeError:
            print("AMP completed.")

        log_section("Recompute Encodings After AMP")
        start = time.time()
        sim.compute_encodings(
            forward_pass_callback=calibration_forward_pass,
            forward_pass_callback_args=(
                calib_loader,
                args.device,
                args.calib_batches,
                calib_size,
            ),
        )
        print(f"Final encoding pass finished in {time.time() - start:.2f}s")

    if args.save_quant_checkpoint is not None:
        with open(args.save_quant_checkpoint, "wb") as f:
            pickle.dump(sim, f)
        print(f"Saved AIMET sim checkpoint to: {args.save_quant_checkpoint}")

    log_section("Export")
    if not args.skip_aimet_export:
        export_aimet_artifacts(sim, dummy_input, export_device, args)
    if not args.skip_onnx_export:
        onnx_path = export_qdq_onnx(sim, dummy_input, export_device, model_category_const, args)
        if not args.skip_quant_param_report:
            export_quant_param_report(onnx_path, args)
        maybe_optimize_onnx(onnx_path, args)

    log_section("Done")


if __name__ == "__main__":
    main(parse_args())
