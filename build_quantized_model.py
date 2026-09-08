import argparse
import gc
import os
import os.path as osp
import pathlib
import random
import sys
import time
import warnings

REPO_ROOT = pathlib.Path(__file__).resolve().parent
WORKSPACE_ROOT = REPO_ROOT.parent


def prepend_sys_path(path) -> None:
    """Prepend one resolved path, removing aliases already present."""
    resolved = str(pathlib.Path(path).resolve())
    sys.path[:] = [entry for entry in sys.path if entry and str(pathlib.Path(entry).resolve()) != resolved]
    sys.path.insert(0, resolved)


py_deps = os.environ.get("PY_DEPS_DIR")
if py_deps:
    prepend_sys_path(py_deps)

# Source paths must precede dependency/site-package paths so the local mrquant
# package cannot resolve to a stale sibling or installed copy.
for source_path in (
    WORKSPACE_ROOT,
    WORKSPACE_ROOT / "QDebugger",
    REPO_ROOT,
):
    prepend_sys_path(source_path)

import numpy as np
import torch
from mmcv import DictAction
from mmcv.runner import get_dist_info
from mmcv.utils import Registry

from mmdet.apis import set_random_seed

import aimet_torch
from aimet_torch import onnx as aimet_onnx

import traceback
from contextlib import contextmanager


from mmdet.models.losses.focal_loss import FocalLoss
from mmdet.models.losses.smooth_l1_loss import L1Loss
from mmdet.models.losses.iou_loss import GIoULoss
from mmcv.cnn.bricks.drop import Dropout

from aimet_torch.v2.nn import QuantizationMixin

QuantizationMixin.ignore(FocalLoss)
QuantizationMixin.ignore(L1Loss)
QuantizationMixin.ignore(GIoULoss)
QuantizationMixin.ignore(Dropout)

from quantization.registered_ops import QuantizedLinear

from evaluation.eval_dataset import extract_data
from evaluation.eval_dataset import build_eval_loader
from quantization.quantize_function import (
    AimetTraceWrapper,
    SKIP_LAYER_NAMES,
    build_representative_calibration_loader,
    calibration_forward_pass,
    create_quant_sim,
    ensure_trace_img_shape,
    extract_single_img,
    move_to_device,
)
from quantization.quant_techniques import (
    maybe_run_adaround,
    maybe_run_bn_fold,
    maybe_run_bn_reestimation,
    maybe_run_cle,
    maybe_run_seq_mse,
)
from mrquant import aimet_ssr as aimet_ssr_helpers

expected_aimet_ssr = (REPO_ROOT / "mrquant" / "aimet_ssr.py").resolve()
loaded_aimet_ssr = pathlib.Path(aimet_ssr_helpers.__file__).resolve()
if loaded_aimet_ssr != expected_aimet_ssr:
    raise ImportError(
        "Loaded mrquant.aimet_ssr from the wrong repository: "
        f"expected={expected_aimet_ssr}, loaded={loaded_aimet_ssr}"
    )

force_all_linear_quantizers = aimet_ssr_helpers.force_all_linear_quantizers
force_all_matmul_quantizers = aimet_ssr_helpers.force_all_matmul_quantizers
force_waypoint_decoder_ffn_quantizers = (
    aimet_ssr_helpers.force_waypoint_decoder_ffn_quantizers
)
force_encoder_and_ego_decoder_quantizers = (
    aimet_ssr_helpers.force_encoder_and_ego_decoder_quantizers
)
force_direct_qdq_for_conv_io_inplace = (
    aimet_ssr_helpers.force_direct_qdq_for_conv_io_inplace
)
force_direct_qdq_for_matmul_io_inplace = (
    aimet_ssr_helpers.force_direct_qdq_for_matmul_io_inplace
)
force_propagated_activation_qdq_inplace = (
    aimet_ssr_helpers.force_propagated_activation_qdq_inplace
)
collapse_qdq_between_fused_matmul_and_bias_add_inplace = (
    aimet_ssr_helpers.collapse_qdq_between_fused_matmul_and_bias_add_inplace
)
force_direct_qdq_for_encoder_ffn_matmul_io_inplace = (
    aimet_ssr_helpers.force_direct_qdq_for_encoder_ffn_matmul_io_inplace
)
force_direct_qdq_for_ego_fut_decoder_4_add_inplace = (
    aimet_ssr_helpers.force_direct_qdq_for_ego_fut_decoder_4_add_inplace
)
force_constant_dequantizers_for_all_ffn_and_ego_blocks_inplace = (
    aimet_ssr_helpers.force_constant_dequantizers_for_all_ffn_and_ego_blocks_inplace
)
from ssr.projects.mmdet3d_plugin.SSR.model import load_default_model

from ssr.projects.mmdet3d_plugin.SSR.modules.temporal_self_attention import DummyQuant
from aimet_torch.nn import QuantizationMixin

@QuantizationMixin.implements(DummyQuant)
class QuantizedDummyQuant(QuantizationMixin, DummyQuant):
    def __quant_init__(self):
        super().__quant_init__()

        # Declare the number of input/output quantizers
        self.input_quantizers = torch.nn.ModuleList([None])
        self.output_quantizers = torch.nn.ModuleList([None])

    def forward(self, x):
        # Quantize input tensors
        if self.input_quantizers[0]:
            x = self.input_quantizers[0](x)

        # Run forward with quantized inputs and parameters
        with self._patch_quantized_parameters():
            ret = super().forward(x)

        # Quantize output tensors
        if self.output_quantizers[0]:
            ret = self.output_quantizers[0](ret)

        return ret

warnings.filterwarnings("ignore")

OBJECTSAMPLERS = Registry("Object sampler")

import platform
from mmcv.utils import Registry

if platform.system() != 'Windows':
    import resource
    rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
    base_soft_limit = rlimit[0]
    hard_limit = rlimit[1]
    soft_limit = min(max(4096, base_soft_limit), hard_limit)
    resource.setrlimit(resource.RLIMIT_NOFILE, (soft_limit, hard_limit))


PROJECT_ROOT = osp.dirname(osp.abspath(__file__))
DEFAULT_CONFIG_PATH = "ssr/projects/configs/SSR_e2e.py"
DEFAULT_CHECKPOINT_PATH = "ssr/data/ckpts/ssr_pt.pth"
DEFAULT_DEVICE = "cuda"


def resolve_local_path(path, *, base_dir=PROJECT_ROOT):
    if path is None:
        return None
    if osp.isabs(path):
        return path
    return osp.normpath(osp.join(base_dir, path))


def ensure_aimet_lora_export_compat():
    """Patch AIMET export when optional LoRA support is not installed."""
    lora_module = getattr(aimet_torch.nn, "lora", None)
    if lora_module is None or hasattr(lora_module, "QuantizedLora"):
        return

    class _MissingQuantizedLora(torch.nn.Module):
        pass

    lora_module.QuantizedLora = _MissingQuantizedLora


def resolve_runtime_device(requested_device, *, allow_cpu_fallback=False):
    if isinstance(requested_device, torch.device):
        requested_device = str(requested_device)

    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(requested_device)
    if device.type != "cuda":
        return device

    if not torch.cuda.is_available():
        message = (
            f"Requested CUDA device '{requested_device}', but PyTorch does not "
            "report CUDA as available.\n"
            f"Python executable: {sys.executable}\n"
            f"PyTorch version: {torch.__version__}\n"
            f"PyTorch CUDA build: {torch.version.cuda}\n"
            f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}\n"
            "Check that the container was started with GPU access, the NVIDIA "
            "driver is healthy, and this environment has a CUDA-capable PyTorch "
            "build that supports the GPU."
        )
        if allow_cpu_fallback:
            print(f"{message}\nFalling back to CPU because --allow_cpu_fallback was set.")
            return torch.device("cpu")
        raise RuntimeError(message)

    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
        device = torch.device(f"cuda:{device_index}")

    try:
        props = torch.cuda.get_device_properties(device_index)
        gpu_name = props.name
        capability = f"{props.major}.{props.minor}"
        capability_tag = f"sm_{props.major}{props.minor}"
        supported_arches = torch.cuda.get_arch_list()

        # Force a tiny kernel launch and synchronization early so we fail
        # here with a clear message instead of later on unrelated tensor ops.
        probe = torch.zeros(1, device=device)
        probe = probe + 1
        torch.cuda.synchronize(device)

        print(
            f"Using CUDA device {device_index}: {gpu_name} "
            f"(compute capability {capability}, torch CUDA {torch.version.cuda})"
        )
        return device
    except RuntimeError as exc:
        supported_arches = torch.cuda.get_arch_list()
        gpu_context = ""
        if "gpu_name" in locals() and "capability_tag" in locals():
            gpu_context = (
                f"GPU: {gpu_name} ({capability_tag})\n"
                f"PyTorch supported CUDA arch list: {supported_arches}\n"
            )
        upgrade_hint = ""
        if "no kernel image is available for execution on the device" in str(exc):
            target_arch = (
                capability_tag
                if "capability_tag" in locals()
                else "the target GPU architecture"
            )
            upgrade_hint = (
                "The active PyTorch wheel does not contain kernels/PTX for this "
                "GPU architecture. Install a newer PyTorch CUDA wheel that lists "
                f"{target_arch} support, then rebuild any custom CUDA ops "
                "against that PyTorch/CUDA stack."
            )
        message = (
            f"CUDA probe failed on '{device}': {exc}\n"
            f"{gpu_context}"
            f"PyTorch version: {torch.__version__}\n"
            f"PyTorch CUDA build: {torch.version.cuda}\n"
            "This usually means the installed PyTorch/CUDA stack cannot execute "
            "on this GPU, or the NVIDIA driver/container runtime is unavailable."
        )
        if upgrade_hint:
            message = f"{message}\n{upgrade_hint}"
        if allow_cpu_fallback:
            print(f"{message}\nFalling back to CPU because --allow_cpu_fallback was set.")
            return torch.device("cpu")
        raise RuntimeError(message) from exc

def format_num_bytes(num_bytes):
    if num_bytes is None:
        return "unknown"

    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0


def get_available_cpu_memory_bytes():
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        pass

    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass

    return None


def get_available_cuda_memory_bytes(device):
    if device.type != "cuda" or not torch.cuda.is_available():
        return None

    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        return int(free_bytes)
    except RuntimeError:
        return None


def estimate_model_tensor_bytes(model):
    total = 0
    for param in model.parameters():
        total += param.numel() * param.element_size()
    for buffer in model.buffers():
        total += buffer.numel() * buffer.element_size()
    return total


def estimate_onnx_export_working_set_bytes(model, dummy_input):
    dummy_bytes = 0
    if torch.is_tensor(dummy_input):
        dummy_bytes = dummy_input.numel() * dummy_input.element_size()
    model_bytes = estimate_model_tensor_bytes(model)
    return max(model_bytes * 6 + dummy_bytes * 4, model_bytes + dummy_bytes)


def clear_export_memory(device=None):
    gc.collect()
    if torch.cuda.is_available():
        if device is not None and device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        else:
            torch.cuda.empty_cache()


def is_export_oom_error(exc):
    if isinstance(exc, torch.OutOfMemoryError):
        return True

    text = str(exc).lower()
    oom_markers = (
        "out of memory",
        "cuda error: out of memory",
        "std::bad_alloc",
        "can't allocate memory",
        "cannot allocate memory",
    )
    return any(marker in text for marker in oom_markers)


def plan_onnx_export_devices(sim, dummy_input, runtime_device, requested_device):
    requested_device = requested_device.lower()
    cpu_device = torch.device("cpu")
    if requested_device == "cpu":
        return [cpu_device]
    if requested_device == "runtime":
        return [runtime_device]
    if requested_device != "auto":
        raise ValueError(f"Unsupported onnx export device policy: {requested_device}")

    if runtime_device.type != "cuda":
        return [cpu_device]

    estimated_bytes = estimate_onnx_export_working_set_bytes(sim.model, dummy_input)
    cpu_available = get_available_cpu_memory_bytes()
    gpu_available = get_available_cuda_memory_bytes(runtime_device)

    print("QDQ ONNX export memory snapshot:")
    print(f"  estimated working set: {format_num_bytes(estimated_bytes)}")
    print(f"  available CPU RAM: {format_num_bytes(cpu_available)}")
    print(f"  available {runtime_device} memory: {format_num_bytes(gpu_available)}")
    print(
        "Auto ONNX export prefers CPU first because a GPU OOM can SIGKILL the process "
        "before in-process retry logic gets a chance to fall back."
    )

    candidates = [cpu_device, runtime_device]
    print("QDQ ONNX export device order:", ", ".join(str(device) for device in candidates))
    return candidates


def export_qdq_onnx(sim, prepared_batch, dummy_input, runtime_device, args):
    export_dir = osp.join(args.work_dir, "onnx")
    os.makedirs(export_dir, exist_ok=True)
    onnx_path = osp.join(export_dir, f"{args.export_prefix}.onnx")

    candidate_devices = plan_onnx_export_devices(
        sim,
        dummy_input,
        runtime_device,
        args.onnx_export_device,
    )
    current_batch = prepared_batch
    current_dummy = dummy_input
    last_exc = None

    for export_device in candidate_devices:
        clear_export_memory(export_device)
        try:
            current_batch, export_dummy = prepare_export_state(
                sim,
                current_batch,
                current_dummy,
                export_device,
                f"QDQ ONNX export device check ({export_device})",
            )
            print(f"Exporting quantized model to ONNX QDQ on {export_device}...")
            aimet_onnx.export(
                sim.model.eval(),
                (export_dummy,),
                onnx_path,
                input_names=["input"],
                output_names=["output"],
                opset_version=20,
                export_int32_bias=True,
                prequantize_constants=True,
                dynamo=False,
            )
            print(f"Exported QDQ ONNX to: {onnx_path}")
            return current_batch, export_dummy
        except Exception as exc:
            last_exc = exc
            if len(candidate_devices) == 1 or not is_export_oom_error(exc):
                raise
            print(
                f"QDQ ONNX export on {export_device} hit an out-of-memory condition: {exc}"
            )
            print("Clearing caches and retrying ONNX export on the next device...")
            clear_export_memory(export_device)
            current_dummy = export_dummy if 'export_dummy' in locals() else current_dummy

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No device available for QDQ ONNX export")


@contextmanager
def debug_tensor_bool_mul():
    """
    Temporarily hook torch.mul and Tensor.__mul__ to print a stack trace
    whenever Tensor * bool happens. Useful for finding ONNX export failures
    like aten::mul(Tensor, bool).
    """
    orig_torch_mul = torch.mul
    orig_tensor_mul = torch.Tensor.__mul__

    def _debug_torch_mul(a, b, *args, **kwargs):
        a_is_tensor = isinstance(a, torch.Tensor)
        b_is_tensor = isinstance(b, torch.Tensor)

        if (a_is_tensor and isinstance(b, bool)) or (b_is_tensor and isinstance(a, bool)):
            print("\n[FOUND torch.mul Tensor-bool]")
            print("lhs:", type(a), getattr(a, "dtype", None))
            print("rhs:", type(b), getattr(b, "dtype", None) if b_is_tensor else type(b))
            traceback.print_stack(limit=20)

        return orig_torch_mul(a, b, *args, **kwargs)

    def _debug_tensor_mul(self, other):
        if isinstance(other, bool):
            print("\n[FOUND Tensor.__mul__ bool]")
            print("self dtype:", self.dtype)
            print("other:", other, type(other))
            traceback.print_stack(limit=20)
        return orig_tensor_mul(self, other)

    torch.mul = _debug_torch_mul
    torch.Tensor.__mul__ = _debug_tensor_mul

    try:
        yield
    finally:
        torch.mul = orig_torch_mul
        torch.Tensor.__mul__ = orig_tensor_mul


def assert_export_device(model, dummy_input, expected_device, context):
    if not torch.is_tensor(dummy_input):
        raise TypeError(f"{context}: dummy_input must be a tensor, got {type(dummy_input)}")
    if dummy_input.device != expected_device:
        raise RuntimeError(
            f"{context}: dummy_input is on {dummy_input.device}, "
            f"but expected {expected_device}"
        )

    mismatches = []
    for name, param in model.named_parameters():
        if param.device != expected_device:
            mismatches.append(f"parameter {name}: {param.device}")
    for name, buffer in model.named_buffers():
        if buffer.device != expected_device:
            mismatches.append(f"buffer {name}: {buffer.device}")

    if mismatches:
        shown = "\n  ".join(mismatches[:10])
        more = "" if len(mismatches) <= 10 else f"\n  ... {len(mismatches) - 10} more"
        raise RuntimeError(
            f"{context}: model tensors are not all on {expected_device}:\n"
            f"  {shown}{more}"
        )


def collect_device_mismatches(obj, expected_device, path):
    mismatches = []

    if torch.is_tensor(obj):
        if obj.device != expected_device:
            mismatches.append(f"{path}: {obj.device}")
        return mismatches

    if isinstance(obj, dict):
        for key, value in obj.items():
            mismatches.extend(
                collect_device_mismatches(value, expected_device, f"{path}.{key}")
            )
        return mismatches

    if isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            mismatches.extend(
                collect_device_mismatches(value, expected_device, f"{path}[{index}]")
            )
        return mismatches

    obj_device = getattr(obj, "device", None)
    if isinstance(obj_device, torch.device) and obj_device != expected_device:
        mismatches.append(f"{path}: {obj_device}")

    return mismatches


def prepare_export_state(sim, prepared_batch, dummy_input, device, context):
    sim.model.to(device).eval()
    prepared_batch = move_to_device(prepared_batch, device)
    dummy_input = move_to_device(dummy_input, device)

    if isinstance(sim.model, AimetTraceWrapper):
        sim.model.set_batch(prepared_batch)

    assert_export_device(sim.model, dummy_input, device, context)
    batch_mismatches = collect_device_mismatches(prepared_batch, device, "cached_batch")
    if batch_mismatches:
        shown = "\n  ".join(batch_mismatches[:10])
        more = "" if len(batch_mismatches) <= 10 else f"\n  ... {len(batch_mismatches) - 10} more"
        raise RuntimeError(
            f"{context}: cached batch tensors are not all on {device}:\n"
            f"  {shown}{more}"
        )

    print(
        f"{context}: model, cached batch, and dummy input are on {device}; "
        f"dummy shape={tuple(dummy_input.shape)}"
    )
    return prepared_batch, dummy_input

import copy
import torch


TARGET_DEFORM_ATTN = (
    "model.pts_bbox_head.transformer.encoder.layers.0."
    "attentions.1.deformable_attention"
)


def is_internal_quantizer_name(name: str) -> bool:
    bad_parts = [
        ".param_quantizers",
        ".input_quantizers",
        ".output_quantizers",
        ".param_quantizers.",
        ".input_quantizers.",
        ".output_quantizers.",
    ]
    return any(p in name for p in bad_parts)


def find_activation_quantizer(sim):
    """
    Find an existing activation quantizer to clone.
    Prefer output/input activation quantizers from real quantized modules,
    not param quantizers.
    """
    for name, module in sim.model.named_modules():
        if is_internal_quantizer_name(name):
            continue

        for attr in ("output_quantizers", "input_quantizers"):
            if not hasattr(module, attr):
                continue

            for q in getattr(module, attr):
                if q is not None:
                    print("Template activation quantizer from:", name, attr)
                    return copy.deepcopy(q)

    raise RuntimeError("No existing activation quantizer found")


def force_module_output_quantizer(sim, module_name):
    modules = dict(sim.model.named_modules())

    if module_name not in modules:
        print("Module not found:", module_name)
        print("\nSimilar modules:")
        for name, module in sim.model.named_modules():
            if "deformable_attention" in name and not is_internal_quantizer_name(name):
                print(" ", name, "-->", module.__class__.__name__)
        raise KeyError(module_name)

    m = modules[module_name]

    if not hasattr(m, "output_quantizers"):
        raise TypeError(
            f"{module_name} has no output_quantizers. "
            f"Class={m.__class__.__name__}. "
            "This is not an AIMET quantized module, so output quantizer cannot be "
            "forced by assigning m.output_quantizers[0]."
        )

    if len(m.output_quantizers) == 0:
        m.output_quantizers = torch.nn.ModuleList([None])

    if m.output_quantizers[0] is None:
        m.output_quantizers[0] = find_activation_quantizer(sim)

    if hasattr(m.output_quantizers[0], "enabled"):
        m.output_quantizers[0].enabled = True

    print("Forced output quantizer on:", module_name)
    print("  class:", m.__class__.__name__)
    print("  output_quantizers:", m.output_quantizers)

    return module_name, m.output_quantizers[0]


def force_deformable_attention_child_output_quant(sim, child_name):
    """
    For the modules that actually exist in your dump:
      sampling_offsets
      attention_weights
      value_proj

    Example:
      force_deformable_attention_child_output_quant(sim, "value_proj")
    """
    module_name = f"{TARGET_DEFORM_ATTN}.{child_name}"
    return force_module_output_quantizer(sim, module_name)


def dump_deformable_attention_real_modules(sim):
    print("\n=== Real deformable_attention modules only ===")
    for name, module in sim.model.named_modules():
        if TARGET_DEFORM_ATTN not in name:
            continue
        if is_internal_quantizer_name(name):
            continue

        print(name, "-->", module.__class__.__name__)

        if hasattr(module, "input_quantizers"):
            print("   input_quantizers :", module.input_quantizers)
        if hasattr(module, "output_quantizers"):
            print("   output_quantizers:", module.output_quantizers)


def maybe_force_mm_quantizers(sim, enabled):
    if not enabled:
        return

    print("Forcing MatMul/Linear quantizers before compute_encodings...")
    force_all_matmul_quantizers(sim)
    force_all_linear_quantizers(sim)


def force_waypoint_decoder_ffn_quantizers_before_calibration(sim):
    """Keep QDQ on requested initialized Linear MatMul/Add nodes in ONNX."""
    force_waypoint_decoder_ffn_quantizers(sim)
    force_encoder_and_ego_decoder_quantizers(sim)

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="SSR model's config")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT_PATH, help="checkpoint file")
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        help="Runtime device. Use cuda/cuda:0 for GPU, cpu for CPU, or auto to prefer CUDA when available.",
    )
    parser.add_argument(
        "--allow_cpu_fallback",
        action="store_true",
        help="Continue on CPU if CUDA was requested but cannot be initialized.",
    )
    parser.add_argument("--work_dir", type=str, default="quantized_export")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--cfg-options", nargs="+", action=DictAction)

    parser.add_argument("--quant_scheme", type=str, default="tf_enhanced", help="AIMET quantization scheme")
    parser.add_argument("--default_output_bw", type=int, default=8, help="activation bitwidth")
    parser.add_argument("--default_param_bw", type=int, default=8, help="parameter bitwidth")
    parser.add_argument("--config_path", type=str, default=None, help="AIMET quantsim config file")

    parser.add_argument("--calib_batches", type=int, default=1, help="number of calibration batches")
    parser.add_argument(
        "--auto_calib_representative",
        action="store_true",
        help="Select representative calibration samples automatically and replay each selected sample.",
    )
    parser.add_argument(
        "--auto_calib_candidate_batches",
        type=int,
        default=-1,
        help="candidate batches to scan for representative calibration, <=0 scans the full calibration loader",
    )
    parser.add_argument(
        "--auto_calib_repeats",
        type=int,
        default=3,
        help="number of times to replay each selected representative calibration sample",
    )
    parser.add_argument(
        "--auto_calib_exact_samples",
        type=int,
        default=None,
        help="force this many representative samples, while still choosing them by distribution",
    )
    parser.add_argument(
        "--auto_calib_min_samples",
        type=int,
        default=16,
        help="minimum representative samples selected by the automatic calibration picker",
    )
    parser.add_argument(
        "--auto_calib_max_samples",
        type=int,
        default=64,
        help="maximum representative samples selected by the automatic calibration picker",
    )
    parser.add_argument(
        "--auto_calib_elbow_min_gain",
        type=float,
        default=0.005,
        help="stop representative selection when coverage gain stays below this ratio",
    )
    parser.add_argument(
        "--auto_calib_elbow_patience",
        type=int,
        default=5,
        help="number of low-gain representative selections tolerated before stopping",
    )

    parser.add_argument("--enable_cle", dest="enable_cle", action="store_true", help="enable CLE")
    parser.add_argument("--disable_cle", dest="enable_cle", action="store_false", help="disable CLE")
    parser.set_defaults(enable_cle=False)

    parser.add_argument("--enable_bn_fold", action="store_true", help="apply AIMET BN fold")
    parser.add_argument(
        "--enable_bn_reestimation",
        action="store_true",
        help="re-estimate BatchNorm running stats on the quantized model",
    )
    parser.add_argument(
        "--bn_reestimation_num_batches",
        type=int,
        default=8,
        help="batches for BN re-estimation",
    )
    parser.add_argument("--enable_adaround", action="store_true", help="apply AIMET AdaRound")
    parser.add_argument("--adaround_num_batches", type=int, default=8, help="batches for AdaRound")
    parser.add_argument(
        "--adaround_iterations",
        type=int,
        default=None,
        help="optimization iterations per layer for AdaRound; AIMET default when omitted",
    )
    parser.add_argument(
        "--adaround_reg_param",
        type=float,
        default=0.01,
        help="regularization parameter for AdaRound",
    )
    parser.add_argument(
        "--adaround_beta_start",
        type=float,
        default=20.0,
        help="starting beta for AdaRound annealing",
    )
    parser.add_argument(
        "--adaround_beta_end",
        type=float,
        default=2.0,
        help="ending beta for AdaRound annealing",
    )
    parser.add_argument(
        "--adaround_warm_start",
        type=float,
        default=0.2,
        help="warm start ratio for AdaRound",
    )
    parser.add_argument(
        "--adaround_encoding_dir",
        type=str,
        default=None,
        help="directory to store AdaRound parameter encodings; defaults to <work_dir>/adaround",
    )
    parser.add_argument(
        "--adaround_encoding_prefix",
        type=str,
        default=None,
        help="filename prefix for AdaRound parameter encodings; defaults to <export_prefix>_adaround",
    )
    parser.add_argument("--enable_seq_mse", action="store_true", help="apply AIMET SeqMSE")
    parser.add_argument("--seq_mse_num_batches", type=int, default=8, help="batches for SeqMSE")
    parser.add_argument(
        "--force_mm_quant",
        action="store_true",
        help="force MatMul and Linear activation quantizers before encoding calibration",
    )

    parser.add_argument("--fuse_conv_bn", action="store_true", help="apply mmcv fuse_conv_bn before AIMET")

    parser.add_argument("--run_quant_analyzer", action="store_true", help="run AIMET QuantAnalyzer")
    parser.add_argument("--quant_analyzer_dir", type=str, default="quant_analyzer_results")
    parser.add_argument("--analyzer_num_batches", type=int, default=None)

    parser.add_argument("--save_quant_checkpoint", type=str, default=None, help="optional torch save path for sim")
    parser.add_argument("--export_prefix", type=str, default="vad_detector_int8")
    parser.add_argument("--no_export", action="store_true", help="skip AIMET export")
    parser.add_argument("--export_onnx", action="store_true", help="also export AIMET QDQ ONNX")
    parser.add_argument(
        "--onnx_export_device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "runtime"],
        help="device policy for aimet_onnx.export; auto picks between CPU RAM and runtime-device memory",
    )
    parser.add_argument(
        "--force_direct_qdq_mm",
        action="store_true",
        help="insert direct QDQ around MatMul/Gemm IO in exported ONNX when reusable scales exist",
    )
    parser.add_argument(
        "--force_direct_qdq_conv",
        action="store_true",
        help="insert direct QDQ around Conv IO in exported ONNX when reusable scales exist",
    )

    parser.add_argument(
        "--calib_max_samples",
        type=int,
        default=-1,
        help="maximum number of calibration samples, -1 means use calib_batches only"
    )

    return parser.parse_args(argv)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main(args):
    args.config = resolve_local_path(args.config)
    args.checkpoint = resolve_local_path(args.checkpoint)
    args.config_path = resolve_local_path(args.config_path)
    args.adaround_encoding_dir = resolve_local_path(args.adaround_encoding_dir)
    runtime_device = resolve_runtime_device(
        args.device,
        allow_cpu_fallback=args.allow_cpu_fallback,
    )

    if not osp.exists(args.config):
        raise FileNotFoundError(f"Config file not found: {args.config}")
    if not osp.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint file not found: {args.checkpoint}")
    if args.config_path is not None and not osp.exists(args.config_path):
        raise FileNotFoundError(f"QuantSim config file not found: {args.config_path}")

    args.device = str(runtime_device)
    os.makedirs(args.work_dir, exist_ok=True)

    if args.save_quant_checkpoint is not None:
        save_dir = os.path.dirname(args.save_quant_checkpoint)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if runtime_device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        set_random_seed(args.seed, deterministic=args.deterministic)

    print(f"Resolved config: {args.config}")
    print(f"Resolved checkpoint: {args.checkpoint}")
    print(f"Runtime device: {runtime_device}")

    print("Building dataset / dataloader...")
    cfg, dataset, data_loader = build_eval_loader(args.config, is_calib=True)

    print("Loading FP32 model...")
    model, _ = load_default_model(
        cfg,
        args.checkpoint,
        dataset,
        args.fuse_conv_bn,
        str(runtime_device),
    )
    model = model.to(runtime_device).eval()

    first_batch = next(iter(data_loader))
    first_batch = extract_data(first_batch)
    prepared_batch = first_batch

    wrapped_model = AimetTraceWrapper(model=model).to(runtime_device).eval()
    wrapped_model.set_batch(prepared_batch)

    real_img = ensure_trace_img_shape(extract_single_img(prepared_batch))
    dummy_input = torch.zeros_like(real_img, device=runtime_device)

    calibration_data_loader = data_loader
    encoding_calib_batches = args.calib_batches
    encoding_calib_max_samples = args.calib_max_samples
    bn_reestimation_num_batches = args.bn_reestimation_num_batches
    adaround_num_batches = args.adaround_num_batches
    seq_mse_num_batches = args.seq_mse_num_batches
    if args.auto_calib_representative:
        calibration_data_loader = build_representative_calibration_loader(
            data_loader=data_loader,
            candidate_batches=args.auto_calib_candidate_batches,
            repeats=args.auto_calib_repeats,
            exact_samples=args.auto_calib_exact_samples,
            min_samples=args.auto_calib_min_samples,
            max_samples=args.auto_calib_max_samples,
            elbow_min_gain=args.auto_calib_elbow_min_gain,
            elbow_patience=args.auto_calib_elbow_patience,
        )
        encoding_calib_batches = None
        encoding_calib_max_samples = args.auto_calib_exact_samples * args.auto_calib_repeats
        bn_reestimation_num_batches = None
        adaround_num_batches = None
        seq_mse_num_batches = None

    maybe_run_bn_fold(wrapped_model, dummy_input, args.enable_bn_fold)
    maybe_run_cle(wrapped_model, dummy_input, args.enable_cle)

    skip_layer_names = list(SKIP_LAYER_NAMES)
    adaround_encoding_dir = args.adaround_encoding_dir or osp.join(args.work_dir, "adaround")
    adaround_encoding_prefix = args.adaround_encoding_prefix or f"{args.export_prefix}_adaround"

    wrapped_model = maybe_run_adaround(
        wrapped_model=wrapped_model,
        dummy_input=dummy_input,
        calib_loader=calibration_data_loader,
        enabled=args.enable_adaround,
        num_batches=adaround_num_batches,
        path=adaround_encoding_dir,
        filename_prefix=adaround_encoding_prefix,
        quant_scheme=args.quant_scheme,
        default_param_bw=args.default_param_bw,
        config_path=args.config_path,
        ignore_module_names=skip_layer_names,
        default_num_iterations=args.adaround_iterations,
        default_reg_param=args.adaround_reg_param,
        default_beta_range=(args.adaround_beta_start, args.adaround_beta_end),
        default_warm_start=args.adaround_warm_start,
    )
    wrapped_model.set_batch(prepared_batch)

    print("Creating AIMET QuantizationSimModel...")
    sim = create_quant_sim(
        model=wrapped_model,
        device=runtime_device,
        dummy_input=dummy_input,
        quant_scheme=args.quant_scheme,
        default_output_bw=args.default_output_bw,
        default_param_bw=args.default_param_bw,
        config_path=args.config_path,
        skip_layer_names=skip_layer_names
    )

    if args.enable_seq_mse:
        maybe_run_seq_mse(
            wrapped_model=wrapped_model,
            sim=sim,
            calib_loader=calibration_data_loader,
            enabled=True,
            num_batches=seq_mse_num_batches,
        )
    else:
        print("Sequential MSE disabled")

    print("Computing encodings with calibration data...")
    calib_start = time.time()
    force_waypoint_decoder_ffn_quantizers_before_calibration(sim)
    maybe_force_mm_quantizers(sim, args.force_mm_quant)

    sim.compute_encodings(
        forward_pass_callback=calibration_forward_pass,
        forward_pass_callback_args=(
            calibration_data_loader,
            runtime_device,
            encoding_calib_batches,
            encoding_calib_max_samples,
        ),
    )
    calib_time = time.time() - calib_start
    print(f"Calibration finished in {calib_time:.2f} s")

    bn_reestimated = maybe_run_bn_reestimation(
        model=sim.model,
        calib_loader=calibration_data_loader,
        enabled=args.enable_bn_reestimation,
        num_batches=bn_reestimation_num_batches,
    )
    if bn_reestimated:
        print("Recomputing encodings after BN re-estimation...")
        recalib_start = time.time()
        dump_deformable_attention_real_modules(sim)

        force_waypoint_decoder_ffn_quantizers_before_calibration(sim)
        maybe_force_mm_quantizers(sim, args.force_mm_quant)
        force_deformable_attention_child_output_quant(sim, "value_proj")
        force_deformable_attention_child_output_quant(sim, "attention_weights")
        force_deformable_attention_child_output_quant(sim, "sampling_offsets")

        sim.compute_encodings(
            forward_pass_callback=calibration_forward_pass,
            forward_pass_callback_args=(
                calibration_data_loader,
                runtime_device,
                encoding_calib_batches,
                encoding_calib_max_samples,
            ),
        )
        recalib_time = time.time() - recalib_start
        print(f"Post-BN re-estimation calibration finished in {recalib_time:.2f} s")

    # if args.save_quant_checkpoint is not None:
    #     quantsim.save_checkpoint(sim, args.save_quant_checkpoint)
    #     print(f"Saved AIMET sim checkpoint to: {args.save_quant_checkpoint}")

    if not args.no_export or args.export_onnx:
        prepared_batch, dummy_input = prepare_export_state(
            sim,
            prepared_batch,
            dummy_input,
            runtime_device,
            "Export device check",
        )

    # QuantSim was created with in_place=False, so from this point onward we can
    # release calibration-only objects before export to reduce peak host RAM use.
    del model
    del wrapped_model
    del first_batch
    del real_img
    del cfg
    del dataset
    del data_loader
    del calibration_data_loader
    clear_export_memory(runtime_device)

    if not args.no_export:
        export_dir = osp.join(args.work_dir, args.export_prefix)
        os.makedirs(export_dir, exist_ok=True)
        _, cpu_dummy_input = prepare_export_state(
            sim,
            prepared_batch,
            dummy_input,
            torch.device("cpu"),
            "AIMET export CPU check",
        )

        print(f"Exporting AIMET artifacts to: {export_dir}")
        ensure_aimet_lora_export_compat()
        sim.export(
            path=export_dir,
            filename_prefix=args.export_prefix,
            dummy_input=cpu_dummy_input,
        )
        print("AIMET export completed successfully.")

    if args.export_onnx:
        prepared_batch, dummy_input = export_qdq_onnx(
            sim,
            prepared_batch,
            dummy_input,
            runtime_device,
            args,
        )
        onnx_path = osp.join(args.work_dir, "onnx", f"{args.export_prefix}.onnx")
        # Preserve QDQ around the decomposed encoder FFN and ego future decoder.
        force_direct_qdq_for_encoder_ffn_matmul_io_inplace(onnx_path)
        force_direct_qdq_for_ego_fut_decoder_4_add_inplace(onnx_path)
        force_constant_dequantizers_for_all_ffn_and_ego_blocks_inplace(onnx_path)
        if args.force_direct_qdq_mm:
            force_direct_qdq_for_matmul_io_inplace(onnx_path)
        if args.force_direct_qdq_conv:
            force_direct_qdq_for_conv_io_inplace(onnx_path)
        collapse_qdq_between_fused_matmul_and_bias_add_inplace(onnx_path)
        if args.force_direct_qdq_mm or args.force_direct_qdq_conv:
            force_propagated_activation_qdq_inplace(onnx_path)

    rank, _ = get_dist_info()
    if rank == 0:
        print("Done.")


if __name__ == "__main__":
    args = parse_args()
    main(args)
