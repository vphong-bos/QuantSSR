# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Phong Vu
# ---------------------------------------------
import os
import sys
import time
import os.path as osp

py_deps = os.environ.get("PY_DEPS_DIR")
if py_deps:
    if py_deps in sys.path:
        sys.path.remove(py_deps)
    sys.path.insert(0, py_deps)

sys.path.append("")

print("PY_DEPS_DIR =", py_deps)
print("sys.path[:6] =", sys.path[:6])

import argparse
import shutil
import numpy as np
import torch
import mmcv
from mmcv import Config
print("mmcv loaded from:", mmcv.__file__)
import warnings
from mmcv import DictAction
from mmcv.runner import get_dist_info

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

from evaluation.eval_dataset import build_eval_loader
from evaluation.eval_metrics import evaluate_model
from ssr.projects.mmdet3d_plugin.SSR.model import load_default_model
from quantization.quantize_function import load_quantized_model
from mrquant.aimet_ssr import force_direct_qdq_for_matmul_io_inplace

warnings.filterwarnings("ignore")

import platform
from mmcv.utils import Registry

if platform.system() != "Windows":
    import resource
    rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
    base_soft_limit = rlimit[0]
    hard_limit = rlimit[1]
    soft_limit = min(max(4096, base_soft_limit), hard_limit)
    resource.setrlimit(resource.RLIMIT_NOFILE, (soft_limit, hard_limit))

OBJECTSAMPLERS = Registry("Object sampler")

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

def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    if isinstance(x, np.ndarray):
        return x.astype(np.float32, copy=False)
    return None


def _flatten_result(obj):
    vals = []

    if obj is None:
        return vals

    arr = _to_numpy(obj)
    if arr is not None:
        vals.append(arr.reshape(-1))
        return vals

    if isinstance(obj, dict):
        for k in sorted(obj.keys()):
            vals.extend(_flatten_result(obj[k]))
        return vals

    if isinstance(obj, (list, tuple)):
        for item in obj:
            vals.extend(_flatten_result(item))
        return vals

    if isinstance(obj, (int, float, bool, np.number)):
        vals.append(np.array([obj], dtype=np.float32))
        return vals

    return vals


def compute_pcc(fp32_results, quant_results, eps=1e-12):
    fp32_flat = _flatten_result(fp32_results)
    quant_flat = _flatten_result(quant_results)

    if not fp32_flat or not quant_flat:
        return None, 0

    fp32_vec = np.concatenate(fp32_flat).astype(np.float64, copy=False)
    quant_vec = np.concatenate(quant_flat).astype(np.float64, copy=False)

    n = min(fp32_vec.size, quant_vec.size)
    if n == 0:
        return None, 0

    fp32_vec = fp32_vec[:n]
    quant_vec = quant_vec[:n]

    fp32_std = fp32_vec.std()
    quant_std = quant_vec.std()

    if fp32_std < eps or quant_std < eps:
        return None, n

    pcc = np.corrcoef(fp32_vec, quant_vec)[0, 1]
    return float(pcc), n


def maybe_prepare_forced_direct_qdq_mm_onnx(quant_weights, enabled):
    if not enabled or not quant_weights:
        return quant_weights

    ext = osp.splitext(quant_weights)[1].lower()
    if ext != ".onnx":
        print("[EVAL] --force_direct_qdq_mm ignored because --quant_weights is not an ONNX file")
        return quant_weights

    stem = osp.splitext(osp.basename(quant_weights))[0]
    suffix = "_force_direct_qdq_mm"
    if stem.endswith(suffix):
        print(f"[EVAL] Using provided direct-QDQ MatMul ONNX: {quant_weights}")
        return quant_weights

    forced_path = osp.join(osp.dirname(quant_weights), f"{stem}{suffix}.onnx")
    src_mtime = osp.getmtime(quant_weights)
    needs_refresh = not osp.exists(forced_path) or osp.getmtime(forced_path) < src_mtime

    if needs_refresh:
        print(f"[EVAL] Preparing direct-QDQ MatMul ONNX: {forced_path}")
        shutil.copy2(quant_weights, forced_path)
        force_direct_qdq_for_matmul_io_inplace(forced_path)
    else:
        print(f"[EVAL] Reusing direct-QDQ MatMul ONNX: {forced_path}")

    return forced_path


def parse_args():
    parser = argparse.ArgumentParser(description="MMDet test (and eval) a model")
    parser.add_argument("--config_path", help="config for sim model quantization")
    parser.add_argument("--fp32_weights", help="checkpoint file")
    parser.add_argument("--quant_weights", help="checkpoint file")
    parser.add_argument("--encoding_path", default = None, help="(Optional) Encoding file")
    parser.add_argument("--config", default = None, help="Config file for normal model creation")
    parser.add_argument(
        "--fuse-conv-bn",
        action="store_true",
        help="Whether to fuse conv and bn, this will slightly increase the inference speed",
    )
    parser.add_argument("--enable_bn_fold", action="store_true", help="apply AIMET BN fold")
    parser.add_argument(
        "--eval",
        type=str,
        nargs="+",
        help='evaluation metrics, which depends on the dataset, e.g., "bbox", "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC',
    )

    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--graph_optimization_level",
        choices=["disable_all", "basic", "extended", "all"],
        default="disable_all",
        help="Quantization optimization level, only work with onnx format model",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Choose device",
    )
    parser.add_argument(
        "--provider",
        choices=["CPUExecutionProvider", "CUDAExecutionProvider"],
        default="CPUExecutionProvider",
        help="Choose onnx provider",
    )
    parser.add_argument(
        "--force_direct_qdq_mm",
        action="store_true",
        help="when --quant_weights is an ONNX file, evaluate a sibling MatMul direct-QDQ forced copy",
    )
    parser.add_argument(
        "--force_mm_quant",
        action="store_true",
        help="when rebuilding a torch quant sim from checkpoint plus encodings, force MatMul and Linear quantizers before loading encodings",
    )

    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)

    return args


def main():
    args = parse_args()

    cfg, dataset, data_loader = build_eval_loader(args.config)

    rank, _ = get_dist_info()

    fp32_results = None
    quant_results = None
    
    if args.fp32_weights:
        print("Loading FP32 model...")
        fp32_model, _ = load_default_model(
            cfg=cfg,
            checkpoint_path=args.fp32_weights,
            dataset=dataset,
            fuse_conv_bn=args.fuse_conv_bn,
            map_location=args.device,
        )
        fp32_model.eval()

        print("Evaluating FP32 model...")
        fp32_results = evaluate_model(
            model_obj={
                "backend": "torch",
                "model": fp32_model,
                "session": None,
                "input_name": None,
                "output_names": None,
            },
            data_loader=data_loader,
            max_samples=args.max_samples,
        )

        if rank == 0:
            print("======================================================")
            print(dataset.evaluate(fp32_results, metric=args.eval))

    if args.quant_weights:
        quant_weights = maybe_prepare_forced_direct_qdq_mm_onnx(
            args.quant_weights,
            args.force_direct_qdq_mm,
        )
        quant_obj = load_quantized_model(
            quant_weights=quant_weights,
            device=args.device,
            graph_optimization_level=args.graph_optimization_level,
            provider=args.provider,
            encoding_path=args.encoding_path,
            config=args.config,
            fuse_conv_bn=args.fuse_conv_bn,
            config_path=args.config_path,
            enable_bn_fold=args.enable_bn_fold,
            force_mm_quant=args.force_mm_quant,
        )

        # Export model structure for debugging
        print(quant_obj.get("model", "model not found in quant_obj"))
        export_path = osp.join("exported_models", f"quantized_model_{int(time.time())}.txt")
        os.makedirs("exported_models", exist_ok=True)
        with open(export_path, "w") as f:
            f.write(str(quant_obj.get("model", "model not found in quant_obj")))
        print("Exported Model structure to:", export_path)

        print("Evaluating quantized model...")
        quant_results = evaluate_model(
            model_obj=quant_obj,
            data_loader=data_loader,
            max_samples=args.max_samples,
            device=args.device
        )

        # print(quant_results)
        # print("type(quant_results):", type(quant_results))
        # print("len(quant_results):", len(quant_results))
        # print("type(quant_results[0]):", type(quant_results[0]))
        # print("quant_results[0].shape:", getattr(quant_results[0], "shape", None))
        # print("quant_results[0]:", quant_results[0])

        if rank == 0:
            print("======================================================")
            print(dataset.evaluate(quant_results, metric=args.eval))

    if rank == 0 and fp32_results is not None and quant_results is not None:
        pcc, num_values = compute_pcc(fp32_results, quant_results)
        print("======================================================")
        if pcc is None:
            print(f"PCC could not be computed (num_values={num_values})")
        else:
            print(f"FP32 vs Quant PCC: {pcc:.8f} (num_values={num_values})")


if __name__ == "__main__":
    main()
