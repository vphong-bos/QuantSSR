import time
import sys
import os
from typing import List, Optional, Sequence

import torch
from tqdm import tqdm

from aimet_common.defs import QuantScheme
from aimet_torch.adaround import Adaround, AdaroundParameters
from aimet_torch.batch_norm_fold import fold_all_batch_norms
from aimet_torch.bn_reestimation import reestimate_bn_stats
from aimet_torch.cross_layer_equalization import equalize_model
from aimet_torch.quantsim import QuantizationSimModel
from aimet_torch.seq_mse import SeqMseParams, apply_seq_mse
from torch.nn.modules.batchnorm import _BatchNorm

from quantization.quantize_function import AimetTraceWrapper, aimet_forward_fn

# -----------------------------------------------------------------------------
# AIMET stages
# -----------------------------------------------------------------------------
# from mmcv.cnn import fuse_conv_bn
# def maybe_fuse_conv_bn(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
#     if not enabled:
#         print("Conv-BN fusion disabled")
#         return model

#     print("Applying mmcv fuse_conv_bn...")
#     return fuse_conv_bn(model)


class ProgressDataLoader:
    def __init__(self, loader, total_batches: int, desc: str):
        self.loader = loader
        self.total_batches = total_batches
        self.desc = desc

    def __iter__(self):
        loader_iter = iter(self.loader)
        progress = tqdm(
            total=self.total_batches,
            desc=self.desc,
            unit="batch",
            dynamic_ncols=True,
            file=sys.stdout,
            leave=True,
        )
        progress.refresh()

        try:
            with progress:
                for _ in range(self.total_batches):
                    try:
                        batch = next(loader_iter)
                    except StopIteration:
                        break
                    try:
                        yield batch
                    finally:
                        progress.update(1)
        finally:
            shutdown_workers = getattr(loader_iter, "_shutdown_workers", None)
            if callable(shutdown_workers):
                shutdown_workers()

    def __len__(self):
        return self.total_batches

    def __getattr__(self, name):
        return getattr(self.loader, name)


def _resolve_quant_scheme(quant_scheme: str) -> QuantScheme:
    scheme_map = {
        "tf": QuantScheme.post_training_tf,
        "tf_enhanced": QuantScheme.post_training_tf_enhanced,
    }
    return scheme_map.get(
        quant_scheme,
        QuantScheme.post_training_tf_enhanced,
    )


def _resolve_ignore_modules(
    model: torch.nn.Module,
    module_names: Optional[Sequence[str]],
) -> List[torch.nn.Module]:
    if not module_names:
        return []

    named_modules = dict(model.named_modules())
    ignore_modules: List[torch.nn.Module] = []
    resolved_names: List[str] = []
    missing_names: List[str] = []

    for module_name in module_names:
        module = named_modules.get(module_name)
        if module is None:
            missing_names.append(module_name)
            continue
        ignore_modules.append(module)
        resolved_names.append(module_name)

    if ignore_modules:
        print(
            "AdaRound will ignore quantization for modules: "
            + ", ".join(resolved_names)
        )
    if missing_names:
        print(
            "AdaRound could not resolve ignore modules: "
            + ", ".join(missing_names)
        )

    return ignore_modules


def maybe_run_bn_fold(wrapped_model: AimetTraceWrapper, dummy_input: torch.Tensor, enabled: bool) -> None:
    if not enabled:
        print("BN folding disabled")
        return

    print("Applying AIMET batch norm folding...")
    try:
        fold_all_batch_norms(
            model=wrapped_model,
            input_shapes=tuple(dummy_input.shape),
            dummy_input=dummy_input,
        )
    except TypeError:
        fold_all_batch_norms(
            model=wrapped_model,
            input_shapes=tuple(dummy_input.shape),
        )

def maybe_run_cle(wrapped_model: AimetTraceWrapper, dummy_input: torch.Tensor, enabled: bool) -> None:
    if not enabled:
        print("CLE disabled")
        return

    print("Applying Cross-Layer Equalization (CLE)...")
    cle_start = time.time()
    try:
        equalize_model(
            wrapped_model,
            input_shapes=tuple(dummy_input.shape),
            dummy_input=dummy_input,
        )
    except TypeError:
        equalize_model(wrapped_model, dummy_input=dummy_input)
    cle_time = time.time() - cle_start
    print(f"CLE finished in {cle_time:.2f} s")


def maybe_run_adaround(
    wrapped_model: AimetTraceWrapper,
    dummy_input: torch.Tensor,
    calib_loader,
    enabled: bool,
    num_batches: Optional[int],
    path: str,
    filename_prefix: str,
    quant_scheme: str,
    default_param_bw: int,
    config_path: Optional[str],
    ignore_module_names: Optional[Sequence[str]] = None,
    default_num_iterations: Optional[int] = None,
    default_reg_param: float = 0.01,
    default_beta_range=(20, 2),
    default_warm_start: float = 0.2,
) -> AimetTraceWrapper:
    if not enabled:
        print("AdaRound disabled")
        return wrapped_model

    if num_batches is None or num_batches <= 0:
        adaround_batches = len(calib_loader)
    else:
        adaround_batches = min(num_batches, len(calib_loader))

    os.makedirs(path, exist_ok=True)
    print("Applying AdaRound...")
    print(f"AdaRound will use {adaround_batches} calibration batches", flush=True)

    params = AdaroundParameters(
        data_loader=calib_loader,
        num_batches=adaround_batches,
        default_num_iterations=default_num_iterations,
        default_reg_param=default_reg_param,
        default_beta_range=default_beta_range,
        default_warm_start=default_warm_start,
        forward_fn=aimet_forward_fn,
    )

    ignore_quant_ops_list = _resolve_ignore_modules(
        wrapped_model,
        ignore_module_names,
    )

    adaround_start = time.time()
    wrapped_model = Adaround.apply_adaround(
        model=wrapped_model,
        dummy_input=dummy_input,
        params=params,
        path=path,
        filename_prefix=filename_prefix,
        default_param_bw=default_param_bw,
        ignore_quant_ops_list=ignore_quant_ops_list or None,
        default_quant_scheme=_resolve_quant_scheme(quant_scheme),
        default_config_file=config_path,
    )
    wrapped_model = wrapped_model.to(dummy_input.device).eval()
    adaround_time = time.time() - adaround_start

    print(f"AdaRound finished in {adaround_time:.2f} s")
    print(
        "AdaRound parameter encodings saved to: "
        f"{os.path.join(path, filename_prefix + '.encodings')}"
    )
    return wrapped_model


def _count_active_bn_modules(model: torch.nn.Module) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, _BatchNorm):
            if module.running_mean is not None and module.running_var is not None:
                count += 1
    return count


def maybe_run_bn_reestimation(
    model: torch.nn.Module,
    calib_loader,
    enabled: bool,
    num_batches: Optional[int],
) -> bool:
    if not enabled:
        print("BN re-estimation disabled")
        return False

    active_bn_modules = _count_active_bn_modules(model)
    if active_bn_modules == 0:
        print("BN re-estimation skipped: no active BatchNorm modules found")
        return False

    if num_batches is None or num_batches <= 0:
        bn_reestimation_batches = len(calib_loader)
    else:
        bn_reestimation_batches = min(num_batches, len(calib_loader))

    print(
        "Applying BN re-estimation "
        f"for {active_bn_modules} BatchNorm modules..."
    )
    print(
        "BN re-estimation will use "
        f"{bn_reestimation_batches} calibration batches",
        flush=True,
    )

    bn_reestimation_start = time.time()
    reestimate_bn_stats(
        model=model,
        dataloader=calib_loader,
        num_batches=bn_reestimation_batches,
        forward_fn=aimet_forward_fn,
    )
    bn_reestimation_time = time.time() - bn_reestimation_start
    print(f"BN re-estimation finished in {bn_reestimation_time:.2f} s")
    return True


def maybe_run_seq_mse(
    wrapped_model: AimetTraceWrapper,
    sim: QuantizationSimModel,
    calib_loader,
    enabled: bool,
    num_batches: Optional[int],
) -> None:
    if not enabled:
        print("Sequential MSE disabled")
        return

    print("Applying Sequential MSE...")
    if num_batches is None or num_batches <= 0:
        seq_mse_batches = len(calib_loader)
    else:
        seq_mse_batches = min(num_batches, len(calib_loader))
    print(f"Sequential MSE will use {seq_mse_batches} calibration batches", flush=True)
    progress_loader = ProgressDataLoader(
        calib_loader,
        total_batches=seq_mse_batches,
        desc="Sequential MSE",
    )
    params = SeqMseParams(
        num_batches=seq_mse_batches,
        forward_fn=aimet_forward_fn,
    )

    try:
        apply_seq_mse(
            model=wrapped_model,
            sim=sim,
            data_loader=progress_loader,
            params=params,
            modules_to_exclude=None,
        )
    except TypeError:
        apply_seq_mse(
            model=wrapped_model,
            dummy_input=None,
            data_loader=progress_loader,
            params=params,
            forward_fn=aimet_forward_fn,
        )

    print("Sequential MSE finished.")
