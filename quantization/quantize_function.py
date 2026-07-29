import copy
import gc
import os
import sys
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from mmcv.cnn import fuse_conv_bn as fuse_conv_bn_model
from onnxruntime_extensions import (
    PyCustomOpDef,
    enable_py_op,
    get_library_path,
    onnx_op,
)
from tqdm import tqdm

from aimet_common.defs import QuantScheme
from aimet_torch import quantsim
from aimet_torch.v2.nn import QuantizationMixin
from aimet_torch.v2.quantsim import QuantizationSimModel

from evaluation.eval_dataset import extract_data, build_eval_loader
from mrquant.aimet_ssr import force_all_linear_quantizers, force_all_matmul_quantizers
from ssr.projects.mmdet3d_plugin.SSR.utils.builder import build_model


def unwrap_datacontainer(x: Any) -> Any:
    while hasattr(x, "data"):
        x = x.data
    return x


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
        raise ValueError(f"Unexpected img shape in trace mode: {tuple(img.shape)}")
    return img


class AimetTraceWrapper(nn.Module):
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
            raise RuntimeError("runtime_batch must be set before tracing")
        target_device = None
        if torch.is_tensor(img):
            target_device = img.device
        else:
            target_device = next(self.model.parameters()).device

        batch = dict(self.runtime_batch)
        batch.pop("img", None)
        batch = move_to_device(batch, target_device)

        if img is None:
            img = extract_single_img(self.runtime_batch)
            img = move_to_device(img, target_device)
        img = ensure_trace_img_shape(img)

        batch["img"] = [img]
        self.reset_temporal_trace_state()

        # Old trace path kept here for reference while we migrate AIMET/export
        # to the upstream-style forward_dummy entry point.
        #
        # return self.model.forward_trace(
        #     img_metas=batch["img_metas"],
        #     img=batch["img"],
        #     ego_fut_cmd=batch["ego_fut_cmd"],
        #     ego_his_trajs=batch["ego_his_trajs"],
        #     ego_lcf_feat=batch["ego_lcf_feat"],
        # )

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

def aimet_forward_fn(model: nn.Module, inputs: Any):
    device = next(model.parameters()).device

    if isinstance(inputs, dict):
        batch = prepare_batch(inputs, device)
    else:
        batch = prepare_batch({"img": inputs}, device)

    img = extract_single_img(batch)
    img = ensure_trace_img_shape(img)

    if isinstance(model, AimetTraceWrapper):
        model.set_batch(batch)

    return model(img)


@torch.no_grad()
def run_model_on_batch(
    model: AimetTraceWrapper,
    batch: Dict[str, Any],
    device: torch.device,
):
    batch = prepare_batch(batch, device)
    model.set_batch(batch)
    img = extract_single_img(batch)
    return model(img)


def run_calibration_batch(model: nn.Module, batch: Dict[str, Any]) -> Any:
    img = ensure_trace_img_shape(extract_single_img(batch))
    set_batch = getattr(model, "set_batch", None)
    if callable(set_batch):
        set_batch(batch)
        return model(img)
    return model(return_loss=False, rescale=True, **batch)


def _first_tensor(obj: Any) -> Optional[torch.Tensor]:
    obj = unwrap_datacontainer(obj)
    if torch.is_tensor(obj):
        return obj
    tensor_attr = getattr(obj, "tensor", None)
    if torch.is_tensor(tensor_attr):
        return tensor_attr
    if isinstance(obj, dict):
        for key in sorted(obj.keys()):
            tensor = _first_tensor(obj[key])
            if tensor is not None:
                return tensor
    if isinstance(obj, (list, tuple)):
        for value in obj:
            tensor = _first_tensor(value)
            if tensor is not None:
                return tensor
    return None


def _sample_flat_tensor(tensor: torch.Tensor, max_values: int = 200_000) -> Optional[torch.Tensor]:
    flat = tensor.detach().float().reshape(-1).cpu()
    if flat.numel() == 0:
        return None
    finite = torch.isfinite(flat)
    if not bool(finite.all()):
        flat = flat[finite]
    if flat.numel() == 0:
        return None
    if flat.numel() > max_values:
        step = max(flat.numel() // max_values, 1)
        flat = flat[::step][:max_values]
    return flat


def _tensor_stats_features(tensor: Optional[torch.Tensor]) -> List[float]:
    if tensor is None:
        return [0.0] * 8

    flat = _sample_flat_tensor(tensor)
    if flat is None:
        return [0.0] * 8

    quantiles = torch.quantile(
        flat,
        torch.tensor([0.01, 0.10, 0.50, 0.90, 0.99], dtype=flat.dtype),
    )
    return [
        float(flat.mean()),
        float(flat.std(unbiased=False)),
        float(flat.abs().mean()),
        float(flat.min()),
        float(flat.max()),
        float(quantiles[1]),
        float(quantiles[2]),
        float(quantiles[3]),
    ]


def _array_stats_features(value: Any) -> List[float]:
    if value is None:
        return [0.0] * 8
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return [0.0] * 8
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return [0.0] * 8
    quantiles = np.quantile(arr, [0.10, 0.50, 0.90])
    return [
        float(arr.mean()),
        float(arr.std()),
        float(np.abs(arr).mean()),
        float(arr.min()),
        float(arr.max()),
        float(quantiles[0]),
        float(quantiles[1]),
        float(quantiles[2]),
    ]


def _count_items(obj: Any) -> int:
    obj = unwrap_datacontainer(obj)
    if obj is None:
        return 0
    tensor_attr = getattr(obj, "tensor", None)
    if torch.is_tensor(tensor_attr):
        return int(tensor_attr.shape[0]) if tensor_attr.ndim > 0 else 1
    if torch.is_tensor(obj):
        return int(obj.shape[0]) if obj.ndim > 0 else 1
    if isinstance(obj, dict):
        return len(obj)
    if isinstance(obj, (list, tuple)):
        if not obj:
            return 0
        return sum(_count_items(value) for value in obj)
    try:
        return len(obj)
    except TypeError:
        return 1


def _command_features(batch: Dict[str, Any]) -> List[float]:
    tensor = _first_tensor(batch.get("ego_fut_cmd"))
    if tensor is None:
        return [0.0] * 6

    flat = tensor.detach().float().reshape(-1).cpu()
    if flat.numel() >= 3:
        cmd = flat[-3:]
    else:
        cmd = torch.zeros(3, dtype=torch.float32)
        cmd[: flat.numel()] = flat

    one_hot = [0.0, 0.0, 0.0]
    if float(cmd.abs().sum()) > 0.0:
        one_hot[int(torch.argmax(cmd).item())] = 1.0
    return [float(value) for value in cmd.tolist()] + one_hot


def _array_command_features(value: Any) -> List[float]:
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size >= 3:
        cmd = arr[-3:]
    else:
        cmd = np.zeros(3, dtype=np.float32)
        cmd[: arr.size] = arr

    one_hot = [0.0, 0.0, 0.0]
    if float(np.abs(cmd).sum()) > 0.0:
        one_hot[int(np.argmax(cmd))] = 1.0
    return [float(value) for value in cmd.tolist()] + one_hot


def _class_histogram(names: Any, class_names: Any) -> List[float]:
    class_names = list(class_names or [])
    if not class_names:
        return [float(_count_items(names))]
    hist = {name: 0.0 for name in class_names}
    if names is not None:
        for name in np.asarray(names).reshape(-1).tolist():
            if name in hist:
                hist[name] += 1.0
    return [hist[name] for name in class_names]


def calibration_descriptor(batch: Dict[str, Any]) -> np.ndarray:
    features: List[float] = []

    try:
        img = extract_single_img(batch)
    except Exception:
        img = _first_tensor(batch.get("img"))

    features.extend(_tensor_stats_features(img))

    if torch.is_tensor(img) and img.ndim >= 4:
        views = img.detach().float().cpu().reshape(-1, *img.shape[-3:])
        view_means = views.mean(dim=(-3, -2, -1))
        view_stds = views.std(dim=(-3, -2, -1), unbiased=False)
        features.extend(_tensor_stats_features(view_means))
        features.extend(_tensor_stats_features(view_stds))
    else:
        features.extend([0.0] * 16)

    features.extend(_command_features(batch))
    for key in ("ego_lcf_feat", "ego_his_trajs", "ego_fut_trajs", "gt_attr_labels"):
        features.extend(_tensor_stats_features(_first_tensor(batch.get(key))))

    for key in ("gt_bboxes_3d", "gt_labels_3d", "map_gt_bboxes_3d", "map_gt_labels_3d"):
        features.append(float(_count_items(batch.get(key))))

    tensor = _first_tensor(batch.get("fut_valid_flag"))
    features.append(float(tensor.float().mean().item()) if tensor is not None else 0.0)

    return np.asarray(features, dtype=np.float32)


def calibration_metadata_descriptor(dataset: Any, index: int) -> Optional[np.ndarray]:
    data_infos = getattr(dataset, "data_infos", None)
    if data_infos is None:
        return None
    try:
        info = data_infos[index]
    except (IndexError, TypeError):
        return None
    if not isinstance(info, dict):
        return None

    features: List[float] = []
    features.extend(_array_command_features(info.get("gt_ego_fut_cmd")))
    for key in ("gt_ego_lcf_feat", "gt_ego_his_trajs", "gt_ego_fut_trajs", "gt_ego_fut_masks"):
        features.extend(_array_stats_features(info.get(key)))

    features.extend(_array_stats_features(info.get("can_bus")))
    features.extend(_array_stats_features(info.get("ego2global_translation")))
    features.extend(_array_stats_features(info.get("lidar2ego_translation")))

    timestamp = float(info.get("timestamp", 0.0))
    features.extend([
        float(info.get("frame_idx", 0.0)),
        timestamp / 1e6,
        float(bool(info.get("fut_valid_flag", False))),
        float(len(info.get("sweeps", []) or [])),
        float(len(info.get("cams", {}) or {})),
        float(info.get("prev") is not None and info.get("prev") != ""),
        float(info.get("next") is not None and info.get("next") != ""),
    ])

    gt_boxes = info.get("gt_boxes")
    features.append(float(len(gt_boxes) if gt_boxes is not None else 0))
    features.extend(_array_stats_features(gt_boxes))
    features.extend(_class_histogram(info.get("gt_names"), getattr(dataset, "CLASSES", None)))

    map_location = str(info.get("map_location", ""))
    map_locations = getattr(dataset, "_calib_map_locations", None)
    if map_locations is None:
        try:
            map_locations = sorted(
                {
                    str(item.get("map_location", ""))
                    for item in data_infos
                    if isinstance(item, dict)
                }
            )
        except TypeError:
            map_locations = []
        setattr(dataset, "_calib_map_locations", map_locations)
    features.extend([float(map_location == location) for location in map_locations])

    scene_token = str(info.get("scene_token", ""))
    features.append(float(abs(hash(scene_token)) % 997) / 997.0 if scene_token else 0.0)

    return np.asarray(features, dtype=np.float32)


def _standardize_features(features: np.ndarray) -> np.ndarray:
    if features.ndim != 2:
        raise ValueError(f"Expected a 2D feature matrix, got shape {features.shape}")
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    standardized = (features - mean) / std
    return np.nan_to_num(standardized, nan=0.0, posinf=0.0, neginf=0.0)


def _choose_representative_positions(
    descriptors: List[np.ndarray],
    min_samples: int,
    max_samples: int,
    elbow_min_gain: float,
    elbow_patience: int,
) -> List[int]:
    if not descriptors:
        raise ValueError("No calibration candidates were found.")

    features = _standardize_features(np.stack(descriptors, axis=0))
    candidate_count = features.shape[0]
    min_count = max(1, min(min_samples, candidate_count))
    max_count = max(min_count, min(max_samples, candidate_count))

    centroid = features.mean(axis=0)
    selected = [int(np.argmin(np.sum((features - centroid) ** 2, axis=1)))]
    available = np.ones(candidate_count, dtype=bool)
    available[selected[0]] = False
    min_dist = np.linalg.norm(features - features[selected[0]], axis=1)
    previous_score = float(min_dist[available].mean()) if available.any() else 0.0
    stale_steps = 0

    while len(selected) < max_count and available.any():
        masked_dist = np.where(available, min_dist, -np.inf)
        next_pos = int(np.argmax(masked_dist))
        selected.append(next_pos)
        available[next_pos] = False

        next_dist = np.linalg.norm(features - features[next_pos], axis=1)
        min_dist = np.minimum(min_dist, next_dist)
        score = float(min_dist[available].mean()) if available.any() else 0.0
        gain = 0.0 if previous_score <= 1e-12 else (previous_score - score) / previous_score

        if len(selected) >= min_count:
            if gain < elbow_min_gain:
                stale_steps += 1
            else:
                stale_steps = 0
            if stale_steps >= elbow_patience:
                break

        previous_score = score

    return selected


def _next_extracted_batch(loader_iter, data_loader, batch_index: int):
    try:
        return batch_index, extract_data(next(loader_iter))
    except StopIteration:
        return None, None


def _candidate_dataset_indices(data_loader, candidate_batches: int) -> Optional[List[int]]:
    dataset = getattr(data_loader, "dataset", None)
    collate_fn = getattr(data_loader, "collate_fn", None)
    if dataset is None or not callable(collate_fn):
        return None
    try:
        dataset_len = len(dataset)
    except TypeError:
        return None
    if dataset_len <= 0:
        return []

    if candidate_batches is None or candidate_batches <= 0:
        count = dataset_len
    else:
        count = min(candidate_batches, dataset_len)

    if count == dataset_len:
        return list(range(dataset_len))

    # Even spacing gives broad scene/time coverage without walking skipped
    # dataloader items. Dedupe because linspace can repeat with tiny datasets.
    raw_indices = np.linspace(0, dataset_len - 1, num=count)
    indices = []
    seen = set()
    for value in raw_indices:
        index = int(round(float(value)))
        if index in seen:
            continue
        seen.add(index)
        indices.append(index)

    cursor = 0
    while len(indices) < count and cursor < dataset_len:
        if cursor not in seen:
            indices.append(cursor)
            seen.add(cursor)
        cursor += 1

    return indices


def _extract_dataset_batch(data_loader, index: int) -> Dict[str, Any]:
    dataset = data_loader.dataset
    sample = dataset[index]
    if sample is None:
        raise ValueError(f"Dataset returned None for calibration candidate index {index}")

    collate_fn = getattr(data_loader, "collate_fn", None)
    if callable(collate_fn):
        sample = collate_fn([sample])

    if batch_needs_extraction(sample):
        return extract_data(sample)
    return sample


def _shutdown_loader_iter(loader_iter: Any) -> None:
    shutdown_workers = getattr(loader_iter, "_shutdown_workers", None)
    if callable(shutdown_workers):
        shutdown_workers()


class RepresentativeCalibrationLoader:
    def __init__(
        self,
        batches: List[Dict[str, Any]],
        source_indices: List[int],
        repeats: int,
    ):
        if not batches:
            raise ValueError("Representative calibration loader needs at least one batch.")
        self.batches = batches
        self.source_indices = source_indices
        self.repeats = max(1, repeats)
        self.batch_size = self._infer_batch_size(batches[0])
        self.dataset = self

    def _infer_batch_size(self, batch: Dict[str, Any]) -> int:
        try:
            img = extract_single_img(batch)
        except Exception:
            img = _first_tensor(batch.get("img"))
        if torch.is_tensor(img) and img.ndim > 0:
            return int(img.shape[0])
        return 1

    def __iter__(self):
        for batch in self.batches:
            for _ in range(self.repeats):
                yield copy.deepcopy(batch)

    def __len__(self) -> int:
        return len(self.batches) * self.repeats


def build_representative_calibration_loader(
    data_loader,
    candidate_batches: int,
    repeats: int,
    exact_samples: Optional[int],
    min_samples: int,
    max_samples: int,
    elbow_min_gain: float,
    elbow_patience: int,
) -> RepresentativeCalibrationLoader:
    descriptors: List[np.ndarray] = []
    candidate_indices: List[int] = []
    dataset_indices = _candidate_dataset_indices(data_loader, candidate_batches)
    scan_total = None if dataset_indices is None else len(dataset_indices)
    max_candidates = candidate_batches if dataset_indices is None and candidate_batches and candidate_batches > 0 else None

    print(
        "Scanning calibration candidates for representative samples: "
        f"mode={'dataset-index' if dataset_indices is not None else 'dataloader'}, "
        f"candidate_batches={scan_total or max_candidates or 'all'}, repeats={repeats}",
        flush=True,
    )

    if dataset_indices is not None:
        dataset = getattr(data_loader, "dataset", None)
        use_metadata_scan = (
            dataset is not None
            and getattr(dataset, "data_infos", None) is not None
        )
        progress = tqdm(
            total=scan_total,
            desc="Calib candidate scan",
            unit="batch",
            dynamic_ncols=True,
            file=sys.stdout,
            leave=True,
        )
        try:
            for dataset_index in dataset_indices:
                descriptor = None
                if use_metadata_scan:
                    descriptor = calibration_metadata_descriptor(dataset, dataset_index)
                if descriptor is None:
                    batch = _extract_dataset_batch(data_loader, dataset_index)
                    descriptor = calibration_descriptor(batch)
                descriptors.append(descriptor)
                candidate_indices.append(dataset_index)
                progress.update(1)
        finally:
            progress.close()
    else:
        loader_iter = iter(data_loader)
        try:
            batch_index = 0
            progress = tqdm(
                total=max_candidates,
                desc="Calib candidate scan",
                unit="batch",
                dynamic_ncols=True,
                file=sys.stdout,
                leave=True,
            )
            try:
                while max_candidates is None or batch_index < max_candidates:
                    current_index, batch = _next_extracted_batch(loader_iter, data_loader, batch_index)
                    if batch is None:
                        break
                    descriptors.append(calibration_descriptor(batch))
                    candidate_indices.append(current_index)
                    batch_index += 1
                    progress.update(1)
            finally:
                progress.close()
        finally:
            _shutdown_loader_iter(loader_iter)

    if exact_samples is not None and exact_samples > 0:
        min_samples = exact_samples
        max_samples = exact_samples

    selected_positions = _choose_representative_positions(
        descriptors=descriptors,
        min_samples=min_samples,
        max_samples=max_samples,
        elbow_min_gain=elbow_min_gain,
        elbow_patience=elbow_patience,
    )
    selected_indices = [candidate_indices[pos] for pos in selected_positions]
    if dataset_indices is not None:
        selected_batches = []
        selected_progress = tqdm(
            total=len(selected_indices),
            desc="Load selected calib",
            unit="batch",
            miniters=1,
            dynamic_ncols=True,
            file=sys.stdout,
            leave=True,
        )
        try:
            for idx in selected_indices:
                selected_batches.append(_extract_dataset_batch(data_loader, idx))
                selected_progress.update(1)
        finally:
            selected_progress.close()
    else:
        selected_set = set(selected_indices)
        collected: Dict[int, Dict[str, Any]] = {}
        loader_iter = iter(data_loader)
        try:
            selected_progress = tqdm(
                total=len(selected_set),
                desc="Load selected calib",
                unit="batch",
                miniters=1,
                dynamic_ncols=True,
                file=sys.stdout,
                leave=True,
            )
            for batch_index in range(max(selected_indices) + 1):
                current_index, batch = _next_extracted_batch(loader_iter, data_loader, batch_index)
                if batch is None:
                    break
                if current_index in selected_set:
                    collected[current_index] = batch
                    selected_progress.update(1)
                    if len(collected) == len(selected_set):
                        break
        finally:
            selected_progress.close()
            _shutdown_loader_iter(loader_iter)

        missing = [idx for idx in selected_indices if idx not in collected]
        if missing:
            raise RuntimeError(f"Could not recollect selected calibration batches: {missing}")

        selected_batches = [collected[idx] for idx in selected_indices]
    preview = ", ".join(str(idx) for idx in selected_indices[:20])
    suffix = "" if len(selected_indices) <= 20 else f", ... +{len(selected_indices) - 20} more"
    print(
        "Representative calibration selection complete: "
        f"candidates={len(candidate_indices)}, selected={len(selected_indices)}, "
        f"repeats={repeats}, total_passes={len(selected_batches) * max(1, repeats)}",
        flush=True,
    )
    print(f"Selected calibration batch indices: {preview}{suffix}", flush=True)

    return RepresentativeCalibrationLoader(
        batches=selected_batches,
        source_indices=selected_indices,
        repeats=repeats,
    )


def calibration_forward_pass(model, forward_pass_args) -> None:
    data_loader, device, calib_batches, calib_max_samples = forward_pass_args

    model.eval()
    seen = 0
    calib_sample_limit = (
        calib_max_samples
        if calib_max_samples is not None and calib_max_samples > 0
        else None
    )

    total_samples = None
    batch_size = getattr(data_loader, "batch_size", None)
    if batch_size is None:
        batch_sampler = getattr(data_loader, "batch_sampler", None)
        batch_size = getattr(batch_sampler, "batch_size", None)
    try:
        loader_len = len(data_loader)
    except TypeError:
        loader_len = None
    dataset = getattr(data_loader, "dataset", None)
    if dataset is not None:
        try:
            dataset_len = len(dataset)
        except TypeError:
            dataset_len = None
    else:
        dataset_len = None

    if calib_batches is not None:
        if loader_len is not None and dataset_len is not None and loader_len > 0:
            if batch_size is not None:
                samples_per_epoch = min(dataset_len, loader_len * batch_size)
                full_epochs, remainder_batches = divmod(calib_batches, loader_len)
                total_samples = full_epochs * samples_per_epoch
                total_samples += min(
                    remainder_batches * batch_size,
                    samples_per_epoch,
                )
        elif batch_size is not None:
            total_samples = calib_batches * batch_size
    elif dataset_len is not None:
        total_samples = dataset_len
    if calib_sample_limit is not None:
        total_samples = (
            calib_sample_limit
            if total_samples is None
            else min(total_samples, calib_sample_limit)
        )

    loader_desc = "unknown" if loader_len is None else str(loader_len)
    dataset_desc = "unknown" if dataset_len is None else str(dataset_len)
    total_desc = "unknown" if total_samples is None else str(total_samples)
    print(
        "Calibration plan: "
        f"requested_batches={calib_batches}, "
        f"loader_batches={loader_desc}, "
        f"dataset_samples={dataset_desc}, "
        f"sample_cap={calib_sample_limit}, "
        f"progress_total_samples={total_desc}",
        flush=True,
    )
    if (
        calib_batches is not None
        and loader_len is not None
        and loader_len > 0
        and calib_batches > loader_len
    ):
        print(
            "Calibration dataloader will wrap and reuse samples because "
            f"requested_batches ({calib_batches}) > loader_batches ({loader_len}).",
            flush=True,
        )
    if calib_sample_limit is not None:
        print(
            "Calibration sample cap is active; calibration stops when "
            f"{calib_sample_limit} samples have been consumed, even if "
            "calib_batches has not been reached.",
            flush=True,
        )

    progress = tqdm(
        total=total_samples,
        desc="Calibration",
        unit="sample",
        miniters=1 if total_samples is not None and total_samples < 1000 else 1000,
        dynamic_ncols=True,
        file=sys.stdout,
        leave=True,
    )
    progress.refresh()

    sync_device = torch.device(device)
    last_sync_seen = 0
    loader_iter = None
    batches_seen = 0
    completed = False

    try:
        with torch.no_grad():
            loader_iter = iter(data_loader)

            while True:
                if calib_batches is not None and batches_seen >= calib_batches:
                    completed = True
                    break
                if calib_sample_limit is not None and seen >= calib_sample_limit:
                    completed = True
                    break

                try:
                    data = next(loader_iter)
                except StopIteration:
                    if batches_seen == 0:
                        raise ValueError("Calibration dataloader is empty.")
                    if calib_batches is None and calib_sample_limit is None:
                        completed = True
                        break
                    loader_iter = iter(data_loader)
                    try:
                        data = next(loader_iter)
                    except StopIteration:
                        raise ValueError("Calibration dataloader is empty.")

                # Debug exact failing calibration batch.
                # print(f"[CALIB] before forward batch={batches_seen}, seen={seen}", flush=True)

                try:
                    data = prepare_batch(data, device)

                    # Optional: inspect map GT before forward.
                    try:
                        map_gt = data.get("map_gt_bboxes_3d", None)
                        if isinstance(map_gt, list):
                            map_gt0 = map_gt[0]
                        else:
                            map_gt0 = map_gt
                        inst = getattr(map_gt0, "instance_list", None)

                    except Exception as inspect_err:
                        print(f"[CALIB] map_gt inspect failed: {inspect_err}", flush=True)

                    run_calibration_batch(model, data)

                    # Temporary debug sync: catches CUDA async errors at the real batch.
                    if sync_device.type == "cuda":
                        torch.cuda.synchronize(sync_device)

                except Exception:
                    print(
                        f"[CALIB] failed at batch={batches_seen}, seen={seen}",
                        flush=True,
                    )
                    raise

                batches_seen += 1

                batch_img = extract_single_img(data)
                batch_size = batch_img.shape[0]
                seen += batch_size

                batch_limit_reached = (
                    calib_batches is not None and batches_seen >= calib_batches
                )
                sample_limit_reached = (
                    calib_sample_limit is not None and seen >= calib_sample_limit
                )

                should_stop = batch_limit_reached or sample_limit_reached

                update_count = batch_size
                if total_samples is not None:
                    update_count = min(update_count, max(total_samples - progress.n, 0))
                progress.update(update_count)

                if should_stop:
                    completed = True
                    break

        if completed:
            print(
                "Calibration model passes complete: "
                f"batches={batches_seen}, samples={seen}",
                flush=True,
            )
    finally:
        print("Closing calibration progress bar...", flush=True)
        progress.close()
        if completed:
            print("Calibration forward loop complete; releasing dataloader iterator...", flush=True)
        if loader_iter is not None:
            shutdown_workers = getattr(loader_iter, "_shutdown_workers", None)
            if callable(shutdown_workers):
                shutdown_workers()
        status = "finished" if completed else "stopped"
        print(
            "Calibration forward callback "
            f"{status}: batches={batches_seen}, samples={seen}",
            flush=True,
        )


def get_onnx_graph_optimization_level(level):
    """
    Map a user-friendly string or enum-like value to an ONNX Runtime
    graph optimization level.
    """
    if not isinstance(level, str):
        return level

    mapping = {
        "disable_all": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }

    key = level.strip().lower()
    if key not in mapping:
        raise ValueError(
            f"Unsupported graph_optimization_level: {level}. "
            f"Choose from {list(mapping.keys())}"
        )
    return mapping[key]


def get_named_modules_to_ignore(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    exclude_keywords = [
        "positional_encoding",
        "embedding",
        "norm",
        "reference_points",
        "map_reference_points",
        "attention_weights",
    ]

    ignored: List[Tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if any(keyword in name for keyword in exclude_keywords):
            ignored.append((name, module))
    return ignored


def apply_quantmixin_ignore(
    modules_to_ignore: List[Tuple[str, nn.Module]],
) -> None:
    if not modules_to_ignore:
        return

    modules_only = []
    for item in modules_to_ignore:
        if isinstance(item, tuple):
            name, module = item
        else:
            name, module = None, item

        if module is None:
            continue

        modules_only.append(module)
        if name is not None:
            print(f"[QuantizationMixin.ignore] {name}")

    QuantizationMixin.ignore(modules_only)


def create_quant_sim(
    model: nn.Module,
    device: torch.device,
    dummy_input: torch.Tensor,
    quant_scheme: str,
    default_output_bw: int,
    default_param_bw: int,
    config_path: Optional[str] = None,
    skip_layer_names: Optional[List[str]] = None,
) -> QuantizationSimModel:
    device = torch.device(device)
    scheme_map = {
        "tf": QuantScheme.post_training_tf,
        "tf_enhanced": QuantScheme.post_training_tf_enhanced,
    }
    selected_scheme = scheme_map.get(
        quant_scheme,
        QuantScheme.post_training_tf_enhanced,
    )
    dummy_input = move_to_device(dummy_input, device)

    def _construct_sim(use_autocast: bool) -> QuantizationSimModel:
        model_on_device = model.to(device).eval()
        autocast_enabled = use_autocast and device.type == "cuda"
        autocast_dtype = torch.float16 if autocast_enabled else None
        context = (
            torch.autocast(device_type="cuda", dtype=autocast_dtype)
            if autocast_enabled
            else nullcontext()
        )
        with torch.no_grad(), context:
            return QuantizationSimModel(
                model=model_on_device,
                dummy_input=dummy_input,
                quant_scheme=selected_scheme,
                default_output_bw=default_output_bw,
                default_param_bw=default_param_bw,
                config_file=config_path,
                in_place=False,
            )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        gc.collect()

    try:
        sim = _construct_sim(use_autocast=False)
    except torch.OutOfMemoryError as exc:
        if device.type != "cuda":
            raise
        print(
            "QuantSim creation ran out of CUDA memory during connected-graph "
            "construction. Clearing caches and retrying with autocast enabled...",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
        sim = _construct_sim(use_autocast=True)

    sim.model.to(device).eval()

    name_to_module = dict(sim.model.named_modules())
    layers_to_exclude = []
    missing = []
    seen_layer_ids = set()

    for name in skip_layer_names or []:
        module = name_to_module.get(name)
        if module is None:
            missing.append(name)
            continue

        for child_name, child_module in module.named_modules():
            full_name = name if child_name == "" else f"{name}.{child_name}"
            layer_id = id(child_module)
            if layer_id in seen_layer_ids:
                continue
            seen_layer_ids.add(layer_id)
            layers_to_exclude.append(child_module)
            print(f"[EXCLUDE LAYER] {full_name}")

    if missing:
        print("Missing layer names:")
        for name in missing:
            print(f"  {name}")

    if layers_to_exclude:
        sim.exclude_layers_from_quantization(layers_to_exclude)

    return sim


def _unnormalize(coord: float, size: int, align_corners: bool) -> float:
    if align_corners:
        return ((coord + 1.0) * (size - 1)) / 2.0
    return ((coord + 1.0) * size - 1.0) / 2.0


@onnx_op(
    op_type="GridSampleBilinearZerosAC0",
    domain="ai.onnx.contrib",
    inputs=[PyCustomOpDef.dt_float, PyCustomOpDef.dt_float],
    outputs=[PyCustomOpDef.dt_float],
)
def grid_sample_bilinear_zeros_ac0(x, grid):
    x = np.asarray(x, dtype=np.float32)
    grid = np.asarray(grid, dtype=np.float32)

    if x.ndim != 4:
        raise ValueError(f"Expected x.ndim == 4, got {x.ndim}")
    if grid.ndim != 4 or grid.shape[-1] != 2:
        raise ValueError(
            f"Expected grid shape [N, H_out, W_out, 2], got {grid.shape}"
        )

    n, c, h, w = x.shape
    ng, h_out, w_out, _ = grid.shape
    if ng != n:
        raise ValueError(f"Batch mismatch: x batch {n}, grid batch {ng}")

    y = np.zeros((n, c, h_out, w_out), dtype=np.float32)

    for batch_idx in range(n):
        for out_h in range(h_out):
            for out_w in range(w_out):
                gx = grid[batch_idx, out_h, out_w, 0]
                gy = grid[batch_idx, out_h, out_w, 1]

                ix = _unnormalize(gx, w, align_corners=False)
                iy = _unnormalize(gy, h, align_corners=False)

                x0 = int(np.floor(ix))
                x1 = x0 + 1
                y0 = int(np.floor(iy))
                y1 = y0 + 1

                wa = (x1 - ix) * (y1 - iy)
                wb = (ix - x0) * (y1 - iy)
                wc = (x1 - ix) * (iy - y0)
                wd = (ix - x0) * (iy - y0)

                if 0 <= x0 < w and 0 <= y0 < h:
                    y[batch_idx, :, out_h, out_w] += wa * x[batch_idx, :, y0, x0]
                if 0 <= x1 < w and 0 <= y0 < h:
                    y[batch_idx, :, out_h, out_w] += wb * x[batch_idx, :, y0, x1]
                if 0 <= x0 < w and 0 <= y1 < h:
                    y[batch_idx, :, out_h, out_w] += wc * x[batch_idx, :, y1, x0]
                if 0 <= x1 < w and 0 <= y1 < h:
                    y[batch_idx, :, out_h, out_w] += wd * x[batch_idx, :, y1, x1]

    return y


def maybe_run_bn_fold(
    wrapped_model: AimetTraceWrapper,
    dummy_input: torch.Tensor,
    enabled: bool,
) -> None:
    if not enabled:
        print("BN folding disabled")
        return

    print("Applying AIMET batch norm folding...")

    from aimet_torch.batch_norm_fold import fold_all_batch_norms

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


def log_uninitialized_quantizers(sim: QuantizationSimModel) -> None:
    for name, module in sim.model.named_modules():
        if hasattr(module, "input_quantizers"):
            for i, quantizer in enumerate(module.input_quantizers):
                if quantizer is None:
                    continue
                try:
                    quantizer.get_scale()
                except Exception:
                    print(f"UNINIT input quantizer: {name}.input_quantizers[{i}]")

        if hasattr(module, "output_quantizers"):
            for i, quantizer in enumerate(module.output_quantizers):
                if quantizer is None:
                    continue
                try:
                    quantizer.get_scale()
                except Exception:
                    print(f"UNINIT output quantizer: {name}.output_quantizers[{i}]")

        if hasattr(module, "param_quantizers"):
            for param_name, quantizer in module.param_quantizers.items():
                if quantizer is None:
                    continue
                try:
                    quantizer.get_scale()
                except Exception:
                    print(
                        f"UNINIT param quantizer: "
                        f"{name}.param_quantizers['{param_name}']"
                    )


def find_activation_quantizer_template(sim: QuantizationSimModel) -> nn.Module:
    for name, module in sim.model.named_modules():
        if ".input_quantizers" in name or ".output_quantizers" in name or ".param_quantizers" in name:
            continue

        for attr in ("output_quantizers", "input_quantizers"):
            quantizers = getattr(module, attr, None)
            if quantizers is None:
                continue
            for quantizer in quantizers:
                if quantizer is not None:
                    return copy.deepcopy(quantizer)

    raise RuntimeError("Could not find activation quantizer template for encoding import")


def force_activation_quantizers_for_encoding_import(sim: QuantizationSimModel) -> None:
    template = find_activation_quantizer_template(sim)
    forced_linears = 0
    forced_matmuls = 0

    for name, module in sim.model.named_modules():
        cls_name = module.__class__.__name__
        is_matmul_module = cls_name in {"MatMulOp", "QuantizedMatMulOp"} or "matmul_ops" in name
        if is_matmul_module and hasattr(module, "input_quantizers") and hasattr(module, "output_quantizers"):
            while len(module.input_quantizers) < 2:
                module.input_quantizers.append(None)
            if len(module.output_quantizers) == 0:
                module.output_quantizers = nn.ModuleList([None])

            for index in range(2):
                if module.input_quantizers[index] is None:
                    module.input_quantizers[index] = copy.deepcopy(template)
                if hasattr(module.input_quantizers[index], "enabled"):
                    module.input_quantizers[index].enabled = True

            if module.output_quantizers[0] is None:
                module.output_quantizers[0] = copy.deepcopy(template)
            if hasattr(module.output_quantizers[0], "enabled"):
                module.output_quantizers[0].enabled = True
            forced_matmuls += 1
            continue

        is_linear_module = isinstance(module, torch.nn.Linear) or "Linear" in cls_name
        if not is_linear_module:
            continue

        input_quantizers = getattr(module, "input_quantizers", None)
        if input_quantizers is not None:
            while len(input_quantizers) < 1:
                input_quantizers.append(None)
            if input_quantizers[0] is None:
                input_quantizers[0] = copy.deepcopy(template)
            if hasattr(input_quantizers[0], "enabled"):
                input_quantizers[0].enabled = True

        output_quantizers = getattr(module, "output_quantizers", None)
        if output_quantizers is not None:
            if len(output_quantizers) == 0:
                module.output_quantizers = nn.ModuleList([None])
                output_quantizers = module.output_quantizers
            if output_quantizers[0] is None:
                output_quantizers[0] = copy.deepcopy(template)
            if hasattr(output_quantizers[0], "enabled"):
                output_quantizers[0].enabled = True

        param_quantizers = getattr(module, "param_quantizers", None)
        if param_quantizers is not None:
            for quantizer in param_quantizers.values():
                if quantizer is not None and hasattr(quantizer, "enabled"):
                    quantizer.enabled = True

        forced_linears += 1

    print(
        f"[TORCH] Forced activation quantizers before encoding import: "
        f"{forced_linears} Linear modules, {forced_matmuls} MatMul modules"
    )


def build_onnx_session(
    quant_weights: str,
    provider: str,
    graph_optimization_level: str,
) -> Dict[str, Any]:
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = get_onnx_graph_optimization_level(
        graph_optimization_level
    )

    enable_py_op(True)
    session_options.register_custom_ops_library(get_library_path())

    session = ort.InferenceSession(
        quant_weights,
        sess_options=session_options,
        providers=[provider],
    )

    inputs = session.get_inputs()
    outputs = session.get_outputs()

    return {
        "backend": "onnx",
        "session": session,
        "input_name": inputs[0].name if inputs else None,
        "output_names": [output.name for output in outputs],
        "model": None,
        "sim": None,
        "graph_optimization_level": graph_optimization_level,
        "encoding_path": None,
    }


def load_aimet_checkpoint(
    quant_weights: str,
    device: torch.device,
) -> Dict[str, Any]:
    print("[TORCH] No encoding_path provided, trying AIMET checkpoint load...")

    sim = quantsim.load_checkpoint(quant_weights)
    sim.model.to(device).eval()

    return {
        "backend": "torch",
        "model": sim.model,
        "sim": sim,
        "session": None,
        "input_name": None,
        "output_names": None,
        "graph_optimization_level": None,
        "encoding_path": None,
    }


def checkpoint_looks_bn_folded(state_dict: Dict[str, torch.Tensor]) -> bool:
    has_conv_bias = any(key.endswith(".conv1.bias") or key.endswith(".conv2.bias") or key.endswith(".conv3.bias")
                        for key in state_dict.keys())
    has_bn_params = any(".bn" in key for key in state_dict.keys())
    return has_conv_bias and not has_bn_params


def maybe_force_mm_quantizers(sim: QuantizationSimModel, enabled: bool) -> None:
    if not enabled:
        return

    print("[TORCH] Forcing MatMul and Linear quantizers before loading encodings...")
    force_all_matmul_quantizers(sim)
    force_all_linear_quantizers(sim)


def rebuild_model_with_encodings(
    quant_weights: str,
    encoding_path: str,
    config: Any,
    device: torch.device,
    quant_scheme: str,
    default_output_bw: int,
    default_param_bw: int,
    config_path: Optional[str],
    fuse_conv_bn: bool,
    enable_bn_fold: bool,
    skip_layer_names: Optional[List[str]],
    force_mm_quant: bool = False,
) -> Dict[str, Any]:
    if config is None:
        raise ValueError(
            "When encoding_path is provided, you must also provide config "
            "so the FP32 model can be rebuilt before applying encodings."
        )

    print(f"[TORCH] encoding_path provided: {encoding_path}")
    print("[TORCH] Rebuilding FP32 model and applying encodings...")

    cfg, dataset, data_loader = build_eval_loader(config)
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    ckpt = torch.load(quant_weights, map_location="cpu", weights_only=False)
    state_dict = ckpt.model.state_dict()

    inferred_bn_fold = checkpoint_looks_bn_folded(state_dict)
    should_bn_fold = enable_bn_fold or inferred_bn_fold

    if fuse_conv_bn:
        print("[TORCH] Applying mmcv fuse_conv_bn before loading weights")
        model = fuse_conv_bn_model(model)

    model.CLASSES = getattr(dataset, "CLASSES", None)
    model.PALETTE = getattr(dataset, "PALETTE", None)
    model = model.to(device).eval()

    first_batch = prepare_batch(next(iter(data_loader)), device)
    wrapped_model = AimetTraceWrapper(model=model).to(device).eval()
    wrapped_model.set_batch(first_batch)

    real_img = ensure_trace_img_shape(extract_single_img(first_batch))
    dummy_input = torch.zeros_like(real_img)

    if inferred_bn_fold and not enable_bn_fold:
        print("[TORCH] Checkpoint appears BN-folded; enabling AIMET BN fold to match export")
    maybe_run_bn_fold(wrapped_model, dummy_input, should_bn_fold)

    print(f"[TORCH] Loading exported AIMET weights from: {quant_weights}")
    missing, unexpected = wrapped_model.model.load_state_dict(state_dict, strict=False)
    print(f"[TORCH] Missing keys: {len(missing)}")
    print(f"[TORCH] Unexpected keys: {len(unexpected)}")
    if missing:
        print("[TORCH] First missing keys:", missing[:20])
    if unexpected:
        print("[TORCH] First unexpected keys:", unexpected[:20])

    sim = create_quant_sim(
        model=wrapped_model,
        device=device,
        dummy_input=dummy_input,
        quant_scheme=quant_scheme,
        default_output_bw=default_output_bw,
        default_param_bw=default_param_bw,
        config_path=config_path,
        skip_layer_names=skip_layer_names,
    )

    maybe_force_mm_quantizers(sim, force_mm_quant)
    force_activation_quantizers_for_encoding_import(sim)
    print("has load_encodings:", hasattr(sim, "load_encodings"))
    sim.load_encodings(encoding_path, strict=True, partial=False)

    log_uninitialized_quantizers(sim)
    sim.model.to(device).eval()

    return {
        "backend": "torch",
        "model": sim.model,
        "sim": sim,
        "session": None,
        "input_name": None,
        "output_names": None,
        "graph_optimization_level": None,
        "encoding_path": encoding_path,
    }


SKIP_LAYER_NAMES = [
    # AIMET ONNX export does not preserve q_proj/k_proj parameter initializers
    # for these wrapped MultiheadAttention modules, so exporting param encodings
    # for them is inconsistent. Excluding the wrapper keeps export/reload aligned.
    # "model.pts_bbox_head.latent_decoder.layers.0.attentions.0.attn",
    # "model.pts_bbox_head.latent_decoder.layers.1.attentions.0.attn",
    # "model.pts_bbox_head.latent_decoder.layers.2.attentions.0.attn",
    # "model.pts_bbox_head.way_decoder.layers.0.attentions.0.attn",
    # # These BEV encoder blocks dominate both PCC loss and calibration observer
    # # cost. Keep them as float islands unless you are explicitly testing full
    # # INT8 coverage for this attention stack.
    # "model.pts_bbox_head.transformer.encoder.layers.0.attentions.1",
    # "model.pts_bbox_head.transformer.encoder.layers.1.attentions.1",
    # "model.pts_bbox_head.transformer.encoder.layers.2.attentions.1",
    # "model.pts_bbox_head.transformer.encoder.layers.0.ffns.0",
    # "model.pts_bbox_head.transformer.encoder.layers.1.ffns.0",
    # "model.pts_bbox_head.transformer.encoder.layers.2.ffns.0",
]


def load_quantized_model(
    quant_weights: str,
    device: torch.device,
    provider: str = "CPUExecutionProvider",
    graph_optimization_level: str = "basic",
    encoding_path: Optional[str] = None,
    config: Optional[Any] = None,
    fuse_conv_bn: bool = False,
    quant_scheme: str = "tf_enhanced",
    default_output_bw: int = 8,
    default_param_bw: int = 8,
    config_path: Optional[str] = None,
    enable_bn_fold: bool = False,
    force_mm_quant: bool = False,
) -> Dict[str, Any]:
    
    print("Loading quantized model...")
    ext = os.path.splitext(quant_weights)[1].lower()

    if ext == ".onnx":
        if force_mm_quant:
            print("[ONNX] --force_mm_quant ignored for ONNX Runtime evaluation")
        return build_onnx_session(
            quant_weights=quant_weights,
            provider=provider,
            graph_optimization_level=graph_optimization_level,
        )

    if encoding_path is None:
        if force_mm_quant:
            print("[TORCH] --force_mm_quant ignored when loading an AIMET checkpoint directly")
        return load_aimet_checkpoint(
            quant_weights=quant_weights,
            device=device,
        )

    return rebuild_model_with_encodings(
        quant_weights=quant_weights,
        encoding_path=encoding_path,
        config=config,
        device=device,
        quant_scheme=quant_scheme,
        default_output_bw=default_output_bw,
        default_param_bw=default_param_bw,
        config_path=config_path,
        fuse_conv_bn=fuse_conv_bn,
        enable_bn_fold=enable_bn_fold,
        skip_layer_names=SKIP_LAYER_NAMES,
        force_mm_quant=force_mm_quant,
    )
