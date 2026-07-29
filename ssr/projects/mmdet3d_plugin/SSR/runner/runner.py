from __future__ import annotations

import os
import time
from copy import deepcopy
from typing import Any, Dict, Optional, Tuple

import torch
from loguru import logger

from ssr.projects.mmdet3d_plugin.SSR.runner.runner_infra import (
    DoubleStorage,
    InvocationBuffer,
    SSRRunnerInfra,
)
from ssr.projects.mmdet3d_plugin.SSR.utils.misc import extract_data_from_container
from ssr.visualization.visualization import Visualizer
from ssr.visualization.bevmaploader import BEVMapLoader

_ASSET_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../../visualization/assets"))
_CAR_ASSET_PATH = os.path.join(_ASSET_ROOT, "car2.png")
_LOGO_ASSET_PATH = os.path.join(_ASSET_ROOT, "bos_logo.png")


class SSRRunner:
    def __init__(
        self,
        device: Any,
        fp32_checkpoint_path: Optional[str] = None,
        quant_checkpoint_path: Optional[str] = None,
        encodings_path: Optional[str] = None,
        config_path: Optional[Any] = None,
        config: Optional[str] = None,
        double_cq: bool = False,
        dataset: Optional[Any] = None,
        enable_bn_fold: Optional[Any] = None,
        force_mm_quant: bool = False,
    ) -> None:
        # Basic parameters
        self.device = device
        self.config_path = config_path
        self.config = config

        # Double CQ
        self.double_cq = double_cq
        self.start_compute_event = []
        self.end_compute_event = []
        self.finish_write_event = []
        self.finish_read_event = []
        self.io_cq_id = 1 if double_cq else 0
        self.compute_cq_id = 0

        # Runner infrastructure
        self.runner_infra = SSRRunnerInfra(
            device=self.device,
            config_path=self.config_path,
            config=self.config,
            fp32_checkpoint_path=fp32_checkpoint_path,
            quant_checkpoint_path=quant_checkpoint_path,
            encodings_path=encodings_path,
            enable_bn_fold=enable_bn_fold,
            force_mm_quant=force_mm_quant,
        )

        # I/O storage
        self.input_storage = DoubleStorage() if self.double_cq else None
        self.output_storage: Dict[str, Any] = {}
        self.host_output: Dict[str, Any] = {}

        # Scheduler
        self.sched = InvocationBuffer(device=self.device, target_cq_id=self.io_cq_id)

        # Post-process helpers
        self.dataset = dataset
        self.visualizer: Optional[Visualizer] = None
        self.bevloader: Optional[BEVMapLoader] = None

        # Timing
        self.execution_time = 0.0
        self.last_time = time.time()

    # ----------------------------- Small utilities ---------------------------

    def _record_execution_time(self) -> None:
        """Update self.execution_time from the last timestamp and move the cursor."""
        end_time = time.time()
        self.execution_time = end_time - getattr(self, "last_time", 0.0)
        self.last_time = end_time

    def _not_record_execution_time(self) -> None:
        """Update self.execution_time from the last timestamp and move the cursor."""
        end_time = time.time()
        self.last_time = end_time


    def _should_post_process(self, **kwargs: Any) -> bool:
        return kwargs.get("visualize", False) or kwargs.get("validate", False)

    # ----------------------------- Core modes --------------------------------

    def _run_fp32(self, data: Dict[str, Any]) -> Any:
        """Run PyTorch fp32 model (no gradients)."""
        data_pt = extract_data_from_container(deepcopy(data), tensor="pt", device=self.device)
        with torch.no_grad():
            self.runner_infra.run_fp32(data_pt)
        return self.runner_infra.fp32_out
    
    def _run_quant(self, data: Dict[str, Any]) -> Any:
        """Run PyTorch fp32 model (no gradients)."""
        data_pt = extract_data_from_container(deepcopy(data), tensor="pt", device=self.device)
        with torch.no_grad():
            self.runner_infra.run_quant(data_pt)
        return self.runner_infra.quant_out

    # ----------------------------- Paths & Post -------------------------------

    def get_output_path(self, out_dir: str = "generated/video") -> str:
        """Construct a dated mp4 path under `out_dir` (absolute if needed)."""
        current_path = os.getcwd()
        current_path = current_path.rsplit("/", 1)[0] + "/"
        if not os.path.isabs(out_dir):
            out_dir = os.path.join(current_path, out_dir)
        os.makedirs(out_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        return os.path.join(out_dir, f"realtime_{ts}.mp4")

    def _post_process(self, quant_result, data: Dict[str, Any], **kwargs: Any) -> None:
        """Visualization/validation path (batch size currently restricted to 1)."""

        mode = kwargs.get("mode", "quant")

        # Case 1: already post-processed output from runner
        if (
            isinstance(quant_result, list)
            and len(quant_result) > 0
            and isinstance(quant_result[0], dict)
            and "pts_bbox" in quant_result[0]
        ):
            bbox_results = quant_result

        # Case 2: raw model output dict
        else:
            bbox_results = self.simple_test(
                outs=quant_result,
                img_metas=(data["img_metas"][0].data)[0],
                ego_fut_cmd=(data["ego_fut_cmd"][0].data)[0],
            )

        quant_result = bbox_results

        if kwargs.get("visualize", False):
            if mode == "fp32":
                pred_color = (0, 255, 0)
                title = "FP32"
            else:
                pred_color = (255, 0, 0)
                title = "QUANT" 

            v_st = time.time()
            visualize_result = self.dataset._format_bbox_realtime(
                {"bbox_results": quant_result}["bbox_results"], is_ttnn=True, sample_idx=kwargs.get("sample_idx", 0)
            )
            visualize_result = self.dataset._format_bbox_realtime(
                {"bbox_results": quant_result}["bbox_results"], is_ttnn=True, sample_idx=kwargs.get("sample_idx", 0)
            )
            self.visualizer.create_compare_visual(
                index=kwargs.get("sample_idx", 0),
                visualize_result=visualize_result,
                car_path=_CAR_ASSET_PATH,
                logo_path=_LOGO_ASSET_PATH,
                fps=round(1.0 / self.execution_time, 2),
                pred_color=pred_color,
                title=title,
            )
            if kwargs.get("use_bev", False):
                visualize_img = self.visualizer.get_visual()
                self.bevloader.get_token_id(visualize_result)
                new_visual = self.bevloader.create_output_bev_map(canvas=visualize_img)
                self.visualizer.set_visual(new_visual)

            if kwargs.get("realtime", False):
                keep_running = self.visualizer.show_realtime()
                if not keep_running:
                    logger.info("Realtime display stopped by user.")
            else:
                self.visualizer.show_video()

    def _post_process_compare(self, result, quant_result, data: Dict[str, Any], **kwargs: Any) -> None:
        """Visualization/validation path (batch size currently restricted to 1)."""

        # Case 1: already post-processed output from runner
        if (
            isinstance(quant_result, list)
            and len(quant_result) > 0
            and isinstance(quant_result[0], dict)
            and "pts_bbox" in quant_result[0]
        ):
            bbox_results = result
            quant_bbox_results = quant_result

        # Case 2: raw model output dict
        else:
            bbox_results = self.simple_test(
                outs=result,
                img_metas=(data["img_metas"][0].data)[0],
                ego_fut_cmd=(data["ego_fut_cmd"][0].data)[0],
            )

            quant_bbox_results = self.simple_test(
                outs=quant_result,
                img_metas=(data["img_metas"][0].data)[0],
                ego_fut_cmd=(data["ego_fut_cmd"][0].data)[0],
            )

        result = bbox_results
        quant_result = quant_bbox_results

        if kwargs.get("visualize", False):

            v_st = time.time()
            visualize_result = self.dataset._format_bbox_realtime(
                {"bbox_results": result}["bbox_results"], is_ttnn=True, sample_idx=kwargs.get("sample_idx", 0)
            )
            quant_visualize_result = self.dataset._format_bbox_realtime(
                {"bbox_results": quant_result}["bbox_results"], is_ttnn=True, sample_idx=kwargs.get("sample_idx", 0)
            )
            self.visualizer.create_compare_visual(
                index=kwargs.get("sample_idx", 0),
                visualize_result=visualize_result,
                quant_visualize_result=quant_visualize_result,
                car_path=_CAR_ASSET_PATH,
                logo_path=_LOGO_ASSET_PATH,
                fps=round(1.0 / self.execution_time, 2),
            )
            if kwargs.get("use_bev", False):
                visualize_img = self.visualizer.get_visual()
                self.bevloader.get_token_id(quant_visualize_result)
                new_visual = self.bevloader.create_output_bev_map(canvas=visualize_img)
                self.visualizer.set_visual(new_visual)

            if kwargs.get("realtime", False):
                keep_running = self.visualizer.show_realtime()
                if not keep_running:
                    logger.info("Realtime display stopped by user.")
            else:
                self.visualizer.show_video()

    # ----------------------------- Public API --------------------------------

    def dealloc_output(self) -> None:
        self.runner_infra.dealloc_output()

    def close_visualizer(self, **kwargs: Any) -> None:
        if kwargs.get("realtime", False):
            self.visualizer.close_realtime()
            logger.info("Close window")
        else:
            self.visualizer.close_video()
            logger.info(f"Video saved at {self.visualizer.video_path}")

    def simple_test(
        self,
        outs: Dict[str, Any],
        img_metas: Any,
        ego_fut_cmd: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Tuple[Any, Any]:
        """Test function without augmentation."""
        bbox_list = [dict() for _ in range(len(img_metas))]
        bbox_pts, metric_dict = self.simple_test_pts(outs, ego_fut_cmd=ego_fut_cmd)
        for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
            result_dict["pts_bbox"] = pts_bbox
            result_dict["metric_results"] = metric_dict
        return bbox_list
    
    def simple_test_pts(
        self,
        outs: Dict[str, Any],
        ego_fut_cmd: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Tuple[Any, Any, Any]:
        """Test function (batch_size=1 only)."""
        bbox_results = []
        for i in range(len(outs["ego_fut_preds"])):
            bbox_result = dict()
            bbox_result["ego_fut_preds"] = outs["ego_fut_preds"][i]
            bbox_result["ego_fut_cmd"] = ego_fut_cmd.cpu()
            bbox_results.append(bbox_result)

        assert len(bbox_results) == 1, "only support batch_size=1 now"
        metric_dict = None
        return bbox_results, metric_dict

    def run(self, data: Dict[str, Any], mode: str = "quant", **kwargs: Any) -> Any:
        if kwargs.get("visualize", False):
            if self.visualizer is None:
                self.visualizer = Visualizer(dataset=self.dataset)
                if not kwargs.get("realtime", False):
                    self.visualizer.set_output(self.get_output_path())
            if kwargs.get("use_bev", False) and self.bevloader is None:
                self.bevloader = BEVMapLoader(
                    dataset=self.dataset,
                    max_samples=kwargs.get("max_samples"),
                )
                logger.info(
                    "Pre-loading BEV map from dataset (%d samples)",
                    self.bevloader.len_data,
                )
                self.bevloader.draw_bev_map()

        output = None
        if mode == "fp32":
            output = self._run_fp32(data)
            self._not_record_execution_time()

        if mode == "quant":
            output = self._run_quant(data)
            self._record_execution_time()

        return output

    def __call__(self, *args, **kwds):
        return self.run(*args, **kwds)