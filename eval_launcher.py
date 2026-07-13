from pathlib import Path

from utils.script_launcher import run_script

REPO_ROOT = Path(__file__).resolve().parent

cmd = [
    str(REPO_ROOT / "py310_ssr" / "bin" / "python"),
    "-u",
    "run_eval.py",
    "--config", str(REPO_ROOT / "ssr" / "projects" / "configs" / "SSR_e2e.py"),
    "--quant_weights", str(REPO_ROOT / "quantized_export" / "vad_detector_int8" / "vad_detector_int8.pth"),
    "--config_path", str(REPO_ROOT / "config" / "fully_symmetric.json"),
    "--encoding_path", str(REPO_ROOT / "quantized_export" / "vad_detector_int8" / "vad_detector_int8_torch.encodings"),
    "--eval", "bbox",
    "--device", "cuda",
    "--provider", "CUDAExecutionProvider",
    "--max_samples", "6019",
    "--enable_bn_fold",
]

run_script(
    cmd,
    cwd=str(REPO_ROOT),
    label="launcher | eval_model",
    extra_env={"WORKING_DIR": str(REPO_ROOT)},
)
