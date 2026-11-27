"""Inspect CUDA capability and run the exact B0 SDPA shapes through backward."""
import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from training.config import ExperimentConfig, load_config

CUDA_BACKENDS = (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                 SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH)


def command_output(*args: str) -> dict:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10, check=False)
        return {"exit_code": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def exercise_sdpa(shape: tuple[int, ...], backend: SDPBackend, device: torch.device) -> dict:
    # Same SDPA contract as B0. Training still uses the same validated backend.
    recorded = []
    try:
        with warnings.catch_warnings(record=True) as recorded, sdpa_kernel(backend), torch.enable_grad():
            rng = torch.Generator(device=device).manual_seed(42)
            q, k, v = [
                torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng, requires_grad=True)
                for _ in range(3)
            ]
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=0.0)
            gradients = torch.autograd.grad(out.float().square().mean(), (q, k, v))
            if out.shape != q.shape or not all(torch.isfinite(t).all().item() for t in (out, *gradients)):
                raise RuntimeError("Unexpected SDPA output shape or non-finite forward/backward")
            torch.cuda.synchronize(device)
        return {"passed": True}
    except (RuntimeError, NotImplementedError) as exc:
        return {"passed": False, "error": str(exc), "warnings": [str(item.message) for item in recorded]}


def inspect_environment(config: ExperimentConfig, device_index: int) -> dict:
    device = torch.device("cuda", device_index)
    report = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": package_version("torchvision"),
        "datasets": package_version("datasets"),
        "cuda_runtime": torch.version.cuda,
        "torch_compiled_arches": torch.cuda.get_arch_list(),
        "cuda_available": torch.cuda.is_available(),
        "nvidia_smi": command_output("nvidia-smi"),
        "nvcc": command_output("nvcc", "--version"),
        "flash_attn_package_version": package_version("flash-attn"),
        "flash_attn_package_exercised": False,
        "workspace_free_bytes": shutil.disk_usage(Path.cwd()).free,
        "native_bf16": None,
        "sdpa": {},
        "selected_backend": None,
        "ready_for_b0": False,
    }
    if device_index < 0 or device_index >= torch.cuda.device_count():
        return report
    with torch.cuda.device(device):
        props = torch.cuda.get_device_properties(device)
        report.update(gpu=props.name, vram_bytes=props.total_memory,
                      compute_capability=list(torch.cuda.get_device_capability(device)),
                      native_bf16=torch.cuda.is_bf16_supported(including_emulation=False))
        if not report["native_bf16"]:
            return report
        model = config.model
        batch = config.training.microbatch
        tiles = (model.grid // model.window_size) ** 2
        shapes = ((batch * tiles, model.heads, model.window_size ** 2, model.head_dim),
                  (batch, model.heads, model.patch_tokens, model.head_dim))
        for backend in CUDA_BACKENDS:
            results = {scope: exercise_sdpa(shape, backend, device)
                       for scope, shape in zip(("window", "global"), shapes)}
            report["sdpa"][backend.name] = results
            if all(result["passed"] for result in results.values()):
                report["selected_backend"] = backend.name
                report["ready_for_b0"] = True
                break
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/vision/b0.yaml"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = inspect_environment(load_config(args.config), args.device)
    output = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    print(output, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    return 0 if report["ready_for_b0"] else 1


if __name__ == "__main__":
    sys.exit(main())
