"""Report local dependencies and CUDA readiness, without installing or training DSAC*."""
from __future__ import annotations
import argparse
import importlib
import json
import platform
import sys
from pathlib import Path


def safe_version(module_name):
    try:
        mod = importlib.import_module(module_name)
        return {"installed": True, "version": str(getattr(mod, "__version__", "unknown"))}
    except Exception as exc:
        return {"installed": False, "error": f"{type(exc).__name__}: {exc}"}


def inspect():
    res = {"platform": platform.platform(), "python": sys.version.split()[0]}
    for module in ("torch", "torchvision", "cv2", "skimage", "numpy", "dsacstar"):
        res[module] = safe_version(module)
    if res["torch"]["installed"]:
        try:
            import torch
            res["cuda_available"] = bool(torch.cuda.is_available())
            if res["cuda_available"]:
                res["cuda_runtime"] = str(torch.version.cuda)
                res["cuda_device"] = torch.cuda.get_device_name(0)
                x = torch.randn(32, 32, device="cuda")
                res["cuda_matmul_smoke_pass"] = bool(torch.isfinite(x @ x).all().item())
            else:
                res["cuda_matmul_smoke_pass"] = False
        except Exception as exc:
            res["cuda_error"] = f"{type(exc).__name__}: {exc}"
    res["projected_status"] = "G0 requires CUDA + DSAC* import + actual forward/backward extension smoke; this preflight does not invoke extension methods."
    res["g0_preflight_modules_ready"] = bool(res.get("cuda_matmul_smoke_pass") and res["dsacstar"]["installed"])
    res["g0_pass"] = False
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    obj = inspect()
    print(json.dumps(obj, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
