"""Quantify differences between PIL grayscale and differentiable float RGB luma."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from src.color_projection import FixedProjection, LearnedLinearProjection


def run(seed=17, count=8, height=64, width=80):
    rng = np.random.default_rng(seed)
    errors = []
    fixed = FixedProjection()
    learned = LearnedLinearProjection()
    for _ in range(count):
        rgb = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        pil_gray = np.asarray(Image.fromarray(rgb, mode="RGB").convert("L"), dtype=np.float32) / 255.
        x = torch.from_numpy(rgb.astype("float32") / 255.).permute(2, 0, 1).unsqueeze(0)
        approx = fixed(x).squeeze().detach().numpy()
        errors.append(np.abs(approx - (pil_gray - 0.4) / 0.25))
        assert torch.allclose(fixed(x), learned(x), atol=1e-6)
    err = np.stack(errors)
    return {
        "seed": seed, "images": count,
        "reference": "PIL RGB uint8 -> L -> float/255 -> (x-0.4)/0.25",
        "mean_abs_normalized": float(err.mean()),
        "max_abs_normalized": float(err.max()),
        "bitwise_equal": bool(np.all(err == 0)),
        "warning": "Small quantization differences expected; NOT a DSAC* end-to-end test.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = run()
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
