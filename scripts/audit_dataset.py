"""Read-only DSAC* scene split coverage audit."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def image_stem(p):
    for marker in (".color", ".pose", ".calibration", ".depth"):
        if marker in p.stem:
            return p.stem.split(marker)[0]
    return p.stem


def audit(root: Path):
    root = root.resolve()
    result = {"scene_root": str(root), "splits": {}, "pass": True, "warnings": []}
    for split in ("train", "test"):
        p = root / split
        grouped = {}
        for kind in ("rgb", "poses", "calibration", "depth"):
            d = p / kind
            files = sorted(f for f in d.iterdir() if f.is_file() or f.is_symlink()) if d.is_dir() else []
            grouped[kind] = {"count": len(files), "keys": {image_stem(f) for f in files}}
        rgb, poses, cal = (grouped[k]["keys"] for k in ("rgb", "poses", "calibration"))
        record = {k: grouped[k]["count"] for k in grouped}
        record["rgb_pose_match"] = bool(rgb) and rgb == poses
        record["rgb_calibration_match"] = bool(rgb) and rgb == cal
        record["broken_links"] = []
        for kind in ("rgb", "poses", "calibration"):
            d = p / kind
            if d.is_dir():
                record["broken_links"] += [str(f) for f in d.iterdir() if f.is_symlink() and not f.exists()]
        result["splits"][split] = record
        result["pass"] &= record["rgb_pose_match"] and record["rgb_calibration_match"] and not record["broken_links"]
        if split == "train" and record["depth"] == 0:
            result["warnings"].append("Mode-1 initialization requires registered/rendered depth, absent in train/depth.")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scene_dir", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = audit(args.scene_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if report["pass"] else 2)
