# EL4001 — DSAC* RGB Color Projection

> **Status: scaffold and CPU unit tests only.** GPU installation, DSAC* C++ extension, 7-Scenes acquisition and A–E training remain unverified / not run.

This is the EL4001 Computer Vision team project implementing an experiment framework for evaluating RGB-to-grayscale input projections in DSAC* camera relocalization.

## Research question
Does a learned RGB-to-gray projection trained with **pose-level** supervision differ from the same projection trained with **reprojection** supervision in accuracy and synthetic photometric robustness?

## Planned comparisons

| Group | Projection | Objective for projection |
|---|---|---|
| A | Fixed grayscale | No trainable projection |
| B-R/G/B | Single R/G/B channel | No trainable projection |
| C | Learned linear RGB mixing | Reprojection loss |
| D | Learned linear RGB mixing | Pose loss |
| E | Learned log-linear mixing | Pose loss (formula not yet finalized) |

**C vs D is the primary controlled comparison.** Start from identical scene-coordinate network and projection initialization; freeze the CNN in the first pilot, then analyze joint fine-tuning separately. Merely comparing DSAC*'s stock initialization and E2E stages would confound objective and training-stage effects.

## Quick start (WSL/Linux)

```bash
conda env create -f environment.yml
conda activate dsac-color
python scripts/check_environment.py --output outputs/environment_report.json
python -m unittest discover -s tests -v
PYTHONPATH=. python scripts/check_grayscale_equivalence.py --output outputs/grayscale_equivalence.json
bash scripts/prepare_upstream.sh
```

`environment.yml` is a **proposed modern environment**, not a verified DSAC* build. The original project uses old PyTorch/OpenCV versions and its C++ extension requires porting and independent forward/backward smoke checks before training. The upstream source is cloned only when the last command is explicitly run.

## Main files
- `src/color_projection.py`: fixed RGB channel mix and learned softmax-constrained linear mix.
- `scripts/check_environment.py`: CUDA, dependencies and extension-import preflight.
- `scripts/check_grayscale_equivalence.py`: compares float projection with PIL grayscale.
- `scripts/audit_dataset.py`: RGB/pose/calibration split integrity.
- `tests/`: CPU unit tests.
- `docs/`: compatibility assessment, experiment gates.
- `protocol/`: Korean experiment protocol and implementation handoff.

See `docs/EXPERIMENT_GATES.md` before attempting a GPU experiment.

## Important limitations
- CPU unit tests do **not** verify DSAC* Pose Loss gradients.
- Official 7-Scenes raw depth is not registered to RGB; use verified rendered/aligned depth if initializing with depth.
- No dataset or checkpoint is committed. Run outputs and `external/` are gitignored.
- Log upstream SHA, dependency versions, dataset provenance, seed, exact checkpoint, training budget and perturbation settings.

Sources: [official DSAC*](https://github.com/vislearn/dsacstar) and [7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/).
