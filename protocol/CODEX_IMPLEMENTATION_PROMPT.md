# Codex task — staged GPU bring-up for DSAC* color projection

Repository: goinmmul/EL4001_DSAC_Color_Project
Primary research: compare color mapping trained with reprojection and pose objectives under controlled DSAC* conditions.

You are a research software engineer. Work in the cloned repository on the user's WSL GPU machine. Before editing, read README.md, docs/UPSTREAM_COMPATIBILITY.md, docs/EXPERIMENT_GATES.md and protocol/EXPERIMENT_PROTOCOL_KO.md. Respect all existing files and user changes.

## First assignment: G0–G4 only

1. Read-only audit of machine: OS, Python, conda, NVIDIA driver, CUDA runtime, compiler, OpenCV headers/libs, torch versions. Save outputs/environment_report.json; do not commit machine-specific or sensitive data.
2. Execute CPU tests and report their exact pass/fail state; resolve only genuine defects. Do not claim DSAC* runtime validated by unit tests.
3. Clone official vislearn/dsacstar into gitignored external/ (if not already present); record upstream SHA. Do not overwrite or silently modify upstream.
4. Investigate C++ extension / OpenCV4 / modern torch port. Produce a minimal reproducible patch in a separate patch directory; use explicit smoke checks for dsacstar.forward_rgb and backward_rgb, CUDA memory and finite gradients. If blocked, document exact errors and HOLD.
5. Validate provenance and file pairing for one 7-Scenes Chess dataset. Do not download data unprompted if size or license is uncertain; check official source and rendered depth alignment.
6. Run unchanged fixed-grayscale DSAC* test/train baseline only after G0/G1 PASS, with approved resource limits.
7. Integrate learnable linear projection without changing original network semantics. Confirm shape [N,1,H,W], RGB ordering, normalization and PIL numeric discrepancy.
8. Write focused tests for real C/D gradient propagation through the frozen Scene Coordinate CNN and DSAC* C++ extension. Require gradients finite/nonzero; do not interpret a local synthetic loss test as G4 PASS.

## Constraints

- No training of the complete A–E matrix before G4 PASS.
- Do not modify default baseline/checkpoint/data in place.
- Do not assume --tiny and full checkpoints are interchangeable.
- Keep train/validation/test splits and photometric perturbations separate.
- C vs D must start with identical CNN weights and mapping initialization, equal training budgets and predefined evaluation.
- Do not assert a performance improvement without repeated paired experiments.
- Never commit datasets, checkpoints, credentials, or machine-specific outputs.

## Deliverables

Write docs/GATE_STATUS.md with G0–G4 statuses (PASS/HOLD/FAIL), exact commands, evidence paths, repo upstream commit and blockers. Add source changes with tests in a focused branch and prepare a concise PR description. Summarize what is verifiably complete versus still untested.

Do not promise background execution; stop explicitly when real GPU access or dataset is unavailable.
