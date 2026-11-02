# DSAC* upstream environment audit

Official source: https://github.com/vislearn/dsacstar

## Verified implementation facts

| File | Finding |
|---|---|
| dataset.py | Applies torchvision Grayscale() before normalize(mean=[0.4], std=[0.25]); optional training brightness/contrast jitter after grayscale. |
| network.py | First layer Conv2d(1,32,3,1,1); predicts scene-coordinate map at 1/8 spatial resolution. |
| train_init.py | Initializes scene coordinates using reprojection-related constraints or 3D coordinate supervision depending on mode. |
| train_e2e.py | Calls dsacstar.backward_rgb() to obtain scene-coordinate gradients, then torch.autograd.backward(scene_coordinates, supplied_gradients). |
| dsacstar/setup.py | Builds a custom C++ extension linked against OpenCV core/calib3d and OpenMP. |
| README.md | Original tested versions PyTorch 1.6, CUDA 10.2, OpenCV 3.4; warns original extension does not support OpenCV 4.x. |

## G0 — portability and GPU checks

The proposed environment.yml selects PyTorch 2.5.1 / CUDA 12.4 / OpenCV 4.10 for modern Ada GPUs. This is a **candidate environment**, not a completed compatibility port.

1. Inspect NVIDIA driver, python interpreter, PyTorch CUDA runtime and basic CUDA matrix multiplication.
2. Clone official DSAC* in external/dsacstar; record the exact upstream commit SHA.
3. Port the C++ extension to modern OpenCV in an isolated patch; document the diff and compiler ABI.
4. Build and verify import dsacstar.
5. Test actual forward_rgb and backward_rgb with shape-valid synthetic inputs; require finite outputs and gradients.
6. Only then run baseline inference on 7-Scenes.

Do not silently patch original source or claim G0 passed based on a Python import alone.

## Data warning

Official raw Microsoft 7-Scenes depth maps are not aligned to RGB. Do not use these raw depth maps for mode-1 initialization. Use the author's registered/rendered depth data with documented provenance and verify RGB/pose/calibration/depth correspondence.

Official setup_7scenes.py creates datasets/7scenes_<scene>/{train,test}/ and uses symlinks. All dataset and checkpoint files must remain outside commits.
