"""DSAC* RGB-only initialization loss, including its invalid-point fallback."""
import math
import torch

def rgb_init_loss(scene_coordinates, pose, focal, image_size):
    if scene_coordinates.ndim != 4 or scene_coordinates.shape[:2] != (1, 3):
        raise ValueError('expected [1,3,H,W]')
    if not torch.isfinite(scene_coordinates).all() or not torch.isfinite(pose).all() or not math.isfinite(float(focal)) or focal <= 0:
        raise ValueError('nonfinite predictions/pose or invalid focal')
    if pose.shape != (4, 4):
        raise ValueError('expected 4x4 pose')
    _, _, h, w = scene_coordinates.shape
    height, width = image_size
    dev, dtype = scene_coordinates.device, scene_coordinates.dtype
    y, x = torch.meshgrid(torch.arange(h, device=dev, dtype=dtype)*8+4,
                          torch.arange(w, device=dev, dtype=dtype)*8+4, indexing='ij')
    pixels = torch.stack((x, y)).reshape(2, -1)
    # Upstream inverts on CPU before transfer; retain that ordering.
    inverse = pose.inverse()[:3, :].to(device=dev, dtype=dtype)
    xyz = scene_coordinates.reshape(3, -1)
    cam = inverse @ torch.cat((xyz, torch.ones((1, h*w), device=dev, dtype=dtype)), 0)
    K = torch.eye(3, device=dev, dtype=dtype)
    K[0, 0] = K[1, 1] = focal
    K[0, 2], K[1, 2] = width / 2, height / 2
    projected = K @ cam
    error = (projected[:2] / projected[2].clamp_min(.1) - pixels).norm(dim=0)
    valid = (cam[2] >= .1) & (cam[2] <= 1000.) & (error <= 1000.)
    selected = error[valid]
    robust = torch.where(selected <= 100., selected, torch.sqrt(100. * selected.clamp_min(100.))).sum()
    proxy = torch.cat(((pixels - torch.tensor([[width/2], [height/2]], device=dev, dtype=dtype)) * (10. / focal),
                       torch.ones((1, h*w), device=dev, dtype=dtype)), 0)
    fallback = (cam[:, ~valid] - proxy[:, ~valid]).abs().sum()
    return (robust + fallback) / (h*w), int(valid.sum().item()), h*w
