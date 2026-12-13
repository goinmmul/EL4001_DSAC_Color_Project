"""Valid-prediction subset of the DSAC* RGB initialization loss."""
import torch


def reprojection_loss(scene_coordinates, pose, focal, image_size, subsample=8,
                      min_depth=0.1, max_depth=1000., hard_clamp=1000., soft_clamp=100.):
    """Batch-size-one robust pixel error; rejects invalid predictions, no proxy targets."""
    if scene_coordinates.ndim != 4 or scene_coordinates.shape[:2] != (1, 3):
        raise ValueError('expected [1,3,H,W] scene coordinates')
    _, _, h, w = scene_coordinates.shape
    height, width = image_size
    y, x = torch.meshgrid(torch.arange(h, device=scene_coordinates.device),
                          torch.arange(w, device=scene_coordinates.device), indexing='ij')
    pixels = torch.stack((x * subsample + subsample / 2, y * subsample + subsample / 2)).reshape(2, -1)
    world = scene_coordinates[0].reshape(3, -1)
    inv = torch.linalg.inv(pose.to(device=world.device, dtype=world.dtype))
    camera = inv[:3, :3] @ world + inv[:3, 3:4]
    z = camera[2]
    projected = torch.stack((focal * camera[0] / z.clamp_min(min_depth) + width / 2,
                             focal * camera[1] / z.clamp_min(min_depth) + height / 2))
    error = (projected - pixels).norm(dim=0)
    valid = (z >= min_depth) & (z <= max_depth) & (error <= hard_clamp)
    if not valid.any():
        raise RuntimeError('no valid scene-coordinate predictions for reprojection')
    error = error[valid]
    # Keep the inactive square-root branch away from its infinite derivative at zero.
    robust = torch.where(error <= soft_clamp, error,
                         torch.sqrt(soft_clamp * error.clamp_min(soft_clamp)))
    # The official script divides the sum by all predictions, not valid count.
    return robust.sum() / (h * w), int(valid.sum().item()), h * w
