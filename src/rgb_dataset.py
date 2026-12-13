"""RGB-preserving adapter for upstream CamLocDataset's unaugmented mode 0."""
from pathlib import Path
import sys
from torchvision import transforms

UPSTREAM = Path(__file__).resolve().parents[1] / 'external' / 'dsacstar'
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))
from dataset import CamLocDataset  # upstream, unmodified


class RGBDataset(CamLocDataset):
    """Same geometry, pose and focal handling as upstream, with RGB in [0,1].

    Only deterministic, unaugmented mode 0 is supported. Normalization belongs
    to the projection module, after RGB mixing. Upstream augmentation converts
    to grayscale before jitter and therefore cannot be used here.
    """
    def __init__(self, root_dir, image_height=480):
        super().__init__(str(root_dir), mode=0, augment=False, image_height=image_height)
        self.image_transform = transforms.Compose([
            transforms.ToPILImage(), transforms.Resize(image_height), transforms.ToTensor()
        ])
