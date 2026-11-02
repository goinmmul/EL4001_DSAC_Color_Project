import tempfile
import unittest
from pathlib import Path
from scripts.audit_dataset import audit


class DatasetAuditTests(unittest.TestCase):
    def create_fixture(self, root):
        for split in ("train", "test"):
            for kind, suffix in (("rgb", "color.png"), ("poses", "pose.txt"), ("calibration", "calibration.txt")):
                d = root / split / kind
                d.mkdir(parents=True, exist_ok=True)
                (d / f"seq-01-frame-000001.{suffix}").write_text("test")

    def test_consistent_split_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.create_fixture(root)
            self.assertTrue(audit(root)["pass"])

    def test_missing_calibration_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.create_fixture(root)
            (root / "train/calibration/seq-01-frame-000001.calibration.txt").unlink()
            self.assertFalse(audit(root)["pass"])


if __name__ == "__main__":
    unittest.main()
