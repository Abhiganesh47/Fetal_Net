from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fetalnet.storage import upsert_manifest_rows, read_manifest


class StorageTests(unittest.TestCase):
    def test_manifest_resolves_images_outside_manifest_directory(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "Dataset" / "Raw" / "Ultrasound"
            splits = root / "Dataset" / "Splits"
            raw.mkdir(parents=True)
            splits.mkdir(parents=True)
            image = raw / "sample.png"
            image.write_bytes(b"sample")

            manifest = upsert_manifest_rows(
                splits / "manifest.csv",
                raw,
                [{"image_path": str(image), "label": "normal", "patient_id": "P1", "sequence_id": "", "frame_index": ""}],
            )

            row = read_manifest(manifest)[0]
            resolved = (manifest.parent / row["image_path"]).resolve()
            self.assertEqual(resolved, image.resolve())


if __name__ == "__main__":
    unittest.main()
