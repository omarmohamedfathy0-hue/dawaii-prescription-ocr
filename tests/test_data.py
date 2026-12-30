import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from dawaii.synthetic import make_data
from dawaii.train import Documents, validate_splits


class DataTests(unittest.TestCase):
    def test_overlap_checked_after_decoding(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "demo"
            make_data(root)
            train, test = Documents(root, "train"), Documents(root, "test")
            validate_splits(train, test)
            with self.assertRaisesRegex(ValueError, "Overlapping image paths"):
                validate_splits(train, train)
            source = root / "images" / "train-0.png"
            target = root / "images" / "test-0.png"
            with Image.open(source) as image:
                image.save(target, compress_level=0)
            self.assertNotEqual(source.read_bytes(), target.read_bytes())
            with self.assertRaisesRegex(ValueError, "Identical image content"):
                validate_splits(train, test)

    def test_malformed_records_fail_before_file_access(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for row in (None, {}, {"image": 1, "items": []}, {"image": "page.png", "items": "[]"}):
                with self.subTest(row=row):
                    (root / "train.json").write_text(json.dumps([row]), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "image filename"):
                        Documents(root, "train")

    def test_reading_and_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "images").mkdir()
            image = Image.new("RGB", (100, 100), "white")
            image.save(root / "images" / "page.png")
            image.save(root / "other.png")
            labels = root / "train.json"
            row = {"image": "page.png", "items": ["Pencil"]}
            labels.write_text(json.dumps([row]))
            sample, lines = Documents(root, "train")[0]
            self.assertEqual((sample.size, lines), ((96, 96), ["Pencil"]))
            labels.write_text(json.dumps([row, row]))
            with self.assertRaises(ValueError):
                Documents(root, "train")
            row["image"] = "../other.png"
            labels.write_text(json.dumps([row]))
            with self.assertRaises(ValueError):
                Documents(root, "train")
