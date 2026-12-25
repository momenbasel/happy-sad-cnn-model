import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import io
import sys

from PIL import Image

import main


class ImageTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.image = Path(directory.name) / "example.png"
        self.model = Path(directory.name) / "fixture.h5"
        Image.new("RGB", (4, 3), color=(200, 50, 25)).save(self.image)

    def cli(self, *args):
        command = ["main.py", str(self.image), "--model", str(self.model), *args]
        with patch.object(sys, "argv", command), patch("sys.stdout", new_callable=io.StringIO) as output:
            code = main.main()
            return code, output.getvalue()

    def test_check_does_not_load_model(self):
        self.model.write_bytes(b"fixture")
        with patch.object(main, "predict", side_effect=AssertionError):
            code, output = self.cli("--check", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output), {"width": 4, "height": 3, "mode": "RGB", "model_present": True})
        self.assertEqual(main.read_image(self.image).getpixel((0, 0)), (200, 50, 25))

    def test_missing_model(self):
        code, output = self.cli("--check")
        self.assertEqual(code, 1)
        self.assertIn("Missing or empty", output)

    def test_invalid_image_and_threshold(self):
        with patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as exc:
                self.cli("--threshold", "nan")
            self.assertEqual(exc.exception.code, 2)
            self.image.write_bytes(b"invalid")
            with self.assertRaises(SystemExit) as exc:
                self.cli("--check")
            self.assertEqual(exc.exception.code, 2)

    def test_scores(self):
        self.assertEqual(main.classify(0.5, 0.5), "happy")
        self.assertEqual(main.classify(0.51, 0.5), "sad")
        for score in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                main.classify(score, 0.5)

    def test_mock_prediction(self):
        self.model.write_bytes(b"fixture")
        with patch.object(main, "predict", return_value=0.7):
            code, output = self.cli("--threshold", "0.8", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["label"], "happy")
