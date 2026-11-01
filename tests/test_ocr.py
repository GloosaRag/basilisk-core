"""Unit tests for the OCR seam: types, page routing, pixel mapping.

No engine is installed or imported: rapidocr/onnxruntime/cv2/numpy must stay
out of sys.modules, and the rotated-page case uses pymupdf only.
"""

import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from basilisk import ocr
from basilisk.ingest import PageBlock

HEAVY = ("rapidocr", "onnxruntime", "cv2", "numpy")

PROBE = """
import sys
sys.path.insert(0, sys.argv[1])
import basilisk.ocr
print(int(basilisk.ocr.ocr_available()))
print(",".join(m for m in ("rapidocr", "onnxruntime", "cv2", "numpy")
               if m in sys.modules) or "-")
"""


class OcrSeamTest(unittest.TestCase):
    def test_ocr_line_is_frozen_with_optional_confidence(self):
        line = ocr.OcrLine("text", (1.0, 2.0, 3.0, 4.0))
        self.assertIsNone(line.confidence)
        self.assertEqual(ocr.OcrLine("t", (0.0, 0.0, 1.0, 1.0), 0.9)
                         .confidence, 0.9)
        with self.assertRaises(FrozenInstanceError):
            line.text = "changed"  # type: ignore[misc]

    def test_import_and_availability_load_no_engine(self):
        # A fresh interpreter: other tests cannot have cached the packages.
        out = subprocess.run(
            [sys.executable, "-c", PROBE, str(SRC)],
            capture_output=True, text=True, timeout=120, check=True)
        available, heavy = out.stdout.split()
        self.assertIn(available, ("0", "1"))
        self.assertEqual(heavy, "-")

    def test_ocr_available_checks_rapidocr_without_import(self):
        with patch("importlib.util.find_spec", return_value=None) as find:
            self.assertFalse(ocr.ocr_available())
        find.assert_called_once_with("rapidocr")
        with patch("importlib.util.find_spec", return_value=object()):
            self.assertTrue(ocr.ocr_available())

    def test_ocr_available_fails_safe_on_broken_import(self):
        with patch("importlib.util.find_spec", side_effect=ValueError("bad")):
            self.assertFalse(ocr.ocr_available())

    def test_error_types_are_recoverable(self):
        for exc in (ocr.OcrUnavailable, ocr.OcrTimeout):
            self.assertTrue(issubclass(exc, ocr.OcrError))
        self.assertTrue(issubclass(ocr.OcrError, RuntimeError))


class OcrLinesToBlocksTest(unittest.TestCase):
    def test_rect_maps_with_independent_scales(self):
        line = ocr.OcrLine("a", (10.0, 20.0, 30.0, 40.0))
        self.assertEqual(
            ocr.ocr_lines_to_blocks([line], (100.0, 100.0), (200.0, 400.0)),
            [("a", (20.0, 80.0, 60.0, 160.0))])

    def test_identity_when_raster_is_page_sized(self):
        line = ocr.OcrLine("b", (1.0, 2.0, 3.0, 4.0))
        out = ocr.ocr_lines_to_blocks([line], (600.0, 400.0), (600.0, 400.0))
        self.assertEqual(out, [("b", (1.0, 2.0, 3.0, 4.0))])

    def test_quad_becomes_axis_aligned_bounds(self):
        quad = ((30.0, 40.0), (10.0, 40.0), (10.0, 20.0), (30.0, 20.0))
        out = ocr.ocr_lines_to_blocks(
            [ocr.OcrLine("c", quad)], (100.0, 100.0), (100.0, 100.0))
        self.assertEqual(out, [("c", (10.0, 20.0, 30.0, 40.0))])

    def test_results_build_page_blocks(self):
        out = ocr.ocr_lines_to_blocks(
            [ocr.OcrLine("d", (0.0, 0.0, 10.0, 10.0))],
            (10.0, 10.0), (100.0, 100.0))
        blocks = [PageBlock(text, bbox) for text, bbox in out]
        self.assertEqual(blocks, [PageBlock("d", (0.0, 0.0, 100.0, 100.0))])

    def test_blank_lines_are_dropped(self):
        out = ocr.ocr_lines_to_blocks(
            [ocr.OcrLine("  ", (0.0, 0.0, 1.0, 1.0))],
            (10.0, 10.0), (10.0, 10.0))
        self.assertEqual(out, [])

    def test_bad_pixel_size_is_rejected(self):
        with self.assertRaises(ValueError):
            ocr.ocr_lines_to_blocks([], (0.0, 100.0), (100.0, 100.0))

    def test_empty_bbox_is_rejected(self):
        with self.assertRaises(ValueError):
            ocr.ocr_lines_to_blocks(
                [ocr.OcrLine("e", ())],  # type: ignore[arg-type]
                (10.0, 10.0), (10.0, 10.0))


class RotatedPageMappingTest(unittest.TestCase):
    """The raster is the DISPLAYED page, so rotation is already applied."""

    def test_rotated_page_box_lands_in_page_rect(self):
        doc = pymupdf.open()
        try:
            page = doc.new_page(width=400, height=600)
            # Bottom-of-page text: outside the rotated 600x400 frame until
            # the rotation matrix maps it, so a naive mapping would fail.
            source = pymupdf.Rect(50, 500, 250, 530)
            page.insert_textbox(source, "Rotated text", fontsize=12)
            page.set_rotation(90)
            displayed = source * page.rotation_matrix
            self.assertFalse(page.rect.contains(source))
            self.assertTrue(page.rect.contains(displayed))

            pix = page.get_pixmap(dpi=144)
            sx = page.rect.width / pix.width
            sy = page.rect.height / pix.height
            pixel_box = (displayed.x0 / sx, displayed.y0 / sy,
                         displayed.x1 / sx, displayed.y1 / sy)

            (text, bbox), = ocr.ocr_lines_to_blocks(
                [ocr.OcrLine("Rotated text", pixel_box)],
                (pix.width, pix.height),
                (page.rect.width, page.rect.height))

            self.assertEqual(text, "Rotated text")
            mapped = pymupdf.Rect(bbox)
            self.assertTrue(page.rect.contains(mapped))
            self.assertAlmostEqual(mapped.x0, displayed.x0, delta=0.5)
            self.assertAlmostEqual(mapped.y0, displayed.y0, delta=0.5)
            self.assertAlmostEqual(mapped.x1, displayed.x1, delta=0.5)
            self.assertAlmostEqual(mapped.y1, displayed.y1, delta=0.5)
        finally:
            doc.close()


class RealRasterMappingTest(unittest.TestCase):
    """Ink in the actual pixmap, not arithmetic round-tripped on itself."""

    def test_rotated_ink_maps_to_the_displayed_frame(self):
        doc = pymupdf.open()
        try:
            page = doc.new_page(width=300, height=420)
            source = pymupdf.Rect(50, 60, 150, 110)
            page.draw_rect(source, color=(1, 0, 0), fill=(1, 0, 0))
            page.set_rotation(90)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(1, 1),
                                   colorspace=pymupdf.csRGB, alpha=False)
            n = pix.n
            xs, ys = [], []
            for y in range(pix.height):
                row = pix.samples[y * pix.width * n:(y + 1) * pix.width * n]
                for x in range(pix.width):
                    r, g, b = row[x * n:x * n + 3]
                    if r > 200 and g < 80 and b < 80:
                        xs.append(x)
                        ys.append(y)
            self.assertTrue(xs, "the red mark was not rendered")
            pixel_box = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
            (_, bbox), = ocr.ocr_lines_to_blocks(
                [ocr.OcrLine("mark", pixel_box)],
                (pix.width, pix.height),
                (page.rect.width, page.rect.height))
            expected = source * page.rotation_matrix
            for got, want in zip(bbox, (expected.x0, expected.y0,
                                        expected.x1, expected.y1),
                                strict=True):
                self.assertAlmostEqual(got, want, delta=2.0)
        finally:
            doc.close()


if __name__ == "__main__":
    unittest.main()
