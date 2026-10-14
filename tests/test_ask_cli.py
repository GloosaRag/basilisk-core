"""Unit tests for ask.py CLI helpers — pure arg parsing, no API calls."""

import argparse
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ask import _positive_int, parse_books_arg


class ParseBooksTest(unittest.TestCase):
    def test_all_means_no_filter(self):
        self.assertIsNone(parse_books_arg("all"))

    def test_all_tolerates_case_and_space(self):
        self.assertIsNone(parse_books_arg(" All "))

    def test_names_split_and_stripped(self):
        self.assertEqual(parse_books_arg("srd51, handbook2024ru"),
                         ["srd51", "handbook2024ru"])

    def test_empty_pieces_dropped(self):
        self.assertEqual(parse_books_arg("srd51,, "), ["srd51"])


class PositiveIntTest(unittest.TestCase):
    def test_accepts_positive(self):
        self.assertEqual(_positive_int("5"), 5)

    def test_rejects_zero_and_negative(self):
        for bad in ("0", "-3"):
            with self.assertRaises(argparse.ArgumentTypeError, msg=bad):
                _positive_int(bad)

    def test_rejects_non_integer(self):
        with self.assertRaises(ValueError):
            _positive_int("many")


if __name__ == "__main__":
    unittest.main()
