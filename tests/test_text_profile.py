"""Text profile from the adapter (TZ C4.9, audit CORE-74).

Entry-end punctuation, list markers and the heading length were D&D
constants inside ingest. A domain declares them in its TextProfile; the
default profile reproduces SRD 5.1 ingest byte for byte (2,643 chunks,
same ids, checked when this landed). Pure helpers, no PDF.
"""

import dataclasses
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk import ingest
from basilisk.domain import TextProfile, get_adapter
from toy_domain import TOY

LEGAL = TextProfile(entry_end=".", bullets=("▪", "(a)"), heading_max_chars=120)


class ProfileTest(unittest.TestCase):
    def test_dnd_uses_the_default_profile(self):
        self.assertEqual(get_adapter("dnd-5e").text_profile, TextProfile())
        self.assertEqual(TOY.text_profile, TextProfile())

    def test_entry_end_decides_where_an_entry_stops(self):
        text = "Fireball\n\nBlast of flame!\n\nNext rule."
        self.assertEqual(ingest._glue_headings(text),
                         "Fireball\nBlast of flame!\n\nNext rule.")
        # '!' does not end an entry in this profile: absorption continues.
        self.assertEqual(ingest._glue_headings(text, LEGAL),
                         "Fireball\nBlast of flame!\nNext rule.")

    def test_bullets_come_from_the_profile(self):
        self.assertEqual(ingest.clean_block("▪ one ▪ two"), "▪ one ▪ two")
        self.assertEqual(ingest.clean_block("▪ one ▪ two", profile=LEGAL),
                         "▪ one\n▪ two")
        self.assertEqual(ingest.clean_block("• a • b"), "• a\n• b")  # default

    def test_lists_stop_heading_absorption_per_profile(self):
        text = "Duties\n\n▪ keep records\n\nOther."
        self.assertEqual(ingest._glue_headings(text, LEGAL), text)
        # Default profile: '▪' is no bullet, so the heading absorbs through
        # the unterminated line up to the first sentence end.
        self.assertEqual(ingest._glue_headings(text),
                         "Duties\n▪ keep records\nOther.")

    def test_heading_length(self):
        long_heading = "Section 12 " + "x" * 90
        text = f"{long_heading}\n\nBody."
        self.assertEqual(ingest._glue_headings(text), text)  # too long: no glue
        self.assertEqual(ingest._glue_headings(text, LEGAL),
                         f"{long_heading}\nBody.")

    def test_page_chunks_follow_the_profile(self):
        text = "Fireball\n\nBlast of flame!\n\nNext rule."
        blocks = [ingest.PageBlock(p, (0, 0, 1, 1)) for p in text.split("\n\n")]
        kw = dict(doc_id="d", doc_sha256="0" * 64, page_index=0, label="1",
                  chunk_size=800, chunk_overlap=120)
        default = ingest.page_chunks(text, blocks, **kw)
        legal = ingest.page_chunks(text, blocks, profile=LEGAL, **kw)
        self.assertNotEqual([c["text"] for c in default], [c["text"] for c in legal])

    def test_adapter_carries_a_custom_profile(self):
        legal_toy = dataclasses.replace(TOY, text_profile=LEGAL)
        self.assertEqual(legal_toy.text_profile.entry_end, ".")

    def test_bad_profiles_fail_loudly(self):
        for bad in (dict(entry_end=""), dict(bullets=()), dict(bullets=(" ",)),
                    dict(heading_max_chars=0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TextProfile(**bad)


if __name__ == "__main__":
    unittest.main()
