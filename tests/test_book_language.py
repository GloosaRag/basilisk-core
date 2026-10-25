"""Book language for the LangMap (TZ C4.5, audit CORE-65).

Uses the real offline fast_langdetect 'lite' model (ships with the
package, no download) where the point is the detector's input; fakes
where the point is sampling and voting.
"""

import unittest

from ragout.index import (UNKNOWN_LANG, detect_book_language,
                          sample_book_chunks, vote_language)

RU = ("Захват. Если вы хотите схватить существо или бороться с ним, вы "
      "можете совершить особую рукопашную атаку. ")
EN_LEGAL = ("This work includes material taken from the System Reference "
            "Document and is licensed under the Creative Commons license. ")


def chunk(text, page_type="Content", page=1):
    return {"text": text, "page_type": page_type, "page": page}


class RealDetectorTest(unittest.TestCase):
    def test_english_legal_front_matter_does_not_decide_a_russian_book(self):
        chunks = ([chunk(EN_LEGAL * 4, "Legal", 0)] * 5
                  + [chunk(RU * 6, "Content", p) for p in range(1, 9)])
        self.assertEqual(detect_book_language(chunks), "ru")

    def test_the_whole_chunk_is_read_not_its_first_80_characters(self):
        # English first line, Russian body: the old 80-char cut said "en".
        text = ("Chapter 3. Combat rules overview: how attacks, damage and "
                "conditions work in general.\n" + RU * 8)
        self.assertEqual(detect_book_language([chunk(text)]), "ru")


class SamplingTest(unittest.TestCase):
    def test_spreads_over_the_whole_book(self):
        chunks = [chunk(f"t{i}") for i in range(100)]
        texts = sample_book_chunks(chunks, max_chunks=4)
        self.assertEqual(texts, ["t0", "t25", "t50", "t75"])

    def test_prefers_content_pages_but_works_without_them(self):
        chunks = [chunk("legal", "Legal"), chunk("body")]
        self.assertEqual(sample_book_chunks(chunks), ["body"])
        self.assertEqual(sample_book_chunks([chunk("toc", "TOC")]), ["toc"])

    def test_skips_empty_texts(self):
        self.assertEqual(sample_book_chunks([chunk("  "), chunk("x")]), ["x"])


class VoteTest(unittest.TestCase):
    def test_majority_above_the_share_wins(self):
        self.assertEqual(vote_language(["ru", "ru", "ru", "en"]), "ru")

    def test_a_mixed_book_stays_unknown(self):
        self.assertEqual(vote_language(["ru", "en", "ru", "en"]), UNKNOWN_LANG)

    def test_unknown_labels_abstain(self):
        self.assertEqual(vote_language([UNKNOWN_LANG, UNKNOWN_LANG, "uk"]), "uk")
        self.assertEqual(vote_language([]), UNKNOWN_LANG)

    def test_a_failing_detector_is_unknown_never_an_error(self):
        def boom(text):
            raise RuntimeError("model missing")

        self.assertEqual(detect_book_language([chunk("x")], boom), UNKNOWN_LANG)


if __name__ == "__main__":
    unittest.main()
