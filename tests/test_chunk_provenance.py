"""Chunk provenance regression guards (TZ P02.M01.S01.T01).

Old JSONL chunks (schema 1 and 2) must keep loading, and provenance ids
must separate tenants and document versions. Pure functions only: no PDF,
no models, no network.
"""

import unittest

from basilisk import api, index, ingest

BODY = ("Grappling. When you want to grab a creature or wrestle with it, you "
        "can use the Attack action to make a special melee attack. ") * 5
BLOCKS = [ingest.PageBlock(BODY, (50, 60, 550, 200))]

SHA = "a" * 64
KW = dict(page_index=0, label="1", chunk_size=800, chunk_overlap=120)


class OldChunkSchemasTest(unittest.TestCase):
    def test_schema_1_chunk_still_validates_and_indexes(self):
        old = {"text": BODY, "system": "dnd-5e", "sourcebook": "book",
               "page": 3, "page_type": "Content"}

        index._validate_chunk(old, "book", 0)  # no KeyError

        self.assertEqual(index._chunk_doc_id(old, 7), "book-p3-7")
        meta = index._row_metadata(old, "en")
        self.assertEqual((meta["lang"], meta["language"]), ("en", "en"))
        self.assertEqual(meta["acl_scope"], "library")
        self.assertNotIn("section_path", meta)

    def test_schema_2_chunk_still_validates(self):
        old2 = {"text": BODY, "system": "dnd-5e", "sourcebook": "book",
                "page": 3, "page_type": "Content",
                "chunk_id": "book-p0-deadbeef", "doc_id": "book",
                "doc_sha256": SHA, "page_index": 0, "page_label": "1",
                "char_start": 0, "char_end": len(BODY),
                "bbox": [[50, 60, 550, 200]]}

        index._validate_chunk(old2, "book", 0)  # no KeyError

        self.assertEqual(index._chunk_doc_id(old2, 0), "book-p0-deadbeef")
        self.assertEqual(index._row_metadata(old2, "en")["doc_sha256"], SHA)


class TenantSeparationTest(unittest.TestCase):
    def test_same_bytes_in_two_notebooks_get_different_doc_ids(self):
        a = api._doc_id("nb-a", SHA)
        b = api._doc_id("nb-b", SHA)

        self.assertNotEqual(a, b)
        self.assertEqual(a, api._doc_id("nb-a", SHA))  # deterministic

    def test_same_text_in_two_notebooks_gets_disjoint_chunk_ids(self):
        id_a = api._doc_id("nb-a", SHA)
        id_b = api._doc_id("nb-b", SHA)

        chunks_a = ingest.page_chunks(BODY, BLOCKS, doc_id=id_a,
                                      doc_sha256=SHA, **KW)
        chunks_b = ingest.page_chunks(BODY, BLOCKS, doc_id=id_b,
                                      doc_sha256=SHA, **KW)

        ids_a = {c["chunk_id"] for c in chunks_a}
        ids_b = {c["chunk_id"] for c in chunks_b}
        self.assertTrue(ids_a and ids_b)
        self.assertFalse(ids_a & ids_b)


class VersionSeparationTest(unittest.TestCase):
    def test_new_doc_sha_changes_chunk_ids(self):
        doc_id = api._doc_id("nb-a", SHA)

        old = ingest.page_chunks(BODY, BLOCKS, doc_id=doc_id,
                                 doc_sha256=SHA, **KW)
        new = ingest.page_chunks(BODY, BLOCKS, doc_id=doc_id,
                                 doc_sha256="b" * 64, **KW)

        self.assertEqual([(c["page_index"], c["char_start"], c["text"])
                          for c in old],
                         [(c["page_index"], c["char_start"], c["text"])
                          for c in new])
        self.assertFalse({c["chunk_id"] for c in old}
                         & {c["chunk_id"] for c in new})


class MakeChunkIdContractTest(unittest.TestCase):
    def test_id_shape_and_determinism(self):
        first = ingest.make_chunk_id("book", SHA, 4, 12, BODY)
        again = ingest.make_chunk_id("book", SHA, 4, 12, BODY)

        self.assertTrue(first.startswith("book-p4-"), first)
        self.assertEqual(first, again)

    def test_different_page_or_offset_changes_the_id(self):
        base = ingest.make_chunk_id("book", SHA, 4, 12, BODY)

        self.assertNotEqual(base, ingest.make_chunk_id("book", SHA, 5, 12, BODY))
        self.assertNotEqual(base, ingest.make_chunk_id("book", SHA, 4, 13, BODY))


if __name__ == "__main__":
    unittest.main()
