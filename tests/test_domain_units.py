"""Domain units (Master TZ v2 P02.M01.S02.T02): spells, monsters, items and
sections are recognised on a page's blocks, and every chunk of a unit
carries its heading and kind as metadata — `section_path` and
`unit_type` — while the chunk text stays exactly as before (breadcrumbs in
the text were killed: ARCHITECTURE.md §4).
"""

from __future__ import annotations

import unittest

import pymupdf

from basilisk.adapters.dnd5e import ADAPTER as DND5E
from basilisk.domain import UnitPattern
from basilisk.ingest import UnitState, block_units, ingest_document

PATTERNS = DND5E.unit_patterns
LINES = DND5E.unit_lines


def label(texts: list[str], state: UnitState | None = None
          ) -> tuple[list[tuple[list[str], str | None]], UnitState]:
    return block_units(texts, PATTERNS, LINES, DND5E.text_profile,
                       state or UnitState())


class BlockUnitsTest(unittest.TestCase):
    def test_a_spell_owns_its_lines_until_the_next_spell(self):
        labels, _ = label([
            "Spell Descriptions",
            "Daylight 3rd-level evocation",
            "Casting Time: 1 action Range: 60 feet Components: V, S Duration: 1 hour",
            "A 60-foot-radius sphere of light spreads out from a point.",
            "Death Ward 4th-level abjuration",
            "Casting Time: 1 action Range: Touch",
        ])
        self.assertEqual(labels, [
            (["Spell Descriptions"], None),
            (["Spell Descriptions", "Daylight"], "spell"),
            (["Spell Descriptions", "Daylight"], "spell"),
            (["Spell Descriptions", "Daylight"], "spell"),
            (["Spell Descriptions", "Death Ward"], "spell"),
            (["Spell Descriptions", "Death Ward"], "spell"),
        ])

    def test_a_monster_is_named_by_the_block_before_its_type_line(self):
        labels, _ = label([
            "Monsters (A)",
            "Aboleth",
            "Large aberration, lawful evil",
            "Armor Class 17 (natural armor)",
            "Hit Points 135 (18d10 + 36)",
            "STR DEX CON INT WIS CHA",
            "Senses darkvision 120 ft., passive Perception 20",
            "Actions",
            "Multiattack. The aboleth makes three tentacle attacks.",
        ])
        self.assertEqual(labels[0], (["Monsters (A)"], None))
        aboleth = (["Monsters (A)", "Aboleth"], "monster")
        self.assertEqual(labels[1:], [aboleth] * 8)  # the name line too

    def test_a_magic_item_and_its_rarity(self):
        labels, _ = label([
            "Amulet of Health Wondrous item, rare (requires attunement)",
            "Your Constitution score is 19 while you wear this amulet.",
        ])
        self.assertEqual(labels, [(["Amulet of Health"], "item")] * 2)

    def test_a_section_heading_ends_a_unit(self):
        labels, _ = label([
            "Daylight 3rd-level evocation",
            "Casting Time: 1 action",
            "Traps",
            "A trap can be either mechanical or magical in nature.",
        ])
        self.assertEqual(labels[2:], [(["Traps"], None)] * 2)

    def test_a_unit_carries_over_to_the_next_page(self):
        _, state = label(["Spells", "Fireball 3rd-level evocation"])
        labels, _ = label(["A bright streak flashes from your finger."], state)
        self.assertEqual(labels, [(["Spells", "Fireball"], "spell")])

    def test_text_without_units_or_headings_has_no_path(self):
        labels, _ = label(["Plain body text that ends with a period."])
        self.assertEqual(labels, [([], None)])

    def test_a_pattern_needs_a_title(self):
        with self.assertRaisesRegex(ValueError, "title"):
            UnitPattern(kind="spell", head=r"\d+th-level \w+")


class ChunkMetadataTest(unittest.TestCase):
    """A real PDF: blocks are separate text boxes, as in SRD."""

    def pdf(self) -> bytes:
        doc = pymupdf.open()
        page = doc.new_page()
        y = 60
        long_body = ("A bright streak flashes from your pointing finger to a "
                     "point you choose within range and then blossoms with a "
                     "low roar into an explosion of flame. ") * 12
        for text in ("Spell Descriptions", "Fireball 3rd-level evocation",
                     "Casting Time: 1 action Range: 150 feet", long_body):
            rect = pymupdf.Rect(50, y, 550, y + (330 if text is long_body else 20))
            page.insert_textbox(rect, text, fontsize=8)
            y = rect.y1 + 12
        return doc.tobytes()

    def test_every_chunk_of_a_long_spell_keeps_its_heading(self):
        result = ingest_document(self.pdf(), domain="dnd-5e", doc_id="spells")
        spell = [c for c in result.chunks if c.get("unit_type") == "spell"]
        self.assertGreaterEqual(len(spell), 2)  # split, metadata inherited
        for c in spell:
            self.assertEqual(c["section_path"], ["Spell Descriptions", "Fireball"])
        # The text is untouched: no breadcrumb is written into it.
        self.assertFalse(any(c["text"].startswith("Spell Descriptions >")
                             for c in result.chunks))


if __name__ == "__main__":
    unittest.main()
