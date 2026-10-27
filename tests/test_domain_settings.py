"""Domain settings schema and disclaimer (TZ D1.6).

A client builds a domain's settings form from `settings_schema` (JSON
Schema) and shows its licence notice, both from list_domains(). The D&D
schema only offers settings the request really has. No index.
"""

import dataclasses
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk.api import MAX_K, RagEngine, SearchRequest
from basilisk.domain import get_adapter
from toy_domain import TOY


class DndSettingsTest(unittest.TestCase):
    def info(self):
        return next(d for d in RagEngine().list_domains() if d.id == "dnd-5e")

    def test_list_domains_serves_schema_and_disclaimer(self):
        info = self.info()
        self.assertEqual(info.settings_schema["type"], "object")
        self.assertEqual(set(info.disclaimer), {"en", "uk", "ru"})
        self.assertIn("CC-BY-4.0", info.disclaimer["en"])
        json.dumps(info.model_dump())  # JSON-ready, no mapping proxies

    def test_every_setting_is_a_real_request_field(self):
        props = self.info().settings_schema["properties"]
        self.assertTrue(set(props) <= set(SearchRequest.model_fields))
        self.assertEqual(props["k"]["maximum"], MAX_K)
        self.assertFalse(props["content_only"]["default"])

    def test_schema_is_read_only(self):
        with self.assertRaises(TypeError):
            get_adapter("dnd-5e").settings_schema["type"] = "array"


class ValidationTest(unittest.TestCase):
    def test_domains_without_settings(self):
        self.assertEqual(dict(TOY.settings_schema), {})

    def test_bad_schemas_fail_loudly(self):
        for bad in ({"type": "array"}, {"type": "object"},
                    {"type": "object", "properties": {"x": {}}},
                    {"type": "object", "properties": {"x": {"type": "date"}}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                dataclasses.replace(TOY, settings_schema=bad)

    def test_enum_properties_are_fine(self):
        ok = dataclasses.replace(TOY, settings_schema={
            "type": "object", "properties": {"edition": {"enum": ["2014", "2024"]}}})
        self.assertIn("edition", ok.settings_schema["properties"])

    def test_blank_disclaimer_fails(self):
        with self.assertRaises(ValueError):
            dataclasses.replace(TOY, disclaimer={"en": "  "})


if __name__ == "__main__":
    unittest.main()
