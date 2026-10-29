"""DomainAdapter contract and registry (ADR-0002, TZ C2.1/C2.2)."""

import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basilisk.domain import (
    DomainAdapter,
    GroundingPolicy,
    get_adapter,
    list_adapters,
    register,
    registry,
    resolve_adapter,
    unregister,
)
from toy_domain import TOY


def toy_kwargs(**over):
    base = dict(id=TOY.id, title=dict(TOY.title), version=TOY.version,
                query_languages=TOY.query_languages,
                answer_role=TOY.answer_role, answer_style=TOY.answer_style,
                intent_criteria=dict(TOY.intent_criteria),
                page_question=TOY.page_question,
                page_criteria=dict(TOY.page_criteria))
    base.update(over)
    return base


class ContractTest(unittest.TestCase):
    def test_values_are_normalized_and_frozen(self):
        self.assertEqual(TOY.keep_words, frozenset({"not"}))
        self.assertEqual(TOY.blank_markers, ("this page left blank",))
        self.assertIs(TOY.grounding, GroundingPolicy.STANDARD)
        with self.assertRaises(FrozenInstanceError):
            TOY.answer_role = "x"
        with self.assertRaises(TypeError):
            TOY.intent_criteria["factual"] = "x"

    def test_caller_dict_mutation_does_not_leak_in(self):
        crit = dict(TOY.intent_criteria)
        a = DomainAdapter(**toy_kwargs(intent_criteria=crit))
        crit["factual"] = "changed"
        self.assertNotEqual(a.intent_criteria["factual"], "changed")

    def test_intent_labels_are_core_owned(self):
        crit = dict(TOY.intent_criteria)
        del crit["chitchat"]
        crit["smalltalk"] = "x"
        with self.assertRaisesRegex(ValueError, "chitchat.*smalltalk"):
            DomainAdapter(**toy_kwargs(intent_criteria=crit))

    def test_page_labels_are_core_owned(self):
        crit = dict(TOY.page_criteria)
        del crit["Blank"]
        with self.assertRaisesRegex(ValueError, "Blank"):
            DomainAdapter(**toy_kwargs(page_criteria=crit))

    def test_invalid_fields_fail_with_value(self):
        for over, msg in [({"id": "Bad Id"}, "Bad Id"),
                          ({"query_languages": ()}, "query_languages"),
                          ({"query_languages": ("EN",)}, "EN"),
                          ({"answer_role": "  "}, "answer_role"),
                          ({"page_question": ""}, "page_question"),
                          ({"version": ""}, "version"),
                          ({"title": {}}, "title"),
                          ({"grounding": "lax"}, "lax")]:
            with self.subTest(over=over), self.assertRaisesRegex(
                    ValueError, msg):
                DomainAdapter(**toy_kwargs(**over))

    def test_edition_is_optional_and_never_guessed(self):
        self.assertIsNone(TOY.edition)
        self.assertIsNone(DomainAdapter(**toy_kwargs()).edition)

    def test_repr_is_short(self):
        self.assertEqual(repr(TOY),
                         "DomainAdapter(id='toy-docs', version='1')")


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(unregister, TOY.id)

    def test_register_and_get(self):
        register(TOY)
        self.assertIs(get_adapter("toy-docs"), TOY)
        self.assertIn(TOY, list_adapters())

    def test_unknown_id_lists_known_ones(self):
        register(TOY)
        with self.assertRaisesRegex(ValueError, r"'nope'.*toy-docs"):
            get_adapter("nope")

    def test_same_id_other_adapter_conflicts(self):
        register(TOY)
        register(TOY)  # idempotent for the same object
        other = DomainAdapter(**toy_kwargs(version="2"))
        with self.assertRaisesRegex(ValueError, "already registered"):
            register(other)
        register(other, replace=True)
        self.assertIs(get_adapter("toy-docs"), other)

    def test_rejects_non_adapter(self):
        with self.assertRaises(TypeError):
            register({"id": "x"})


class ResolveTest(unittest.TestCase):
    def test_explicit_id_wins(self):
        self.assertEqual(resolve_adapter("dnd-5e").id, "dnd-5e")

    def test_none_uses_the_only_domain(self):
        self.assertEqual([a.id for a in list_adapters()], ["dnd-5e"])
        self.assertEqual(resolve_adapter(None).id, "dnd-5e")

    def test_none_with_several_domains_fails_loudly(self):
        register(TOY)
        self.addCleanup(unregister, TOY.id)
        with self.assertRaisesRegex(ValueError, "dnd-5e.*toy-docs"):
            resolve_adapter(None)


class FakeEntryPoint:
    def __init__(self, name, obj):
        self.name, self._obj = name, obj

    def load(self):
        if isinstance(self._obj, Exception):
            raise self._obj
        return self._obj


class DiscoveryTest(unittest.TestCase):
    def test_entry_points_instance_factory_and_broken_plugin(self):
        factory_made = DomainAdapter(**toy_kwargs(id="toy-factory"))
        eps = [FakeEntryPoint("toy", TOY),
               FakeEntryPoint("factory", lambda: factory_made),
               FakeEntryPoint("broken", ImportError("missing dep"))]
        self.addCleanup(unregister, "toy-docs")
        self.addCleanup(unregister, "toy-factory")
        with patch.object(registry, "_discovered", False), \
                patch.object(registry, "entry_points",
                             lambda group: eps if group == "basilisk.adapters"
                             else []), \
                self.assertLogs("basilisk.domain.registry", "WARNING") as logs:
            ids = [a.id for a in list_adapters()]
        self.assertIn("toy-docs", ids)
        self.assertIn("toy-factory", ids)
        self.assertTrue(any("broken" in m and "ImportError" in m
                            for m in logs.output))


if __name__ == "__main__":
    unittest.main()
