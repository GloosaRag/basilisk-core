"""Which domain a call uses (ADR-0002 §5) — never a silent guess.

ONLY_DOMAIN (no domain named) -> RAGOUT_DOMAIN, else the only registered
adapter, else an error; None -> every domain. All LLM/Jev calls are fakes.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_domain import TOY

from ragout import llm, pipeline, settings
from ragout.domain import (ONLY_DOMAIN, domain_filter, register,
                           resolve_adapter, unregister)
from ragout.retrieve import cli_domain
from ragout.settings import Settings


class RecordingProvider(llm.LLMProvider):
    def __init__(self):
        self.system_prompt = None

    def complete(self, system_prompt, user_prompt):
        self.system_prompt = system_prompt
        return "ok"


def run(opts_system, provider):
    seen = {}

    def fake_fanout(query, **kw):
        seen["system"] = kw["system"]
        return [{"id": "a", "text": "t", "metadata": {}}]

    opts = pipeline.QueryOptions(system=opts_system, use_intent=False,
                                 fanout_fn=fake_fanout,
                                 query_lang_detect_fn=lambda q: None)
    pipeline.run_query("q", provider, opts)
    return seen["system"]


class DomainFilterTest(unittest.TestCase):
    def test_only_domain_resolves_to_sole_adapter(self):
        self.assertEqual(domain_filter(ONLY_DOMAIN), "dnd-5e")

    def test_none_means_all_and_ids_pass_through(self):
        self.assertIsNone(domain_filter(None))
        self.assertEqual(domain_filter("toy-docs"), "toy-docs")

    def test_ragout_domain_setting_wins_over_sole_adapter(self):
        register(TOY)
        self.addCleanup(unregister, TOY.id)
        cfg = Settings(data_dir=Path("/tmp/x"), default_domain="toy-docs")
        with settings.override(cfg):
            self.assertEqual(domain_filter(ONLY_DOMAIN), "toy-docs")

    def test_two_domains_and_no_choice_fails(self):
        register(TOY)
        self.addCleanup(unregister, TOY.id)
        with self.assertRaisesRegex(ValueError, "dnd-5e.*toy-docs"):
            domain_filter(ONLY_DOMAIN)

    def test_from_env_reads_ragout_domain(self):
        s = Settings.from_env(env={"RAGOUT_DOMAIN": " toy-docs "},
                              cwd=Path("/tmp"))
        self.assertEqual(s.default_domain, "toy-docs")


class PipelineDomainTest(unittest.TestCase):
    def test_default_is_the_single_domain(self):
        p = RecordingProvider()
        self.assertEqual(run(ONLY_DOMAIN, p), "dnd-5e")
        self.assertIn("Dungeon Master", p.system_prompt)

    def test_explicit_domain_drives_filter_and_prompt(self):
        register(TOY)
        self.addCleanup(unregister, TOY.id)
        p = RecordingProvider()
        self.assertEqual(run("toy-docs", p), "toy-docs")
        self.assertTrue(p.system_prompt.startswith(TOY.answer_role))
        self.assertNotIn("Dungeon", p.system_prompt)

    def test_ambiguous_default_fails_before_search(self):
        register(TOY)
        self.addCleanup(unregister, TOY.id)
        with self.assertRaises(ValueError):
            run(ONLY_DOMAIN, RecordingProvider())


class CliDomainTest(unittest.TestCase):
    def test_values(self):
        self.assertIs(cli_domain(None), ONLY_DOMAIN)
        self.assertIsNone(cli_domain("ALL"))
        self.assertEqual(cli_domain(" dnd-5e "), "dnd-5e")
        with self.assertRaisesRegex(ValueError, "unknown domain 'nope'"):
            cli_domain("nope")

    def test_resolve_unknown_lists_known(self):
        with self.assertRaisesRegex(ValueError, "dnd-5e"):
            resolve_adapter("nope")


if __name__ == "__main__":
    unittest.main()
