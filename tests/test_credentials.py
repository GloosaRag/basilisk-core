"""Per-request keys (BYOK): no os.environ, no leaks, no cross-talk.

Guards audit CORE-01: providers and the Jev client must use the key they
were given, so concurrent requests with different users' keys never mix.
All network clients are faked — no real API is ever called here.
"""

import os
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from basilisk import decide, llm, pipeline
from basilisk.credentials import Credentials, require_key

# Obviously fake, low-entropy value: must not look like a real key to
# secret scanners (gitleaks) while still being checked for leaks.
SECRET = "fake-key-for-tests"


class CredentialsTest(unittest.TestCase):
    def test_repr_and_str_never_show_keys(self):
        c = Credentials(gemini=SECRET, typesafe=SECRET)
        for text in (repr(c), str(c), f"{c}"):
            self.assertNotIn(SECRET, text)
        self.assertIn("gemini=set", repr(c))
        self.assertIn("groq=missing", repr(c))

    def test_blank_keys_count_as_missing(self):
        c = Credentials(gemini="   ", groq="")
        self.assertEqual(c.present(),
                         {"gemini": False, "groq": False, "anthropic": False,
                          "openai": False, "typesafe": False})

    def test_from_env_reads_only_given_mapping(self):
        c = Credentials.from_env({"GROQ_API_KEY": " g "})
        self.assertEqual((c.gemini, c.groq, c.typesafe), (None, "g", None))

    def test_require_key_names_variable_not_value(self):
        with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
            require_key(None, "gemini")
        self.assertEqual(require_key(SECRET, "gemini"), SECRET)


def _fake_genai(seen):
    """google.genai stand-in recording the api_key each Client gets."""
    class Client:
        def __init__(self, api_key, http_options=None):
            seen.append(api_key)
            self.models = types.SimpleNamespace(
                generate_content=lambda **kw: types.SimpleNamespace(
                    text=f"answer-for-{api_key}"))

    genai = types.SimpleNamespace(
        Client=Client,
        types=types.SimpleNamespace(
            GenerateContentConfig=lambda **kw: kw,
            HttpOptions=lambda **kw: kw))
    google = types.ModuleType("google")
    google.genai = genai
    return {"google": google, "google.genai": genai}


class ProviderKeyTest(unittest.TestCase):
    def test_provider_uses_its_own_key_not_environ(self):
        seen = []
        with patch.dict(sys.modules, _fake_genai(seen)), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "env-key"}):
            out = llm.GeminiProvider(api_key="user-a").complete("s", "u")
        self.assertEqual(seen, ["user-a"])
        self.assertEqual(out, "answer-for-user-a")

    def test_missing_key_fails_before_any_client(self):
        seen = []
        with patch.dict(sys.modules, _fake_genai(seen)), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "env-key"}):
            with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
                llm.GeminiProvider().complete("s", "u")
        self.assertEqual(seen, [])

    def test_concurrent_requests_keep_their_keys(self):
        seen, results = [], {}
        users = [f"user-{i}" for i in range(16)]

        def run(user):
            results[user] = llm.make_provider(
                "gemini", Credentials(gemini=user)).complete("s", "u")

        with patch.dict(sys.modules, _fake_genai(seen)):
            threads = [threading.Thread(target=run, args=(u,)) for u in users]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(results, {u: f"answer-for-{u}" for u in users})

    def test_make_provider_unknown_name(self):
        with self.assertRaisesRegex(ValueError, "nope"):
            llm.make_provider("nope", Credentials())

    def test_provider_repr_hides_key(self):
        self.assertNotIn(SECRET, repr(llm.GroqProvider(api_key=SECRET)))


class JevKeyTest(unittest.TestCase):
    def test_client_gets_passed_key(self):
        made = []
        fake = types.ModuleType("typesafe_sdk")
        fake.TypeSafeClient = lambda api_key, timeout: made.append(api_key)
        with patch.dict(sys.modules, {"typesafe_sdk": fake}), \
                patch.dict(os.environ, {"TYPESAFE_API_KEY": "env-key"}):
            decide._client("user-key")
            with self.assertRaisesRegex(RuntimeError, "TYPESAFE_API_KEY"):
                decide._client(None)
        self.assertEqual(made, ["user-key"])

    def test_pipeline_threads_typesafe_key_to_intent_and_gate(self):
        seen = {}

        def fake_detect(query, *, api_key=None, adapter=None):
            seen["intent"] = api_key
            return {"intent": "default", "confidence": 0.9}

        def fake_gate(query, hits, *, api_key=None):
            seen["gate"] = api_key
            return [{"hit": h, "route": "include"} for h in hits]

        opts = pipeline.QueryOptions(
            credentials=Credentials(typesafe="jev-user"), use_gate=True,
            fanout_fn=lambda q, **kw: [{"id": "a", "text": "t"}],
            query_lang_detect_fn=lambda q: None)
        with patch.object(decide, "detect_intent", fake_detect), \
                patch.object(decide, "gate", fake_gate):
            pipeline.retrieve("q", opts)
        self.assertEqual(seen, {"intent": "jev-user", "gate": "jev-user"})


if __name__ == "__main__":
    unittest.main()
