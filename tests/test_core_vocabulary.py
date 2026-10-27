"""Guard: no domain vocabulary in core code outside adapters (ADR-0002).

Checks identifiers and string literals of every module under src/basilisk/
except adapters/. Comments and docstrings may cite measurements on a
corpus ("measured on SRD 5.1"); code may not depend on one. If this fails,
the value belongs in a DomainAdapter, not in the pipeline.
"""

import ast
import re
import unittest
from pathlib import Path

CORE = Path(__file__).resolve().parents[1] / "src" / "basilisk"
FORBIDDEN = re.compile(r"dnd|srd|dungeon|fireball|spell|rulebook", re.I)


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(
                    body[0].value, ast.Constant) and isinstance(
                    body[0].value.value, str):
                ids.add(id(body[0].value))
    return ids


def violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = _docstring_nodes(tree)
    found = []
    for node in ast.walk(tree):
        text = None
        if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and id(node) not in docs:
            text = node.value
        elif isinstance(node, ast.Name):
            text = node.id
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.arg)):
            text = getattr(node, "name", None) or getattr(node, "arg", None)
        if text and FORBIDDEN.search(text):
            found.append(f"{path.relative_to(CORE)}:{node.lineno}: {text!r}")
    return found


class CoreVocabularyTest(unittest.TestCase):
    def test_no_domain_vocabulary_outside_adapters(self):
        bad = []
        for path in sorted(CORE.rglob("*.py")):
            if "adapters" in path.relative_to(CORE).parts:
                continue
            bad.extend(violations(path))
        self.assertEqual(bad, [], "domain words in core code — move them "
                                  "into a DomainAdapter:\n" + "\n".join(bad))

    def test_guard_catches_a_planted_literal(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            planted = Path(tmp) / "planted.py"
            planted.write_text('"""Measured on SRD 5.1."""\n'
                               'DEFAULT = "dnd-5e"\n', encoding="utf-8")
            global CORE
            old, CORE = CORE, Path(tmp)
            try:
                self.assertEqual(len(violations(planted)), 1)
            finally:
                CORE = old


if __name__ == "__main__":
    unittest.main()
