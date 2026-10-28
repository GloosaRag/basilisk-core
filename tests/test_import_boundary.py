"""The core imports no backend concern (TZ v2 P01.M01.S01.T02, DEC-01).

Core = the RAG package: no web framework, ORM, queue, database driver,
billing or campaign code, and nothing from basilisk-server. Those live in
the server, which calls the core only through basilisk.api. Static AST scan
of src/basilisk (lazy imports inside functions included); the scanner itself
is tested on a planted import so the guard cannot rot into a no-op.
"""

import ast
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "basilisk"

# Top-level modules the core must never import.
FORBIDDEN_MODULES = frozenset({
    "fastapi", "starlette", "uvicorn", "httpx",           # web / HTTP API
    "sqlalchemy", "alembic", "asyncpg", "psycopg",        # ORM / database
    "psycopg2", "arq", "redis", "celery",                 # queues / brokers
    "stripe", "jwt", "argon2",                            # billing / identity
    "basilisk_server",                                    # the backend
})
# Product concepts of the backend: no core module may be named after them.
FORBIDDEN_NAMES = ("campaign", "character", "subscription", "billing",
                   "ledger", "credit", "user", "workspace")


def forbidden_imports(root: Path) -> list[str]:
    """`file:line module` for every import of a forbidden top-level module
    under `root`. Pure (reads files only)."""
    found: list[tuple[str, int, str]] = []
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            else:
                continue
            for name in names:
                if name.split(".")[0] in FORBIDDEN_MODULES:
                    found.append((str(path.relative_to(root)), node.lineno, name))
    return [f"{file}:{line} {name}" for file, line, name in sorted(found)]


def backend_named_modules(root: Path) -> list[str]:
    """Modules or packages named after a backend product concept. Pure."""
    return sorted(
        str(p.relative_to(root)) for p in root.rglob("*")
        if (p.suffix == ".py" or p.is_dir()) and p.name != "__pycache__"
        and any(word in p.stem.lower() for word in FORBIDDEN_NAMES))


class ImportBoundaryTest(unittest.TestCase):
    def test_the_core_imports_no_backend_module(self):
        self.assertEqual(forbidden_imports(SRC), [])

    def test_no_core_module_is_a_backend_concept(self):
        self.assertEqual(backend_named_modules(SRC), [])

    def test_the_scanner_finds_a_planted_import(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "pkg").mkdir()
            (root / "pkg" / "ok.py").write_text("import json\nimport numpy\n")
            (root / "pkg" / "bad.py").write_text(
                "def f():\n    from sqlalchemy.orm import Session\n"
                "import fastapi.routing\n"
                "from basilisk_server.db import models\n")
            (root / "pkg" / "campaigns.py").write_text("")
            self.assertEqual(forbidden_imports(root), [
                "pkg/bad.py:2 sqlalchemy.orm",
                "pkg/bad.py:3 fastapi.routing",
                "pkg/bad.py:4 basilisk_server.db",
            ])
            self.assertEqual(backend_named_modules(root), ["pkg/campaigns.py"])


if __name__ == "__main__":
    unittest.main()
