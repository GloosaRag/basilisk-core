"""Privacy-safe shadow evaluation (P03.M04.S01.T04).

Shadow work is offline: it never changes an answer, a grant or Canon. The
caller supplies already consented/anonymized samples and an evaluator; this
module enforces the consent and anonymization boundary, a separate sample
budget, bounded retention, private artifact permissions, a manual triage
queue that never writes into the golden corpus, and source-deletion cleanup.

It deliberately has no import of `RagEngine.ask`/`generate`: there is no
code path from here to a user-visible answer.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_RUN_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_EMAIL = re.compile(r"\S+@\S+")
_LONG_DIGITS = re.compile(r"\d{9,}")


@dataclass(frozen=True)
class ShadowPolicy:
    """Budgets and retention for one store. Positive values only."""

    max_samples: int = 200
    max_query_chars: int = 2000
    retention_days: int = 7
    max_bytes: int = 5_000_000

    def __post_init__(self) -> None:
        for name in ("max_samples", "max_query_chars", "retention_days",
                     "max_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class ShadowSample:
    """One explicitly allowed sample. The caller owns consent and de-identification."""

    sample_id: str
    query: str
    source_ids: tuple[str, ...]
    consent: bool

    def validate(self, policy: ShadowPolicy) -> None:
        if not self.consent:
            raise ValueError(f"sample {self.sample_id!r} has no consent")
        if not _RUN_ID.match(self.sample_id):
            raise ValueError("sample_id must be a short safe identifier")
        if not self.query.strip() or len(self.query) > policy.max_query_chars:
            raise ValueError(f"sample {self.sample_id!r} query is empty or too long")
        if _EMAIL.search(self.query) or _LONG_DIGITS.search(self.query):
            raise ValueError(
                f"sample {self.sample_id!r} still contains an e-mail/phone/ID; "
                "anonymize it before shadow evaluation")
        if not 1 <= len(self.source_ids) <= 64:
            raise ValueError(f"sample {self.sample_id!r} needs 1..64 source ids")
        if not all(isinstance(source, str) and 0 < len(source) <= 128
                   for source in self.source_ids):
            raise ValueError(f"sample {self.sample_id!r} has an invalid source id")


def _failed(checks: object) -> bool:
    """A check mapping fails when empty, errored, or any aggregate is False."""
    if not isinstance(checks, dict) or not checks:
        return True
    if checks.get("error") is True:
        return True
    return any(value is False for value in checks.values())


@dataclass(frozen=True)
class ShadowRun:
    run_id: str
    results: tuple[dict[str, Any], ...]
    failures: tuple[dict[str, Any], ...]
    triage: Path | None


def query_digest(query: str) -> str:
    """Stable identifier of an anonymized query; raw text is not persisted.

    Unsalted SHA-256 is guessable for short/low-entropy queries; a caller
    that needs dictionary resistance should hash with a deployment secret
    before passing the sample.
    """
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def safe_checks(checks: object) -> dict[str, Any]:
    """Persist aggregate scalars only; redact raw answers/passages. Pure.

    The evaluator is trusted to return checks, not user text. Long or
    PII-looking strings are redacted so the privacy invariant does not rest
    on the evaluator's convention.
    """
    if not isinstance(checks, dict):
        return {"error": "untyped checks"}
    out: dict[str, Any] = {}
    for key, value in checks.items():
        if not isinstance(key, str) or not key or len(key) > 80:
            continue
        if isinstance(value, (bool, int, float)):
            out[key] = value
        else:
            out[key] = "<redacted>"
    return out


class ShadowStore:
    """Private artifact root outside the repository.

    Files are created 0600, directories 0700. Nothing here reads or writes
    the golden corpus.
    """

    def __init__(self, root: Path, policy: ShadowPolicy | None = None,
                 *, repo_root: Path | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        forbidden = (repo_root or REPO_ROOT).expanduser().resolve()
        if self.root.is_relative_to(forbidden):
            raise ValueError("shadow artifacts must live outside the repository")
        self.policy = policy or ShadowPolicy()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)

    def _run_dir(self, run_id: str) -> Path:
        if run_id in (".", "..") or not _RUN_ID.match(run_id):
            raise ValueError("run_id must be a short safe identifier")
        return self.root / run_id

    def evaluate(
        self,
        samples: Iterable[ShadowSample],
        evaluator: Callable[[ShadowSample], object],
        *,
        run_id: str,
        now: datetime | None = None,
    ) -> ShadowRun:
        """Run the injected evaluator offline and persist private results.

        The evaluator is the only thing that does work; there is no call to
        a user-facing answer path, and failures go to manual triage.
        """
        self._run_dir(run_id)
        rows = list(samples)
        if len(rows) > self.policy.max_samples:
            raise ValueError(
                f"shadow sample budget exceeded: {len(rows)} > "
                f"{self.policy.max_samples}")
        for sample in rows:
            sample.validate(self.policy)
        results: list[dict[str, Any]] = []
        for sample in rows:
            try:
                checks = safe_checks(evaluator(sample))
            except Exception:  # one sample never stops the shadow run
                checks = {"error": True}
            results.append({
                "id": sample.sample_id,
                "query_sha256": query_digest(sample.query),
                "query_chars": len(sample.query),
                "source_ids": list(sample.source_ids),
                "checks": checks,
            })
        failures = tuple(row for row in results if _failed(row["checks"]))
        self.prune(now=now)
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(mode=0o700)
        try:
            metadata: dict[str, Any] = {
                "run_id": run_id,
                "created_at": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
                "samples": len(results),
                "failures": len(failures),
                "sources": sorted({source for row in results
                                   for source in row["source_ids"]}),
                "query_hashes_only": True,
            }
            self._write_json(run_dir / "run.json", metadata)
            self._write_jsonl(run_dir / "results.jsonl", results)
            triage = self._write_triage(run_dir, failures) if failures else None
            self.prune(now=now, keep=run_dir)
            if self._size() > self.policy.max_bytes:
                raise ValueError("shadow run exceeds max_bytes on its own")
        except Exception:
            shutil.rmtree(run_dir, ignore_errors=True)
            raise
        return ShadowRun(run_id, tuple(results), failures, triage)

    def delete_source(self, source_id: str) -> int:
        """Delete every run that references a removed source; return runs removed.

        Conservative: a multi-source run is removed whole. This is the
        privacy-safe side of a source deletion.
        """
        removed = 0
        for run_dir in self.root.iterdir():
            if not run_dir.is_dir():
                continue
            try:
                metadata = json.loads(
                    (run_dir / "run.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                metadata = None
            if not isinstance(metadata, dict):
                if self._results_reference(run_dir, source_id):
                    shutil.rmtree(run_dir)
                    removed += 1
                    continue
                raise ValueError(
                    f"shadow run {run_dir.name!r} has unreadable metadata; "
                    "refusing to report a clean source deletion") from None
            if source_id in metadata.get("sources", []):
                shutil.rmtree(run_dir)
                removed += 1
        return removed

    @staticmethod
    def _results_reference(run_dir: Path, source_id: str) -> bool:
        try:
            with (run_dir / "results.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if (isinstance(row, dict)
                            and source_id in row.get("source_ids", [])):
                        return True
            return False
        except (OSError, ValueError):
            return False

    def prune(self, *, now: datetime | None = None,
              keep: Path | None = None) -> int:
        """Drop runs older than retention, then the oldest over max_bytes."""
        moment = now or datetime.now(UTC)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        cutoff = moment - timedelta(days=self.policy.retention_days)
        runs = [path for path in self.root.iterdir() if path.is_dir()]
        removed = 0
        for run_dir in runs:
            if run_dir == keep:
                continue
            created = self._created_at(run_dir)
            if created is not None and created < cutoff:
                shutil.rmtree(run_dir)
                removed += 1
        total = self._size()
        if total <= self.policy.max_bytes:
            return removed
        dated = sorted(
            (created, path)
            for path in self.root.iterdir() if path.is_dir() and path != keep
            for created in [self._created_at(path)]
            if created is not None)
        for _, run_dir in dated:
            if total <= self.policy.max_bytes:
                break
            total -= self._dir_size(run_dir)
            shutil.rmtree(run_dir)
            removed += 1
        return removed

    def _created_at(self, run_dir: Path) -> datetime | None:
        try:
            raw = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            parsed = datetime.fromisoformat(raw["created_at"])
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
        except (OSError, ValueError, KeyError, TypeError):
            try:
                return datetime.fromtimestamp(run_dir.stat().st_mtime, UTC)
            except OSError:
                return None

    def _size(self) -> int:
        return self._dir_size(self.root)

    @staticmethod
    def _dir_size(root: Path) -> int:
        return sum(path.stat().st_size for path in root.rglob("*")
                   if path.is_file())

    def _write_triage(self, run_dir: Path,
                      failures: Iterable[dict[str, Any]]) -> Path:
        path = run_dir / "triage.jsonl"
        self._write_jsonl(path, ({"status": "pending", **row} for row in failures))
        return path

    @staticmethod
    def _write_json(path: Path, data: dict[str, Any]) -> None:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
        path.chmod(0o600)

    @staticmethod
    def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        path.chmod(0o600)
