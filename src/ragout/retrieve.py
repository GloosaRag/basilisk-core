"""Step 4 — Retrieve WITHOUT LLM: query -> top-k chunks.

search(): same encoder as the index -> PersistentClient ->
filtered get + exact numpy cosine -> [{"text","metadata","score","page"}].
hybrid_search(): vector top-50 + BM25 top-50 fused by RRF (--hybrid flag).
per_book_search(): top-k from EACH sourcebook, round-robin (--per-book flag).
fanout_search(): query translated per book-language, equal-split fan-out
(width-invariant: sum(per_lang_k) == k), round-robin merge. Translation is
RETRIEVAL-only: the Jev gate and the answer prompt always get the raw query.
Run: python -m ragout.retrieve "how does grapple work?" --k 5 [--hybrid]

Status: 5/5 golden_qa queries in top-5 via hybrid (grapple/death/rest #0-1,
fireball #3, plate #2). If it regresses — tune chunk_size/k, not the LLM.
"""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .index import COLLECTION_NAME, UNKNOWN_LANG
from .domain import (ONLY_DOMAIN, DomainRef, domain_filter,
                     list_adapters, resolve_adapter)
from ._cache import KeyedCache
from .settings import get_settings
from .translate import Translator, create_translator

log = logging.getLogger(__name__)

# (system, sourcebooks, content_only, manifest mtime) -> (BM25Okapi, pool
# chunks, pool ids). Tokenizing docs costs ~1s and must not repeat on every
# query; a rebuild changes the manifest mtime, so the key refreshes. Bounded:
# every distinct book filter is an entry holding its own chunk pool.
_BM25_CACHE: KeyedCache[tuple, tuple] = KeyedCache(maxsize=32)
# (system, manifest mtime) -> distinct sourcebooks. Same invalidation signal
# as _BM25_CACHE: a rebuild changes the manifest's mtime, so stale lists
# refresh automatically instead of persisting for the process lifetime.
_SOURCEBOOKS_CACHE: KeyedCache[tuple, list] = KeyedCache(maxsize=32)
# lang -> stopwordsiso set, lazy (keeps import light until first query).
_STOP_SETS: KeyedCache[str, set] = KeyedCache()
# One Chroma get() page: bounded fetches instead of a single unbounded call.
# Exact ranking over pages stays deterministic; growth never OOMs one call.
_SEARCH_PAGE_SIZE = 5_000


@dataclass(frozen=True)
class Filter:
    """Everything that narrows retrieval, forwarded as one unit (TZ C6.3).

    Fan-out and per-book searches call an inner search several times;
    passing the flags one by one let a branch drop one of them (the
    single-book per_book_search path lost content_only). Inner calls
    forward `**flt.kwargs()` instead, so every mode applies the same
    filter. `sourcebooks` None = every book, [] = none (honest empty).
    """

    system: str | None
    sourcebooks: list[str] | None = None
    content_only: bool = False

    def narrow(self, books: list[str]) -> Filter:
        """The same filter limited to `books`. Pure."""
        return replace(self, sourcebooks=list(books))

    def kwargs(self) -> dict:
        """Keyword arguments of search() / hybrid_search(). Pure."""
        return {"system": self.system, "sourcebooks": self.sourcebooks,
                "content_only": self.content_only}


def _validate_k(k: int) -> None:
    """Boundary guard: retrieval needs at least one slot. Pure."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")


def _validate_depth(depth: int) -> None:
    """Boundary guard: fusion depth needs at least one candidate. Pure."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")


def _keep_words(system: str | None) -> frozenset[str]:
    """Stopword exemptions from the domain adapter; system=None ("all")
    -> union over every registered domain."""
    if system is not None:
        return resolve_adapter(system).keep_words
    return frozenset().union(*(a.keep_words for a in list_adapters()))


def _content_words(query: str, keep_words: frozenset[str] = frozenset()) -> str:
    """Strip stopwords for RETRIEVAL paths only (vector encode + BM25).

    Never applied to the Jev gate, the answer prompt, or language ID inputs:
    judges and generators need the raw query (a blind list would also eat
    meaningful prepositions — 'під водою' -> 'водою'). Unknown language or
    empty result -> raw query (fail-safe: search something, not nothing).
    """
    try:
        from fast_langdetect import detect_language
        import stopwordsiso as stopwords

        lang = detect_language(query).lower()
        if lang not in ("uk", "en", "ru"):
            return query
        stops = _STOP_SETS.get_or_create(
            lang, lambda: stopwords.stopwords(lang))
    except Exception:
        return query
    kept = [w for w in query.split()
            if w.lower() not in stops or w.lower() in keep_words]
    return " ".join(kept) if kept else query


def search(query: str, k: int = 5, system: DomainRef = ONLY_DOMAIN,
           sourcebooks: list[str] | None = None,
           content_only: bool = False) -> list[dict]:
    """Find top-k chunks.

    Returns:
        List of {"text", "metadata", "score", "page"}
    """
    system = domain_filter(system)  # ONLY_DOMAIN -> id
    _validate_k(k)
    import chromadb

    # Same encoder as build_index() via the shared switch in .index:
    # query must land in the same vector space, otherwise cosine is garbage.
    from .index import load_encoder

    _, encode_queries = load_encoder()
    q_emb = encode_queries([_content_words(query, _keep_words(system))])
    client = chromadb.PersistentClient(path=str(get_settings().chroma_dir))
    # get_collection (not get_or_create): searching a missing index must fail
    # loudly and tell you to run Step 3, not silently create an empty one.
    collection = client.get_collection(COLLECTION_NAME)
    # Filters combine with $and; each alone keeps the old single-clause shape.
    # Explicit `is not None`: empty list means "match nothing" (honest empty),
    # never "no filter" — unknown book names must fail visibly, not silently.
    clauses = []
    if system is not None:
        clauses.append({"system": system})
    if sourcebooks is not None:
        clauses.append({"sourcebook": {"$in": list(sourcebooks)}})
    # Opt-in only (default OFF): measured mixed (junk->0 everywhere, but list
    # recall 6/9->4/9 — TOC/index chunks carry race names). Revisit when list
    # recall is fixed by other means (per-book depth, query understanding).
    if content_only:
        clauses.append({"page_type": "Content"})
    where = {"$and": clauses} if len(clauses) > 1 else (clauses[0] if clauses else None)
    # Deterministic serving: exact numpy cosine over the filtered vectors.
    # HNSW traversal proved entry-sensitive (adjacent query vectors stranded
    # in wrong clusters on three measured occasions); at our scale exact
    # search costs milliseconds. Revisit ANN when the corpus grows 10-50x.
    # Chroma stays as store + metadata filter + persistence, not as ranker.
    # Bounded pages instead of one giant get(): at 5k vectors a single
    # fetch is fine, but the corpus grows — one unbounded call is an OOM
    # cliff. Exact ranking over pages stays deterministic.
    ids_all: list = []
    emb_all: list = []
    meta_all: list = []
    doc_all: list = []
    offset = 0
    while True:
        got = collection.get(where=where, limit=_SEARCH_PAGE_SIZE, offset=offset,
                             include=["embeddings", "metadatas", "documents"])
        if not got["ids"]:
            break
        ids_all.extend(got["ids"])
        emb_all.extend(got["embeddings"])
        meta_all.extend(got["metadatas"])
        doc_all.extend(got["documents"])
        offset += len(got["ids"])
        if len(got["ids"]) < _SEARCH_PAGE_SIZE:
            break
    if not ids_all:
        return []
    sims = (np.asarray(emb_all, dtype=np.float32)
            @ np.asarray(q_emb, dtype=np.float32).reshape(-1))
    order = np.argsort(-sims, kind="stable")[:k]
    # Score = cosine similarity (unit vectors), same 0..1 scale as before.
    hits = []
    for j in order:
        j = int(j)
        meta = meta_all[j]
        hits.append({
            "id": ids_all[j],  # join key for hybrid fusion (main() ignores it)
            "text": doc_all[j],
            "metadata": meta,
            "score": float(sims[j]),
            "page": meta.get("page"),
        })
    return hits


def _tokenize(text: str) -> list[str]:
    # Latin + Cyrillic + number tokens. The corpus is EN + RU; a query
    # contributes exact terms in its own script (Fireball/1500, захват/8к6) —
    # exactly the terms the vector half is blind to. Cross-script matches
    # (UA query vs EN text) stay the vector half's job, not BM25's.
    return re.findall(r"[a-z0-9\u0400-\u04ff]+", text.lower())


def _index_books() -> list[str]:
    # Which JSONLs the Chroma index was built from (manifest written by
    # build_index()). BM25 must cover exactly this corpus — a hardcoded path
    # desyncs the two hybrid halves the moment a second book is indexed
    # (observed: KeyError on handbook2024ru-* ids against an srd51 pool).
    import json

    path = get_settings().meta_path
    try:
        books = json.loads(path.read_text(encoding="utf-8"))["books"]
    except (OSError, ValueError, KeyError) as e:
        # Loud, not a guessed default corpus: a silent fallback served
        # one domain's book for every query (TZ C6.2).
        raise RuntimeError(
            f"index manifest missing or invalid at {path} "
            f"({type(e).__name__}); build the index first: "
            "python -m ragout.index CHUNKS.jsonl") from None
    return [str(resolve_book_path(b, get_settings().data_dir)) for b in books]


def resolve_book_path(book: str, data_dir: Path) -> Path:
    """Manifest entry -> file. Absolute stays; relative is relative to the
    data dir (index.manifest_book_path). Manifests written before
    2026-10-25 hold repo-relative "data/processed/x.jsonl" (built from the
    repo root): those fall back to the data dir's parent."""
    path = Path(book)
    if path.is_absolute():
        return path
    inside = data_dir / path
    if inside.exists():
        return inside
    legacy = data_dir.parent / path
    return legacy if legacy.exists() else inside


def _manifest_mtime() -> int | None:
    """mtime of the index manifest, or None if unreadable.

    Part of the BM25 cache key: after a rebuild the JSONLs may hold
    different chunks, and a stale side-index would fuse wrong docs.
    """
    try:
        return get_settings().meta_path.stat().st_mtime_ns
    except OSError:
        return None


def _bm25_for_system(system: str | None, sourcebooks: list[str] | None = None,
                     content_only: bool = False):
    """Build (once, cached) the BM25 side-index over filtered chunks."""
    key = (system, _books_key(sourcebooks), content_only, _manifest_mtime())
    return _BM25_CACHE.get_or_create(
        key, lambda: _build_bm25(system, sourcebooks, content_only))


def _books_key(sourcebooks: list[str] | None) -> frozenset[str] | None:
    """Cache-key form of a book filter. Pure.

    None (every book) and [] (no book: an honest empty) must stay distinct
    keys — folding both into () served the all-books pool to an empty
    filter whenever an unfiltered query had warmed the cache first.
    """
    return None if sourcebooks is None else frozenset(sourcebooks)


def _build_bm25(system: str | None, sourcebooks: list[str] | None,
                content_only: bool) -> tuple:
    """BM25 side-index over the filtered chunks (slow: tokenizes all)."""
    from rank_bm25 import BM25Okapi

    from .index import load_chunks

    pool, pool_ids = [], []
    for book in _index_books():
        for i, c in enumerate(load_chunks(book)):
            if system is not None and c.get("system") != system:
                continue
            if content_only and c.get("page_type", "Content") != "Content":
                continue
            if sourcebooks is not None and c.get("sourcebook") not in sourcebooks:
                continue
            pool.append(c)
            # ids MUST equal build_index()'s (global enumerate over the
            # JSONL file) — otherwise fusion joins the wrong docs. Silent
            # corruption class: everything runs, ranks look sane, docs wrong.
            pool_ids.append(f"{c['sourcebook']}-p{c['page']}-{i}")
    # Empty pool (filter matched nothing): BM25Okapi([]) would
    # ZeroDivisionError — store None, hybrid_search degrades to vec.
    if not pool:
        bm25 = None
    else:
        bm25 = BM25Okapi([_tokenize(c["text"]) for c in pool])
    return (bm25, pool, pool_ids)


def _sourcebooks(system: DomainRef = ONLY_DOMAIN) -> list[str]:
    """Distinct sourcebooks in the index (system-filtered), manifest order.

    Cached per (system, manifest mtime): scanning every JSONL costs a full
    read per retrieval call (fanout + per-book call this repeatedly), and
    the manifest mtime refreshes the entry after each rebuild.
    """
    system = domain_filter(system)  # ONLY_DOMAIN -> id
    from .index import load_chunks

    def scan() -> list:
        seen = []
        for book in _index_books():
            for c in load_chunks(book):
                sb = c.get("sourcebook")
                if (system is None or c.get("system") == system) and sb not in seen:
                    seen.append(sb)
        return seen

    return list(_SOURCEBOOKS_CACHE.get_or_create(
        (system, _manifest_mtime()), scan))


def hybrid_search(query: str, k: int = 5, system: DomainRef = ONLY_DOMAIN,
                  depth: int = 50, sourcebooks: list[str] | None = None,
                  content_only: bool = False) -> list[dict]:
    """Vector top-50 + BM25 top-50 fused by RRF. Same hit format as search().

    RRF (Reciprocal Rank Fusion): score(doc) = sum over rankings of
    1/(60 + rank). Rank-based (not score-based), so the incompatible scales
    of cosine similarity and BM25 never meet directly — no weight tuning.
    Docs outside both top-50s can't surface (fine at our scale).
    """
    system = domain_filter(system)  # ONLY_DOMAIN -> id
    _validate_k(k)
    _validate_depth(depth)
    RRF_K = 60  # standard dampening constant: rank 0 weighs ~4x rank 180
    vec_hits = search(query, k=depth, system=system, sourcebooks=sourcebooks,
                      content_only=content_only)
    bm25, pool, pool_ids = _bm25_for_system(system, sourcebooks, content_only)
    if bm25 is None or not pool:
        return vec_hits[:k]  # filter matched nothing — nothing to fuse
    q_tok = _tokenize(_content_words(query, _keep_words(system)))
    scores = bm25.get_scores(q_tok)
    if not q_tok or max(scores) == min(scores):
        # BM25 has no signal: Cyrillic-only queries leave zero Latin tokens,
        # and absent terms score flat zeros. Fusing a zero-variance ranking
        # injects phantom votes for insertion-ordered docs and drowns the
        # vector ranking (observed: 7/7 -> 0/7 on RU queries). Degrade to vec.
        return vec_hits[:k]
    # Only docs that match a query term vote (TZ C6.1): with some signal,
    # the zero-score tail still filled the BM25 top-`depth` in insertion
    # order and handed each of those docs a phantom RRF vote.
    order = [i for i in sorted(range(len(scores)), key=lambda i: scores[i],
                               reverse=True)[:depth] if scores[i] > 0]
    rrf: dict[str, float] = {}
    for rank, h in enumerate(vec_hits):
        rrf[h["id"]] = rrf.get(h["id"], 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, i in enumerate(order):
        doc_id = pool_ids[i]
        rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (RRF_K + rank + 1)
    by_id = {doc_id: ch for doc_id, ch in zip(pool_ids, pool)}
    top = sorted(rrf, key=lambda d: rrf[d], reverse=True)[:k]
    return [{
        "id": d,
        "text": by_id[d]["text"],
        "metadata": {"system": by_id[d]["system"],
                     "sourcebook": by_id[d]["sourcebook"],
                     "page": by_id[d]["page"],
                     "page_type": by_id[d].get("page_type", "Content")},
        "score": rrf[d],
        "page": by_id[d]["page"],
    } for d in top]


def _round_robin(ranked: list[list[dict]], k: int) -> list[dict]:
    """Merge per-pool rankings round-robin, capped at k. Pure.

    Ranks from different pools are incomparable, so interleaving (not score
    merging) guarantees each pool keeps its slots — one lexically dominant
    pool can never starve the others. The cap makes the merge width-invariant:
    output never exceeds k no matter how many pools participate.
    """
    out = []
    for i in range(max((len(r) for r in ranked), default=0)):
        for r in ranked:
            if i < len(r) and len(out) < k:
                out.append(r[i])
    return out[:k]


def load_lang_map(manifest_path: str | Path | None = None) -> dict[str, str]:
    """sourcebook -> language from the index manifest (LangMap, Step 02).

    Default manifest: Settings.meta_path. Missing/invalid manifest -> {}
    (fail-safe: fanout collapses to the raw single-search path instead of
    failing the query).
    """
    import json

    if manifest_path is None:
        manifest_path = get_settings().meta_path
    try:
        langs = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        langs = langs.get("languages", {})
        return {str(b): str(v).strip().lower()
                for b, v in langs.items() if b and v}
    except (OSError, ValueError, AttributeError):
        return {}


def detect_query_lang(query: str, detect_fn=None) -> str | None:
    """ISO language of the query; None when undetectable (raw path).

    Same offline detector family as _content_words (fast_langdetect, lazy so
    the module stays import-light). Any failure -> None, never an exception.
    """
    if not query or not query.strip():
        return None
    try:
        if detect_fn is None:
            from fast_langdetect import detect_language as detect_fn
        lang = detect_fn(query)
    except Exception:
        return None
    lang = str(lang).strip().lower() if lang else ""
    return lang or None


def split_width(width: int, n: int) -> list[int]:
    """Split width into n parts differing by at most 1, summing to width.

    Equal-split fan-out: sum(split_width(w, n)) == w, so the candidate count
    reaching the Jev gate never grows with the language count. Pure.
    """
    if n <= 0:
        return []
    base, rem = divmod(max(width, 0), n)
    return [base + 1 if i < rem else base for i in range(n)]


def books_by_language(books: list[str], lang_map: dict[str, str],
                      query_lang: str) -> dict[str, list[str]]:
    """Group books by their LangMap target language. Pure.

    Unmapped (or 'unknown') books join the query-lang group: they are
    searched with the RAW query via the multilingual encoder, never dropped
    (dropping would silently lose coverage) and never mistranslated.
    """
    groups: dict[str, list[str]] = {}
    unmapped = []
    for b in books:
        lang = lang_map.get(b, "")
        if not lang or lang == UNKNOWN_LANG:
            unmapped.append(b)
        else:
            groups.setdefault(lang, []).append(b)
    if unmapped:
        groups.setdefault(query_lang, []).extend(unmapped)
    return groups


_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]{2,}")
_CYRILLIC_WORD = re.compile(r"[\u0400-\u04ff][\u0400-\u04ff'\-]{2,}")


def carry_terms(query: str, translated: str) -> str:
    """Re-attach source-query words already written in the book's script.

    MarianMT paraphrases domain terms the user spelled out on purpose:
    'Як працює захоплення (grapple)?' -> 'How does capture work?' (measured
    2026-10-21; the SRD Grappling page then drops out of the top-5). Words
    of the translation's script that the translation lost are appended, so
    both the vector and the BM25 side see the user's own term. Pure.
    """
    latin = len(_LATIN_WORD.findall(translated))
    cyr = len(_CYRILLIC_WORD.findall(translated))
    if latin == cyr:
        return translated
    pattern = _LATIN_WORD if latin > cyr else _CYRILLIC_WORD
    # Same-script pairs (uk->ru) carry nothing: the whole query is in the
    # target script, so 'lost' words are just untranslated source words.
    other = _CYRILLIC_WORD if pattern is _LATIN_WORD else _LATIN_WORD
    if len(pattern.findall(query)) >= len(other.findall(query)):
        return translated
    have = {w.lower() for w in pattern.findall(translated)}
    lost = []
    for w in pattern.findall(query):
        if w.lower() not in have:
            have.add(w.lower())
            lost.append(w)
    return f"{translated} {' '.join(lost)}" if lost else translated


def query_variants(query: str, query_lang: str, target_langs: list[str],
                   translator: Translator) -> list[str]:
    """One retrieval text per target lang, same order as target_langs. Pure
    given translator (explicit dep: stub it in tests, MarianMT in production).

    Goes through the fail-safe translate(): same-lang keeps the ORIGINAL
    query as one variant (short queries translate poorly), and any backend
    failure falls back to the raw query — never an exception, never empty.
    Terms the user wrote in the target script survive (carry_terms).
    """
    texts = []
    for lang in target_langs:
        try:
            texts.append(translator.translate(query, query_lang, lang))
        except Exception:
            texts.append(query)
    return [carry_terms(query, t) if t and t != query else query
            for t in texts]


def fanout_search(query: str, k: int = 5, system: DomainRef = ONLY_DOMAIN,
                  sourcebooks: list[str] | None = None,
                  content_only: bool = False,
                  search_fn: Callable | None = None,
                  translator: Translator | None = None,
                  lang_map: dict[str, str] | None = None,
                  detect_fn=None) -> list[dict]:
    """Translate-then-fan-out retrieval, width-invariant. Same hit format as
    search() (api-design: consistent response shape across retrieval modes).

    Selected books resolve to distinct langs via LangMap; each group is
    searched with its translated query (filtered to its books) on an equal
    share of k, merged round-robin. Single-lang selection -> one translation
    + one search. Translation is RETRIEVAL-only: callers must still pass the
    raw query to the Jev gate and the answer prompt.

    Fail-safe collapses to today's single-search path when translation adds
    nothing (undetectable query lang, missing LangMap, same-lang everywhere,
    or every translation falling back to raw) — so model-less environments
    behave exactly as before (no regression by construction).
    """
    system = domain_filter(system)  # ONLY_DOMAIN -> id
    _validate_k(k)
    search_fn = search_fn or hybrid_search
    flt = Filter(system, sourcebooks, content_only)
    books = [b for b in _sourcebooks(system)
             if sourcebooks is None or b in sourcebooks]
    if not books:
        return []  # unknown book names: honest empty, answer() says Not found
    if lang_map is None:
        lang_map = load_lang_map()
    query_lang = detect_query_lang(query, detect_fn)
    if query_lang is None:
        return search_fn(query, k=k, **flt.narrow(books).kwargs())
    groups = books_by_language(books, lang_map, query_lang)
    targets = list(groups)
    tr = translator or create_translator()
    texts = query_variants(query, query_lang, targets, tr)
    if all(t == query for t in texts):
        return search_fn(query, k=k, **flt.narrow(books).kwargs())
    shares = split_width(k, len(targets))
    # Visibility: k < n_langs starves trailing groups by construction
    # (split_width yields 0 shares). Warn — don't silently skip languages.
    zero_share = [lang for lang, share in zip(targets, shares) if share == 0]
    if zero_share:
        log.warning(
            "fanout_search: k=%d < n_langs=%d; no search for: %s",
            k, len(targets), ", ".join(zero_share),
        )
    ranked = [search_fn(text, k=share, **flt.narrow(groups[lang]).kwargs())
              if share > 0 else []
              for text, lang, share in zip(texts, targets, shares)]
    return _round_robin(ranked, k)


def per_book_search(query: str, k: int = 5, system: DomainRef = ONLY_DOMAIN,
                    per_book: int | None = None,
                    sourcebooks: list[str] | None = None,
                    content_only: bool = False) -> list[dict]:
    """Top-k across books: round-robin over per-book hybrid rankings.

    Guarantees cross-book coverage by construction — one lexically dominant
    book can no longer starve the others out of every slot (observed: 5/5 SRD
    on a cross-book query). Round-robin (not RRF-merge): ranks from different
    pools are incomparable, and merging let one book's junk outrank another
    book's gold (measured: RU trademark boilerplate above SRD origins).
    Each book keeps its own internal order; scores are per-book hybrid
    scores, shown for transparency, not compared across books.
    sourcebooks limits which books participate (NotebookLM-style scope);
    None = all books. Single book degrades to plain hybrid.
    """
    system = domain_filter(system)  # ONLY_DOMAIN -> id
    _validate_k(k)
    per_book = per_book or k
    flt = Filter(system, sourcebooks, content_only)
    books = [b for b in _sourcebooks(system)
             if sourcebooks is None or b in sourcebooks]
    if not books:
        return []  # unknown book names: honest empty, answer() says Not found
    if len(books) < 2:
        return hybrid_search(query, k=k, **flt.narrow(books).kwargs())
    ranked = [hybrid_search(query, k=per_book, **flt.narrow([sb]).kwargs())
              for sb in books]
    return _round_robin(ranked, k)


def cli_domain(value: str | None) -> DomainRef:
    """--domain value -> retrieval filter: "all" -> None (every domain),
    missing -> ONLY_DOMAIN, otherwise a validated adapter id."""
    if value is None:
        return ONLY_DOMAIN
    if value.strip().lower() == "all":
        return None
    return resolve_adapter(value.strip()).id


def main() -> None:
    # CLI only: .env -> process env (keys, RAGOUT_*). The library itself
    # never loads .env, so an importing server never inherits these keys.
    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(description="Ragout retrieval debug")
    parser.add_argument("query", help="Query (any language)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--domain", default=None,
        help='domain id (see ragout.adapters) or "all"; default: '
             'RAGOUT_DOMAIN, else the only registered domain')
    # Pre-ADR-0002 spelling, kept so old commands keep working.
    parser.add_argument("--system", dest="domain", help=argparse.SUPPRESS)
    parser.add_argument("--hybrid", action="store_true",
                        help="fuse vector top-50 with BM25 via RRF")
    args = parser.parse_args()

    try:
        system = cli_domain(args.domain)
    except ValueError as e:
        parser.error(str(e))
    hits = (hybrid_search(args.query, k=args.k, system=system)
            if args.hybrid else search(args.query, k=args.k, system=system))
    for i, h in enumerate(hits, 1):
        print(f"\n=== #{i} score={h.get('score'):.3f} page={h.get('page')} ===")
        print(h.get("text", "")[:800])


if __name__ == "__main__":
    main()
