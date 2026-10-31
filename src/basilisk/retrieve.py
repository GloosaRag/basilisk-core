"""Step 4 — Retrieve WITHOUT LLM: query -> top-k chunks.

search(): same encoder as the index -> PersistentClient ->
filtered get + exact numpy cosine -> [{"text","metadata","score","page"}].
hybrid_search(): vector top-50 + BM25 top-50 fused by RRF (--hybrid flag).
per_book_search(): top-k from EACH sourcebook, round-robin (--per-book flag).
fanout_search(): query translated per book-language, equal-split fan-out
(width-invariant: sum(per_lang_k) == k), round-robin merge. Translation is
RETRIEVAL-only: the Jev gate and the answer prompt always get the raw query.
Run: python -m basilisk.retrieve "how does grapple work?" --k 5 [--hybrid]

Status: 5/5 golden_qa queries in top-5 via hybrid (grapple/death/rest #0-1,
fireball #3, plate #2). If it regresses — tune chunk_size/k, not the LLM.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import cancel, diagnostics, lifecycle
from ._cache import KeyedCache
from .corpora import current_workspace
from .domain import ONLY_DOMAIN, DomainRef, domain_filter, list_adapters, resolve_adapter
from .evidence import current_filters
from .glossary import Glossary
from .index import UNKNOWN_LANG
from .rulesets import RulesetRef
from .settings import get_settings
from .store import ExactStore, Hit, Row, make_hit, open_store
from .translate import Translator, create_translator

log = logging.getLogger(__name__)

# (system, sourcebooks, content_only, build id) -> (BM25Okapi, pool
# chunks, pool ids). Tokenizing docs costs ~1s and must not repeat on every
# query; a rebuild activates a new build id, so the key refreshes. Bounded:
# every distinct book filter is an entry holding its own chunk pool.
_BM25_CACHE: KeyedCache[tuple, tuple] = KeyedCache(maxsize=32)
# lang -> stopwordsiso set, lazy (keeps import light until first query).
_STOP_SETS: KeyedCache[str, set] = KeyedCache()


def open_index() -> ExactStore:
    """The live index build (loaded once per process and build id).

    Raises store.IndexFormatError (a RuntimeError) when there is no index,
    an older format or another encoder — basilisk.api maps it to
    INDEX_NOT_READY instead of serving garbage similarities.
    """
    settings = get_settings()
    store = open_store(settings.index_dir, settings.meta_path,
                       expected_model=settings.embedding_model,
                       expected_revision=settings.embedding_revision)
    workspace = current_workspace()
    state = lifecycle.read_state()
    if state["sources"]:
        positions = [i for i, row in enumerate(store.rows)
                     if lifecycle.visible(row.metadata, state)]
        view = ExactStore(store.version, store.vectors[positions],
                          [store.rows[i] for i in positions])
        view._encoder_identity = store.encoder_identity
        view._selection_key = (*store.selection_key, ("access", state["revision"]))
        store = view
    if workspace is not None:
        store = store.select_workspace(workspace)
    filters = current_filters()
    return store.select_evidence(filters) if filters else store


@dataclass(frozen=True)
class Filter:
    """Everything that narrows retrieval, forwarded as one unit (TZ C6.3).

    Fan-out and per-book searches call an inner search several times;
    passing the flags one by one let a branch drop one of them (the
    single-book per_book_search path lost content_only). Inner calls
    forward `**flt.kwargs()` instead, so every mode applies the same
    filter. `sourcebooks` None = every book, [] = none (honest empty).
    `notebook` None = the shared library (TZ A4.3), never every notebook.
    """

    system: str | None
    sourcebooks: list[str] | None = None
    content_only: bool = False
    notebook: str | None = None

    def narrow(self, books: list[str]) -> Filter:
        """The same filter limited to `books`. Pure."""
        return replace(self, sourcebooks=list(books))

    def kwargs(self) -> dict:
        """Keyword arguments of search() / hybrid_search(). Pure.

        `notebook` is passed only when set: an injected search_fn written
        before notebooks keeps working on the library, and one that cannot
        take a notebook fails loudly (TypeError) instead of searching the
        library for a notebook query.
        """
        kw = {"system": self.system, "sourcebooks": self.sourcebooks,
              "content_only": self.content_only}
        if self.notebook is not None:
            kw["notebook"] = self.notebook
        return kw


def _validate_k(k: int) -> None:
    """Boundary guard: retrieval needs at least one slot. Pure."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")


def _validate_depth(depth: int) -> None:
    """Boundary guard: fusion depth needs at least one candidate. Pure."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")


def _retrieval_text(query: str, system: str | None, path: str) -> str:
    """The query one retrieval path ("vector" | "lexical") sees (C6.7).

    Stopwords are stripped only where the domain's StopwordPolicy says so;
    system=None ("all") strips a path only if every domain does — never
    eat a word some domain needs.
    """
    adapters = ([resolve_adapter(system)] if system is not None
                else list_adapters())
    if path == "lexical" and system is not None and adapters[0].glossary:
        glossary = adapters[0].glossary
        query = glossary.expand(query, glossary.lexical_language)
    if not adapters or not all(getattr(a.stopwords, path) for a in adapters):
        return query
    return _content_words(query, _keep_words(system))


def _keep_words(system: str | None) -> frozenset[str]:
    """Stopword exemptions from the domain adapter; system=None ("all")
    -> union over every registered domain."""
    if system is not None:
        return resolve_adapter(system).keep_words
    return frozenset().union(*(a.keep_words for a in list_adapters()))


def _stopword_languages() -> frozenset[str]:
    """Languages any registered domain queries in (C7.4; was uk/en/ru)."""
    return frozenset(lang for a in list_adapters() for lang in a.query_languages)


def _content_words(query: str, keep_words: frozenset[str] = frozenset()) -> str:
    """Strip stopwords for RETRIEVAL paths only (vector encode + BM25).

    Never applied to the Jev gate, the answer prompt, or language ID inputs:
    judges and generators need the raw query (a blind list would also eat
    meaningful prepositions — 'під водою' -> 'водою'). Unknown language or
    empty result -> raw query (fail-safe: search something, not nothing).
    """
    try:
        import stopwordsiso as stopwords
        from fast_langdetect import detect_language

        lang = detect_language(query).lower()
        if lang not in _stopword_languages():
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
           content_only: bool = False,
           notebook: str | None = None,
           store: ExactStore | None = None) -> list[Hit]:
    """Find top-k chunks of one notebook (None = the shared library).

    Returns:
        Hits (store.Hit), score_kind "cosine".
    """
    system = domain_filter(system)  # ONLY_DOMAIN -> id
    _validate_k(k)
    # Same encoder as build_index() via the shared switch in .index:
    # query must land in the same vector space, otherwise cosine is garbage.
    from .embedding import encoder_scope
    from .index import load_encoder

    runtime = get_settings()
    st = store or open_index()
    identity = (runtime.embedding_model, runtime.embedding_revision)
    if getattr(st, "encoder_identity", None) not in (None, identity):
        from .store import IndexFormatError

        raise IndexFormatError("store and query encoder profiles differ")
    with encoder_scope(runtime):
        _, encode_queries = load_encoder()
        q_emb = encode_queries([_retrieval_text(query, system, "vector")])
    # Exact cosine over the filtered rows (ARCHITECTURE §4: ANN serving was
    # entry-sensitive). An empty book list matches nothing (honest empty),
    # never "no filter"; content_only is opt-in (measured mixed).
    return st.search(np.asarray(q_emb, dtype=np.float32).reshape(-1),
                     notebook=notebook, system=system,
                     sourcebooks=sourcebooks, content_only=content_only,
                     k=k)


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
            "python -m basilisk.index CHUNKS.jsonl") from None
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
                     content_only: bool = False,
                     notebook: str | None = None,
                     store: ExactStore | None = None):
    """Build (once, cached) the BM25 side-index over filtered chunks."""
    st = store or open_index()
    key = (notebook, system, _books_key(sourcebooks), content_only,
           st.version)
    if st.selection_key:
        key = (*key, st.selection_key)
    return _BM25_CACHE.get_or_create(
        key, lambda: _build_bm25(st, system, sourcebooks, content_only,
                                 notebook))


def _books_key(sourcebooks: list[str] | None) -> frozenset[str] | None:
    """Cache-key form of a book filter. Pure.

    None (every book) and [] (no book: an honest empty) must stay distinct
    keys — folding both into () served the all-books pool to an empty
    filter whenever an unfiltered query had warmed the cache first.
    """
    return None if sourcebooks is None else frozenset(sourcebooks)


def _build_bm25(store: ExactStore, system: str | None,
                sourcebooks: list[str] | None, content_only: bool,
                notebook: str | None = None) -> tuple:
    """BM25 side-index over the filtered rows of the live build (slow:
    tokenizes the pool). Same rows and ids as the vector side, so fusion
    can never join different corpora; no JSONL is read at query time."""
    from rank_bm25 import BM25Okapi

    pool, pool_ids = store.lexical_pool(notebook=notebook, system=system,
                                        sourcebooks=sourcebooks,
                                        content_only=content_only)
    # Empty pool (filter matched nothing): BM25Okapi([]) would
    # ZeroDivisionError — store None, hybrid_search degrades to vec.
    bm25 = BM25Okapi([_tokenize(c["text"]) for c in pool]) if pool else None
    return (bm25, pool, pool_ids)


def _sourcebooks(system: DomainRef = ONLY_DOMAIN,
                 notebook: str | None = None) -> list[str]:
    """Distinct sourcebooks of one notebook (None = library) in the live
    build (system-filtered), build order. A mask over the loaded rows —
    no file reads per call."""
    return open_index().sourcebooks(domain_filter(system), notebook=notebook)


def _scope_books(system: str | None, notebook: str | None) -> list[str]:
    """Books of the request's scope. The notebook is passed only when set,
    like Filter.kwargs(), so a stand-in _sourcebooks(system) keeps serving
    library requests and fails loudly on a notebook one."""
    if notebook is None:
        return _sourcebooks(system)
    return _sourcebooks(system, notebook=notebook)


def hybrid_search(query: str, k: int = 5, system: DomainRef = ONLY_DOMAIN,
                  depth: int = 50, sourcebooks: list[str] | None = None,
                  content_only: bool = False,
                  notebook: str | None = None,
                  store: ExactStore | None = None) -> list[Hit]:
    """Vector top-50 + BM25 top-50 fused by RRF. Same Hit shape as search(),
    score_kind "rrf" (cosine when BM25 has no signal and it degrades).

    RRF (Reciprocal Rank Fusion): score(doc) = sum over rankings of
    1/(60 + rank). Rank-based (not score-based), so the incompatible scales
    of cosine similarity and BM25 never meet directly — no weight tuning.
    Docs outside both top-50s can't surface (fine at our scale).
    """
    system = domain_filter(system)  # ONLY_DOMAIN -> id
    _validate_k(k)
    _validate_depth(depth)
    # One build for both halves: a rebuild between the vector call and the
    # BM25 call would fuse two different corpora (TZ P02.M01.S01.T02).
    st = store or open_index()
    RRF_K = 60  # standard dampening constant: rank 0 weighs ~4x rank 180
    vec_hits = search(query, k=depth, system=system, sourcebooks=sourcebooks,
                      content_only=content_only, notebook=notebook,
                      store=st)
    bm25, pool, pool_ids = _bm25_for_system(system, sourcebooks, content_only,
                                            notebook, store=st)
    if bm25 is None or not pool:
        return vec_hits[:k]  # filter matched nothing — nothing to fuse
    q_tok = _tokenize(_retrieval_text(query, system, "lexical"))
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
    ranks: dict[str, dict[str, int]] = {}
    for rank, h in enumerate(vec_hits, start=1):
        ranks.setdefault(h["id"], {})["vector"] = rank
    for rank, i in enumerate(order, start=1):
        ranks.setdefault(pool_ids[i], {})["bm25"] = rank
    rrf = {d: sum(1.0 / (RRF_K + r) for r in by.values())
           for d, by in ranks.items()}
    # Metadata from the store row (C6.5): the same fields as search().
    rows = {d: Row(d, c["text"], {f: v for f, v in c.items() if f != "text"})
            for d, c in zip(pool_ids, pool, strict=True)}
    top = sorted(rrf, key=lambda d: rrf[d], reverse=True)[:k]
    return [make_hit(rows[d], rrf[d], "rrf", ranks[d]) for d in top]


# The real search entry points, captured before tests/plugins can patch the
# module globals: only those two take a `store` keyword.
_REAL_SEARCH_FNS = (search, hybrid_search)


def _store_for(fn: Callable[..., list[Hit]]) -> ExactStore | None:
    """The build to pin a multi-call search to, or None for an injected
    double (which gets no store and keeps its own book source)."""
    return open_index() if any(fn is real for real in _REAL_SEARCH_FNS) else None


def _call_search(fn: Callable[..., list[Hit]], query: str, *,
                 store: ExactStore | None, **kw) -> list[Hit]:
    """Call an inner search with the pinned build, skipping doubles whose
    signature predates `store`."""
    if any(fn is real for real in _REAL_SEARCH_FNS) or (
            fn is _REAL_PER_BOOK_SEARCH and store is not None):
        kw["store"] = store
    return fn(query, **kw)


def _round_robin(ranked: list[list[Hit]], k: int) -> list[Hit]:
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
    if detect_fn is None:
        # Guarded detector: letters, script and confidence (TZ C9.5).
        from .language import detect_language

        return detect_language(query)
    try:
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


def refill(asked: list[int], got: list[int], width: int) -> list[int]:
    """Next per-group requests after a pass that left slots empty. Pure.

    A group that returned fewer hits than asked is exhausted; the unused
    slots go to the groups that filled theirs (split equally), so the
    merged output reaches `width` when the corpus allows it and never
    exceeds it. [] when nothing is missing or nobody can give more. Each
    round either fills slots or exhausts a group, so the loop ends.
    """
    deficit = width - sum(got)
    able = [i for i, (a, g) in enumerate(zip(asked, got, strict=True))
            if a > 0 and g == a]
    if deficit <= 0 or not able:
        return []
    nxt = list(asked)
    for i, extra in zip(able, split_width(deficit, len(able)), strict=True):
        nxt[i] += extra
    return nxt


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


# Words of 3+ letters, or 2-letter acronyms (AC, HP, DC; КД) — short rule
# terms MarianMT drops or paraphrases (C7.4).
_LATIN_WORD = re.compile(r"\b(?:[A-Za-z][A-Za-z'\-]{2,}|[A-Z]{2})\b")
_CYRILLIC_WORD = re.compile(
    r"(?<![\u0400-\u04ff])(?:[\u0400-\u04ff][\u0400-\u04ff'\-]{2,}"
    r"|[\u0400-\u042f\u0401\u0404\u0406\u0407\u0490]{2})(?![\u0400-\u04ff])")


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
                   translator: Translator, budget_ms: int = 0,
                   clock: Callable[[], float] = time.monotonic, *,
                   glossary: Glossary | None = None) -> list[str]:
    """One retrieval text per target lang, same order as target_langs. Pure
    given translator and clock (stub both in tests); notes the searched
    texts and raw fallbacks into the request's trace, if one is active.

    Goes through the fail-safe translate(): same-lang keeps the ORIGINAL
    query as one variant (short queries translate poorly), and any backend
    failure falls back to the raw query — never an exception, never empty.
    Terms the user wrote in the target script survive (carry_terms).
    budget_ms > 0 (C7.3): once spent, the remaining targets search with
    the raw query (the multilingual encoder still recalls) instead of
    making the request wait for another model.
    """
    deadline = clock() + budget_ms / 1000 if budget_ms > 0 else None

    def translate_prose(text: str, src: str, tgt: str) -> str:
        cancel.check("translate")
        if deadline is not None and clock() >= deadline:
            raise TimeoutError("translation budget spent")
        return translator.translate(text, src, tgt)

    texts, skipped = [], []
    with diagnostics.stage("translate"):
        for lang in target_langs:
            cancel.check("translate")  # outside the fail-safe try below
            if deadline is not None and clock() >= deadline:
                texts.append(query)
                skipped.append(lang)
                continue
            try:
                texts.append(glossary.translate(query, query_lang, lang,
                                                 translate_prose)
                             if glossary else translator.translate(
                                 query, query_lang, lang))
            except cancel.OperationCancelled:
                raise
            except Exception:
                texts.append(query)
                if lang != query_lang:
                    diagnostics.degrade("translate")
    if skipped:
        log.warning("translation budget of %d ms spent; raw query for: %s",
                    budget_ms, ", ".join(skipped))
    out = [carry_terms(query, t) if t and t != query else query
           for t in texts]
    if glossary:
        out = [glossary.expand(t, lang)
               for lang, t in zip(target_langs, out, strict=True)]
    for lang, text in zip(target_langs, out, strict=True):
        diagnostics.note_query(lang, text)
        if lang != query_lang and text == query:
            diagnostics.degrade("translate")  # raw query where one was due
    return out


def fanout_search(query: str, k: int = 5, system: DomainRef = ONLY_DOMAIN,
                  sourcebooks: list[str] | None = None,
                  content_only: bool = False,
                  search_fn: Callable | None = None,
                  translator: Translator | None = None,
                  lang_map: dict[str, str] | None = None,
                  detect_fn=None,
                  notebook: str | None = None,
                  ruleset: RulesetRef | None = None,
                  compare_editions: bool = False) -> list[Hit]:
    """Translate-then-fan-out retrieval, width-invariant. Same hit format as
    search() (api-design: consistent response shape across retrieval modes).

    Selected books resolve to distinct langs via LangMap; each group is
    searched with its translated query (filtered to its books) on an equal
    share of k, merged round-robin; a group that runs out hands its slots
    to the others (refill). Single-lang selection -> one translation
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
    # One build for the whole fan-out: every branch sees the same version.
    store = _store_for(search_fn)
    if ruleset is not None:
        if system is not None and system != ruleset.system:
            raise ValueError("ruleset system does not match the selected domain")
        if not (any(search_fn is fn for fn in _REAL_SEARCH_FNS)
                or search_fn is _REAL_PER_BOOK_SEARCH):
            raise ValueError("a ruleset query needs a store-aware search function")
        store = (store or open_index()).select_ruleset(
            ruleset, compare_editions=compare_editions)
    flt = Filter(system, sourcebooks, content_only, notebook)
    books = [b for b in (store.sourcebooks(system, notebook=notebook)
                         if store is not None
                         else _scope_books(system, notebook))
             if sourcebooks is None or b in sourcebooks]
    if not books:
        return []  # unknown book names: honest empty, answer() says Not found
    if lang_map is None:
        lang_map = load_lang_map()
    query_lang = detect_query_lang(query, detect_fn)
    if query_lang is None:
        return _call_search(search_fn, query, store=store, k=k,
                            **flt.narrow(books).kwargs())
    groups = books_by_language(books, lang_map, query_lang)
    targets = list(groups)
    # An injected Translator owns its terminology policy, as before. Only
    # the standard service uses the adapter glossary implicitly.
    glossary = (resolve_adapter(system).glossary
                if system is not None and translator is None else None)
    tr = translator or create_translator(
        glossary_key=glossary.cache_key if glossary else None)
    texts = query_variants(query, query_lang, targets, tr,
                           budget_ms=get_settings().translate_budget_ms,
                           glossary=glossary)
    if all(t == query for t in texts):
        return _call_search(search_fn, query, store=store, k=k,
                            **flt.narrow(books).kwargs())
    shares = split_width(k, len(targets))
    # Visibility: k < n_langs starves trailing groups by construction
    # (split_width yields 0 shares). Warn — don't silently skip languages.
    zero_share = [lang for lang, share in zip(targets, shares, strict=True) if share == 0]
    if zero_share:
        log.warning(
            "fanout_search: k=%d < n_langs=%d; no search for: %s",
            k, len(targets), ", ".join(zero_share),
        )
    def run(i: int, n: int) -> list[Hit]:
        if n <= 0:
            return []
        return _call_search(search_fn, texts[i], store=store, k=n,
                            **flt.narrow(groups[targets[i]]).kwargs())

    asked = list(shares)
    ranked = [run(i, n) for i, n in enumerate(asked)]
    # Top-up (C6.6): a group that ran out leaves its slots to the groups
    # that filled theirs, instead of returning fewer than k.
    while nxt := refill(asked, [len(r) for r in ranked], k):
        for i, (old, new) in enumerate(zip(asked, nxt, strict=True)):
            if new != old:
                ranked[i] = run(i, new)
        asked = nxt
    return _round_robin(ranked, k)


def per_book_search(query: str, k: int = 5, system: DomainRef = ONLY_DOMAIN,
                    per_book: int | None = None,
                    sourcebooks: list[str] | None = None,
                    content_only: bool = False,
                    notebook: str | None = None,
                    store: ExactStore | None = None) -> list[Hit]:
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
    # One build for every per-book branch (TZ P02.M01.S01.T02).
    store = store or _store_for(hybrid_search)
    flt = Filter(system, sourcebooks, content_only, notebook)
    books = [b for b in (store.sourcebooks(system, notebook=notebook)
                         if store is not None
                         else _scope_books(system, notebook))
             if sourcebooks is None or b in sourcebooks]
    if not books:
        return []  # unknown book names: honest empty, answer() says Not found
    if len(books) < 2:
        return _call_search(hybrid_search, query, store=store, k=k,
                            **flt.narrow(books).kwargs())
    ranked = [_call_search(hybrid_search, query, store=store, k=per_book,
                           **flt.narrow([sb]).kwargs()) for sb in books]
    return _round_robin(ranked, k)


_REAL_PER_BOOK_SEARCH = per_book_search


def cli_domain(value: str | None) -> DomainRef:
    """--domain value -> retrieval filter: "all" -> None (every domain),
    missing -> ONLY_DOMAIN, otherwise a validated adapter id."""
    if value is None:
        return ONLY_DOMAIN
    if value.strip().lower() == "all":
        return None
    return resolve_adapter(value.strip()).id
