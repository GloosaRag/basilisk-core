"""Retrieval eval harness: one manual command, no LLM calls ($0).

Per dataset entry (evals/golden_qa.json) runs retrieval and checks:
needles hit/rank, min_recall (lists), need_sources (cross-book),
junk count (top-k hits with page_type != Content), and for retrieval-level
negatives (`absent`) that no listed term surfaces. Report-only (C11.6):
reciprocal rank and nDCG@k against needles / gold_pages / gold_ids,
latency, and a slice table by entry type and language (--report writes
it; --dataset picks an adapter's dataset).
Entries with expected_behavior abstain / no-crash are SKIP/PASS here
(answer-harness territory, not retrieval).

Two scope regimes (same dataset, different question):
  scoped (default): per-entry `sourcebooks` respected — book-specific
    quality in isolation (how well RAG works at all).
  all (--scope all): per-entry `sourcebooks` ignored, everything runs
    with scope=None — universal quality (how well RAG orients in the
    full multi-book context; surfaces cross-book interference such as
    one book lexically starving the other).
In all-mode each scoped entry also reports `wrong_book` share (hits
from outside its expected books) — diagnostic only, never verdict.

Modes: pipeline (default) = the production path, pipeline.retrieve():
intent -> width -> fan-out with translation. Intent comes from the golden
entry's type (oracle: list -> list_all), so no Jev call is made and the
run stays $0; the Jev gate is off. hyb/vec/per-book/fanout = single stages.

Baselines record an index fingerprint (books, model, chunk count): a
baseline measured on another index is not compared (exit 2) unless
--compare-anyway — otherwise index drift reads as REGRESSION.
Entries are keyed by their stable `id` (g001…), legacy baselines by query.

Run: uv run python evals/run.py [--mode pipeline|hyb|vec|per-book|fanout]
       [--k 5] [--scope scoped|all] [--quiet] [--compare-anyway]
       uv run python evals/run.py --write-baseline [--mode ...] [--scope ...]
Reruns compare against evals/baseline.json SAME / BETTER / REGRESSION
within the same (mode, scope) combo. Baselines for all combos live in
one file under `combos` (legacy single-combo files read as scoped).
--quiet prints the final summary line and only the entries that
regressed or errored (enough for a CI log).
Exit code (CI gate): 0 ok; 1 any REGRESSION vs baseline or any ERROR entry
(an exception inside one entry is recorded as ERROR, the run continues);
2 baseline measured on a different index (fingerprint mismatch).
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Anchored at the repo, not the cwd: the harness runs from anywhere.
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
DATASET = PROJECT_ROOT / 'evals' / 'golden_qa.json'
BASELINE = PROJECT_ROOT / 'evals' / 'baseline.json'

ANSWER_LEVEL = {'abstain'}  # checked by the answer harness, skipped here
# Shown in the report, never compared against the baseline (rank detail;
# latency varies by machine).
REPORT_ONLY = {'rr', 'ndcg'}


def index_fingerprint(meta_path):
    """(short hash, description) of what the index holds. Pure given file.

    Book names (not paths), model and chunk count: enough to tell that a
    baseline was measured on a different corpus.
    """
    import hashlib

    try:
        meta = json.loads(Path(meta_path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None, 'no index manifest'
    books = sorted(Path(b).stem for b in meta.get('books', []))
    desc = {'books': books, 'model': meta.get('model'),
            'count': meta.get('count')}
    digest = hashlib.sha256(json.dumps(desc, sort_keys=True).encode())
    return digest.hexdigest()[:12], desc


def resolve_dataset(name):
    """--dataset: None -> golden_qa.json, an existing path, or an adapter
    id under evals/datasets/ (one dataset per adapter, C11.6)."""
    if name is None:
        return DATASET
    path = Path(name)
    if path.exists():
        return path
    by_adapter = PROJECT_ROOT / 'evals' / 'datasets' / f'{name}.json'
    if by_adapter.exists():
        return by_adapter
    if name == 'dnd-5e':
        return DATASET
    sys.exit(f'no dataset {name!r} (looked for {path} and {by_adapter})')


def pipeline_hits(entry, scope):
    """Production retrieval path with an oracle intent ($0, no Jev)."""
    from basilisk.pipeline import QueryOptions, retrieve

    intent = 'list_all' if entry.get('type') == 'list' else 'factual'
    opts = QueryOptions(
        system=entry['system'], sourcebooks=scope, k=entry.get('k'),
        use_gate=False,
        detect_fn=lambda q: {'intent': intent, 'confidence': 1.0})
    return retrieve(entry['query'], opts).hits


def relevant(entry, hit):
    """Is this hit gold for the entry? Pure. A needle in its text, or its
    (source, page) in `gold_pages`, or its id in `gold_ids` (C11.6)."""
    text = (hit.get('text') or '').lower()
    if any(n.lower() in text for n in entry.get('needles', [])):
        return True
    meta = hit.get('metadata') or {}
    page = [meta.get('sourcebook'), meta.get('page')]
    if page in [list(g) for g in entry.get('gold_pages', [])]:
        return True
    return hit.get('id') in set(entry.get('gold_ids', []))


def rank_metrics(entry, hits, k):
    """Reciprocal rank and binary nDCG@k of the hit list. Pure.

    Report-only: compare() ignores them, so they never move a verdict
    or a baseline; they show HOW good a passing ranking is.
    """
    rel = [relevant(entry, h) for h in hits[:k]]
    rr = next((1.0 / (i + 1) for i, r in enumerate(rel) if r), 0.0)
    import math

    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rel) if r)
    ideal_n = min(k, max(len(entry.get('needles', [])),
                         len(entry.get('gold_pages', [])),
                         len(entry.get('gold_ids', [])), 1))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
    return {'rr': round(rr, 4), 'ndcg': round(dcg / idcg, 4)}


def check_entry(entry, hits):
    """Return (verdict, metrics). Metrics feed the baseline compare."""
    behavior = entry.get('expected_behavior', 'answer')
    if entry.get('type') == 'garbage':
        return 'PASS', {'completed': True}
    if 'absent' in entry:
        # Retrieval-level negative (C11.6): none of the terms the corpus
        # does not cover may surface in the top-k.
        texts = [(h['text'] or '').lower() for h in hits]
        leaked = [t for t in entry['absent']
                  if any(t.lower() in x for x in texts)]
        return ('PASS' if not leaked else 'FAIL'), {'absent_ok': not leaked}
    if behavior in ANSWER_LEVEL or 'needles' not in entry:
        return 'SKIP', {}
    texts = [(h['text'] or '').lower() for h in hits]
    needle_rank = {}
    for n in entry['needles']:
        nl = n.lower()
        needle_rank[n] = next(
            (i for i, t in enumerate(texts) if nl in t), None)
    found = sum(1 for r in needle_rank.values() if r is not None)
    metrics = {'hit': found == len(entry['needles']),
               'recall': found / len(entry['needles']),
               'first_rank': min((r for r in needle_rank.values()
                                  if r is not None), default=None),
               'junk': sum(1 for h in hits
                           if h['metadata'].get('page_type', 'Content') != 'Content')}
    if 'min_recall' in entry:
        metrics['min_recall_ok'] = found >= entry['min_recall']
    if 'need_sources' in entry:
        have = {h['metadata'].get('sourcebook') for h in hits}
        metrics['sources_ok'] = set(entry['need_sources']) <= have
    # Diagnostic for universal runs: share of hits from outside the entry's
    # expected books. Never part of the verdict (verdict stays identical in
    # scoped and all regimes); tells whether a FAIL under --scope all is
    # interference (high wrong_book) or a genuine miss (low wrong_book).
    if entry.get('sourcebooks') and hits:
        want = set(entry['sourcebooks'])
        metrics['wrong_book'] = sum(
            1 for h in hits if h['metadata'].get('sourcebook') not in want) / len(hits)
    # List entries are judged by recall, not by full hit: finding every
    # name in top-k is unrealistic (9 races = 9 distant chunks), so
    # min_recall REPLACES hit instead of stacking on top of it. Stacking
    # made min_recall dead weight (hit=True implies it, hit=False fails
    # regardless of it). need_sources stays additive: cross-book entries
    # need both their needles and every book represented.
    checks = [metrics['min_recall_ok'] if 'min_recall_ok' in metrics
              else metrics['hit']]
    if 'sources_ok' in metrics:
        checks.append(metrics['sources_ok'])
    verdict = 'PASS' if all(checks) else 'FAIL'
    metrics.update(rank_metrics(entry, hits, max(len(hits), 1)))
    return verdict, metrics


def slice_table(rows):
    """Per-slice aggregates of decided entries. Pure.

    rows: (entry, verdict, metrics, latency_ms). Slices: every entry
    `type` and `lang` (the language gap: uk vs ru vs en on one corpus).
    """
    import statistics

    groups = {}
    for entry, verdict, metrics, ms in rows:
        if verdict not in ('PASS', 'FAIL'):
            continue
        for key in (f"type:{entry.get('type', '-')}",
                    f"lang:{entry.get('lang') or '-'}", 'all'):
            groups.setdefault(key, []).append((verdict, metrics, ms))
    table = {}
    for key, items in sorted(groups.items()):
        def mean(name, items=items):
            vals = [m[name] for _, m, _ in items if name in m]
            return round(sum(vals) / len(vals), 3) if vals else None
        table[key] = {
            'n': len(items),
            'pass': sum(1 for v, _, _ in items if v == 'PASS'),
            'mrr': mean('rr'), 'ndcg': mean('ndcg'), 'recall': mean('recall'),
            'p50_ms': round(statistics.median(ms for _, _, ms in items)),
        }
    return table


def format_slices(table):
    lines = ['slice              |  n pass   mrr  ndcg recall p50_ms']
    for key, r in table.items():
        def f(v):
            return '   -' if v is None else f'{v:.2f}'
        lines.append(f"{key:18s} | {r['n']:2d} {r['pass']:4d} {f(r['mrr']):>5} "
                     f"{f(r['ndcg']):>5} {f(r['recall']):>6} {r['p50_ms']:6d}")
    return '\n'.join(lines)


def compare(old, new):
    """Per-metric direction-aware compare. Returns SAME/BETTER/REGRESSION."""
    worse = better = False
    for k, v in new.items():
        if k in REPORT_ONLY or k not in old or (old[k] is None and v is None):
            continue
        o = old[k]
        if k in ('junk', 'first_rank', 'wrong_book'):
            if v is None and o is not None:
                worse = True
            elif v is not None and (o is None or v < o):
                better = True
            elif v is not None and o is not None and v > o:
                worse = True
        elif k == 'recall':
            if v > o:
                better = True
            elif v < o:
                worse = True
        elif isinstance(v, bool):
            if v and not o:
                better = True
            elif o and not v:
                worse = True
    if worse:
        return 'REGRESSION'
    return 'BETTER' if better else 'SAME'


def write_report(path, combo, rows, slices, *, baseline=None):
    """Per-entry metrics + slice table: JSON, or Markdown for *.md."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.md':
        body = [f'# Retrieval eval {combo}', '', '```', format_slices(slices),
                '```', '', '| id | type | lang | verdict | rr | ndcg | ms |',
                '|---|---|---|---|---|---|---|']
        for e, verdict, m, ms in rows:
            body.append(f"| {e.get('id', '-')} | {e.get('type', '-')} | "
                        f"{e.get('lang') or '-'} | {verdict} | "
                        f"{m.get('rr', '-')} | {m.get('ndcg', '-')} | {ms:.0f} |")
        path.write_text('\n'.join(body) + '\n', encoding='utf-8')
    else:
        path.write_text(json.dumps({
            'combo': combo, 'slices': slices,
            'baseline': baseline or {'present': False},
            'entries': [{'id': e.get('id'), 'type': e.get('type'),
                         'lang': e.get('lang'), 'verdict': v, 'metrics': m,
                         'latency_ms': round(ms)} for e, v, m, ms in rows]},
            ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'report written: {path}')


def main() -> None:
    parser = argparse.ArgumentParser(description='RAG retrieval eval.')
    parser.add_argument('--mode', default='pipeline',
                        choices=['pipeline', 'hyb', 'vec', 'per-book',
                                 'fanout'])
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--scope', default='scoped', choices=['scoped', 'all'],
                        help='scoped: respect per-entry sourcebooks; '
                             'all: ignore them, search everything')
    parser.add_argument('--quiet', action='store_true',
                        help='print only the final summary, no per-query table')
    parser.add_argument('--write-baseline', action='store_true')
    parser.add_argument('--compare-anyway', action='store_true',
                        help='compare even if the baseline was measured '
                             'on a different index')
    parser.add_argument('--dataset', default=None,
                        help='an adapter id (evals/datasets/<id>.json) or a '
                             'path; default: evals/golden_qa.json (dnd-5e)')
    parser.add_argument('--report', default=None,
                        help='write per-entry metrics + slice table here '
                             '(.json, or .md for a table)')
    args = parser.parse_args()

    if args.k < 1:
        parser.error(f"--k must be >= 1, got {args.k}")

    from basilisk import settings as basilisk_settings
    from basilisk.retrieve import fanout_search, hybrid_search, per_book_search, search

    # Data root: BASILISK_DATA_DIR, else <repo>/data (not the caller's cwd).
    basilisk_settings.configure(
        basilisk_settings.Settings.from_env(cwd=PROJECT_ROOT))

    fns = {'hyb': hybrid_search, 'vec': search, 'per-book': per_book_search,
           'fanout': fanout_search}
    fn = fns.get(args.mode)
    fingerprint, index_desc = index_fingerprint(
        basilisk_settings.get_settings().meta_path)
    dataset_path = resolve_dataset(args.dataset)
    dataset = json.loads(dataset_path.read_text(encoding='utf-8'))
    # Baselines are keyed by (mode, scope): combos live in one file.
    # Legacy files without `combos` read as "<mode>/scoped".
    combo = f'{args.mode}/{args.scope}'
    stored = json.loads(BASELINE.read_text(encoding='utf-8')) if (
        BASELINE.exists()) else {}
    combos = dict(stored.get('combos', {}))
    if 'entries' in stored and 'combos' not in stored:
        combos.setdefault(f"{stored.get('mode', 'hyb')}/scoped", {
            'mode': stored.get('mode', 'hyb'), 'scope': 'scoped',
            'entries': stored.get('entries', {})})
    baseline = combos.get(combo, {}).get('entries', {})
    stored_fp = combos.get(combo, {}).get('fingerprint')
    if baseline and not args.write_baseline:
        if stored_fp and stored_fp != fingerprint and not args.compare_anyway:
            print(f'baseline {combo} was measured on another index '
                  f'({stored_fp}: {combos[combo].get("index")}); current '
                  f'index {fingerprint}: {index_desc}. Not comparing — '
                  f'rerun with --compare-anyway or write a new baseline '
                  f'(needs approval, AGENTS.md §3).')
            sys.exit(2)
        if not stored_fp:
            print(f'(legacy baseline {combo} has no index fingerprint — '
                  f'REGRESSION may be index drift)\n')
    if not args.write_baseline and not baseline and combos:
        known = ', '.join(sorted(combos)) or 'none'
        print(f'(no baseline for combo {combo} '
              f'(known: {known}), comparing anyway)\n')

    results, rows = {}, []
    counts = {'PASS': 0, 'FAIL': 0, 'SKIP': 0, 'ERROR': 0}
    cmps = {'SAME': 0, 'BETTER': 0, 'REGRESSION': 0, 'new': 0}
    if not args.quiet:
        print(f"mode={args.mode} scope={args.scope} entries={len(dataset)}\n"
              f"{'query [scope]':42s} | verdict  compare   recall junk wb")
    for e in dataset:
        k = e.get('k', args.k)
        # scoped = book-specific isolation; all = universal context.
        # In all-mode the entry's own sourcebooks stay the expectation
        # for the wrong_book diagnostic inside check_entry.
        scope = None if args.scope == 'all' else e.get('sourcebooks')
        try:
            t0 = time.perf_counter()
            hits = (pipeline_hits(e, scope) if fn is None else
                    fn(e['query'], k=k, system=e['system'],
                       sourcebooks=scope))
            ms = (time.perf_counter() - t0) * 1000
            verdict, metrics = check_entry(e, hits)
        except Exception as exc:  # one broken entry must not stop the run
            verdict, metrics = 'ERROR', {}
            print(f"{e['query'][:42]:42s} | ERROR  "
                  f"{type(exc).__name__}: {exc}")
            counts['ERROR'] += 1
            continue
        key = e.get('id', e['query'])
        results[key] = metrics
        rows.append((e, verdict, metrics, ms))
        counts[verdict] += 1
        cmp = ''
        old = baseline.get(key, baseline.get(e['query']))
        if old is not None and verdict not in ('SKIP',):
            cmp = compare(old, metrics)
            cmps[cmp] += 1
        elif verdict not in ('SKIP',):
            cmps['new'] += 1
        if args.quiet and cmp != 'REGRESSION':
            continue  # quiet still names every regression (CI logs)
        vtag = {'PASS': 'PASS', 'FAIL': 'FAIL', 'SKIP': 'SKIP'}[verdict]
        rec = metrics.get('recall', '-')
        if isinstance(rec, float):
            rec = f'{rec:.2f}'
        wb = metrics.get('wrong_book', '-')
        if isinstance(wb, float):
            wb = f'{wb:.2f}'
        eff = scope  # effective scope actually searched
        tag = e['query'][:32] + (' [' + ','.join(
            s.replace('handbook2024ru', 'ru') for s in eff) + ']'
            if eff else ' [all]')
        print(f"{tag:42s} | {vtag:6s} {cmp:8s} {rec:>5s} "
              f"{metrics.get('junk', '-'):>4} {wb:>5}")
    decided = counts['PASS'] + counts['FAIL']
    rate = counts['PASS'] / decided if decided else 0.0
    slices = slice_table(rows)
    if not args.quiet:
        print('\n' + format_slices(slices))
    if args.report:
        write_report(Path(args.report), combo, rows, slices, baseline={
            'present': bool(baseline), 'entries': len(baseline),
            'compared': (cmps['SAME'] + cmps['BETTER'] + cmps['REGRESSION']),
            'new': cmps['new'],
            'fingerprint': stored_fp, 'index': fingerprint})
    print(f"\nsummary [{args.mode}/{args.scope}]: "
          f"PASS {counts['PASS']} FAIL {counts['FAIL']} SKIP {counts['SKIP']} "
          f"ERROR {counts['ERROR']} "
          f"| success {counts['PASS']}/{decided} = {rate:.1%} "
          f"| SAME {cmps['SAME']} BETTER {cmps['BETTER']} "
          f"REGRESSION {cmps['REGRESSION']} new {cmps['new']} "
          f"| index {fingerprint}")
    if args.write_baseline:
        combos[combo] = {'mode': args.mode, 'scope': args.scope,
                         'k': 'per-intent' if fn is None else args.k,
                         'fingerprint': fingerprint, 'index': index_desc,
                         'entries': results}
        BASELINE.write_text(json.dumps(
            {'combos': combos}, ensure_ascii=False, indent=1),
            encoding='utf-8')
        print(f'\nbaseline written: {BASELINE} '
              f'(combo={combo}, {len(results)} entries)')
    elif not baseline:
        print('\n(no baseline to compare — first run, use --write-baseline)')
    failed = cmps['REGRESSION'] > 0 or counts['ERROR'] > 0
    if failed and not args.write_baseline:
        sys.exit(1)


if __name__ == '__main__':
    main()
