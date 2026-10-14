"""Retrieval eval harness: one manual command, no LLM calls ($0).

Per dataset entry (evals/golden_qa.json) runs retrieval and checks:
needles hit/rank, min_recall (lists), need_sources (cross-book),
junk count (top-k hits with page_type != Content).
Entries with expected_behavior abstain / no-crash are SKIP/PASS here
(answer-harness territory, not retrieval).

Run: uv run python evals/run.py [--mode hyb|vec|per-book] [--k 5]
       uv run python evals/run.py --write-baseline   # record last-green
Reruns compare against evals/baseline.json: SAME / BETTER / REGRESSION.
Exit code is always 0 (human reads the table; gate-ready later).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, 'src')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET = PROJECT_ROOT / 'evals' / 'golden_qa.json'
BASELINE = PROJECT_ROOT / 'evals' / 'baseline.json'

ANSWER_LEVEL = {'abstain'}  # checked by the answer harness, skipped here


def check_entry(entry, hits):
    """Return (verdict, metrics). Metrics feed the baseline compare."""
    behavior = entry.get('expected_behavior', 'answer')
    if entry.get('type') == 'garbage':
        return 'PASS', {'completed': True}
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
    return verdict, metrics


def compare(old, new):
    """Per-metric direction-aware compare. Returns SAME/BETTER/REGRESSION."""
    worse = better = False
    for k, v in new.items():
        if k not in old or old[k] is None and v is None:
            continue
        o = old[k]
        if k in ('junk', 'first_rank'):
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


def main() -> None:
    parser = argparse.ArgumentParser(description='RAG retrieval eval.')
    parser.add_argument('--mode', default='hyb', choices=['hyb', 'vec', 'per-book'])
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--write-baseline', action='store_true')
    args = parser.parse_args()

    from ragout.retrieve import hybrid_search, per_book_search, search

    fns = {'hyb': hybrid_search, 'vec': search, 'per-book': per_book_search}
    fn = fns[args.mode]
    dataset = json.loads(DATASET.read_text(encoding='utf-8'))
    stored = json.loads(BASELINE.read_text(encoding='utf-8')) if (
        BASELINE.exists() and not args.write_baseline) else {}
    # Baseline is mode-specific (vec/hyb/per-book rank differently).
    baseline, base_mode = stored.get('entries', {}), stored.get('mode')
    if base_mode and base_mode != args.mode:
        print(f'(baseline recorded under mode={base_mode}, '
              f'comparing anyway)\n')
        baseline = {}

    results = {}
    print(f"mode={args.mode} entries={len(dataset)}\n"
          f"{'query [scope]':42s} | verdict  compare   recall junk")
    for e in dataset:
        k = e.get('k', args.k)
        scope = e.get('sourcebooks')  # None = all books (NotebookLM-style)
        hits = fn(e['query'], k=k, system=e.get('system', 'dnd-5e'),
                  sourcebooks=scope)
        verdict, metrics = check_entry(e, hits)
        results[e['query']] = metrics
        cmp = ''
        if e['query'] in baseline and verdict not in ('SKIP',):
            cmp = compare(baseline[e['query']], metrics)
        vtag = {'PASS': 'PASS', 'FAIL': 'FAIL', 'SKIP': 'SKIP'}[verdict]
        rec = metrics.get('recall', '-')
        if isinstance(rec, float):
            rec = f'{rec:.2f}'
        tag = e['query'][:32] + (' [' + ','.join(
            s.replace('handbook2024ru', 'ru') for s in scope) + ']'
            if scope else ' [all]')
        print(f"{tag:42s} | {vtag:6s} {cmp:8s} {rec:>5s} "
              f"{metrics.get('junk', '-')}")
    if args.write_baseline:
        BASELINE.write_text(json.dumps(
            {'mode': args.mode, 'entries': results},
            ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'\nbaseline written: {BASELINE} '
              f'(mode={args.mode}, {len(results)} entries)')
    elif not baseline:
        print('\n(no baseline to compare — first run, use --write-baseline)')


if __name__ == '__main__':
    main()
