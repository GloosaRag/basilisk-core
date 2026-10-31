# Generated source guide — P03.M03.S02.T03

`RagEngine.source_summary` builds a generated navigation aid for one currently
readable source version. It never adds that summary to retrieval, citations,
embedding/BM25 input or another question's answer context. Existing search,
ask and briefing contracts remain unchanged. Core exposes no HTTP/UI endpoint;
backend/frontend integration and package pin changes are separate work.

```python
from basilisk.api import SourceSummaryRequest

result = engine.source_summary(
    SourceSummaryRequest(source_id=document.doc_id, answer_lang="en"),
    credentials=credentials, context=authorized_context,
)
if result.status == "available":
    # Render as generated navigation, with its original-source references.
    render_generated_guide(result.text, result.topics, result.references)
else:
    render_no_summary(result.reason)
```

The scope comes exclusively from `ExecutionContext`; a request source ID
cannot expand it. Library/public and private notebook versions use the same
lease/version/epoch/read checks. A navigation aid requires read permission,
not export permission. Exact current evidence filters and ACL are checked
before generation and before every available/unavailable/cache response.
Unknown/unversioned or inaccessible sources cannot create a guide; existing
typed scope/access/index errors remain errors, not wider corpus fallback.

`generated=true`, `source_version`, `model` and versioned prompt identify the
guide. References resolve to original raw chunks and include current source
version/locators/quotes. `topics` are bounded source `section_path` labels,
explicitly `topics_origin=source_metadata`; missing labels yield an empty
list. The summary body itself also asks the provider to cover the main topics.

`unavailable` always has `text=None`, no references/topics and a fixed reason:
insufficient text, source domain unavailable, provider unavailable/failed or
unverified output. Fewer than200 raw characters after filtering/context packing,
missing credentials/provider, empty/refused/uncited/invalid-citation output or
over4000 output characters do not produce an invented summary. Provider error
details and credentials never enter that result. Normal UI should show absence.

The summary reuses existing `llm.answer`, canonical briefing spread, grounding
prompt, context packing and citation resolution. Citation membership is checked;
**factual entailment and every claim's support are not verified**. A valid
marker alone is not proof of truth. The generated guide must never replace
raw evidence when answering a question or resolving a rule.

## Cache, limits and invalidation

Each engine keeps at most32 results in memory with single flight per key;
there is no persistent summary store. Scope, exact authorized input signature,
source version/epoch, request, model/provider type and prompt identity partition
the key. A new version or changed policy/input cannot return the old guide.
Current permissions are checked even on a hit; returned nested results are
deep copies. Failed/invalid generation is not cached. Backend storage of guides
would need equivalent version/scope/read validation; this method grants no
export, publication or permanent access right.

Default8/max16 passages, further capped by `ExecutionBudget.max_k` (an explicit
excess is a scope error); at most2048 context tokens, one provider call with
max512 output tokens and timeout<=15s/remaining caller deadline. The whole
operation has a15s child deadline and checks cancellation before publication.
Native SDKs receive those limits. Arbitrary custom Python providers must honor
the generate contract; they are not forcibly terminated, and single-flight
waiters depend on the active provider honoring its timeout. Existing backend
worker admission, rate/spend limits and async UI flows remain backend concerns.

No provider or keys are chosen from hidden global credentials. A caller may
explicitly supply an `LLMProvider`; otherwise request-scoped Gemini/Groq
credentials are required. Existing provider contracts and imports remain valid.

## Actual verification

[Synthetic numeric/API evidence](reports/source-summary.json), runnable
`scripts/verify_source_summary.py --output-root /private/guide-qualification`.
It uses a new private root outside repo, real CPU E5 TXT upload/search and an
explicit deterministic extractive provider that selects a sentence from the
actual received passage. The available example is labelled with that algorithm,
not attributed to a hosted LLM. Versioned raw references, repeat-cache use,
foreign tenant denial, cached ACL revocation and no summary-in-retrieval pass.

The same run also executed pinned local google/flan-t5-small inference:
one call,9 generated sequence tokens, returned `unavailable/unverified_output`
because output supplied no valid references. No citation was added to pretend
the model passed. Model weights were already cached from the earlier experiment;
no hosted call or paid usage. Hosted-provider quality is unqualified.

Fourteen new regression tests cover same-ID version replacement, public vs
private scope, revoked membership/policy, deletion during generation, cached
copies, concurrency, source grants, cancellation, SDK token/time budgets,
execution passage budget, invalid references/refusal/error redaction and honest
missing summary. No old tests or baseline changed. Full/golden gate results
and independent review are in the task verification record.
