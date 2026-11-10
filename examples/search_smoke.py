"""Public-facade search smoke: fake retrieval, no index/models/secrets."""

from basilisk.api import ExecutionContext, Ports, RagEngine, SearchRequest

HITS = [{
    "id": "srd51-p74-0",
    "text": "Grappling uses an Athletics check.",
    "score": 0.9,
    "metadata": {"sourcebook": "srd51", "page": 74,
                 "page_type": "Content", "lang": "en"},
}]


def main() -> None:
    engine = RagEngine(ports=Ports(
        fanout_fn=lambda query, **kw: list(HITS),
        query_lang_detect_fn=lambda query: "en",
    ))
    result = engine.search(
        SearchRequest(query="How does grapple work?", use_intent=False),
        context=ExecutionContext.local(),
    )
    print(f"{result.domain}: {len(result.hits)} hit(s)")
    for hit in result.hits:
        print(f"- {hit.source} p.{hit.page}: {hit.text}")


if __name__ == "__main__":
    main()
