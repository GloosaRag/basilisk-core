"""Public-facade ask smoke: a fake provider, no index/models/secrets."""

from basilisk.api import (
    AskRequest,
    Credentials,
    ExecutionContext,
    Ports,
    RagEngine,
)

HITS = [{
    "id": "srd51-p74-0",
    "text": "Grappling uses an Athletics check.",
    "score": 0.9,
    "metadata": {"sourcebook": "srd51", "page": 74,
                 "page_type": "Content", "lang": "en"},
}]


class FakeProvider:
    """The smallest LLMProvider the facade accepts; no network or key."""

    model = "fake"

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return "Grappling uses Athletics. Sources: [srd51, p.74]"


def main() -> None:
    engine = RagEngine(ports=Ports(
        fanout_fn=lambda query, **kw: list(HITS),
        query_lang_detect_fn=lambda query: "en",
    ))
    result = engine.ask(
        AskRequest(query="How does grapple work?", use_intent=False),
        Credentials(),
        provider=FakeProvider(),
        context=ExecutionContext.local(),
    )
    print(result.answer)
    print("citations:", [(c.source_id, c.page_label) for c in result.citations])


if __name__ == "__main__":
    main()
