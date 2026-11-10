# Public-facade examples

Both scripts import only `basilisk.api` and use fake `Ports` plus a fake
provider. They need **no index, no models, no network and no secrets**:

```bash
uv run python examples/search_smoke.py
uv run python examples/ask_smoke.py
```

`tests/test_public_api_examples.py` runs them and checks that the example
imports stay on the public facade. For a real index, see
[`docs/public-api.md`](../docs/public-api.md) and the README quickstart.
