# Python SDK

Install the SDK with `python -m pip install -e ".[app]"` for HTTP use. For local inference, add `ml,tables` to the extras. The client is part of the installable `contextpilot` package.

## HTTP

```python
from contextpilot.sdk import HTTPClient

with HTTPClient() as client:
    image = client.upload("data/samples/images/revenue.png")
    table = client.upload("data/samples/application_ledger.csv")
    request = {
        "query": "sum revenue",
        "uploads": [
            {"id": image["id"], "caption": "Quarterly revenue chart"},
            {"id": table["id"]},
        ],
        "options": {"strategy": "automatic", "token_budget": 128},
    }
    optimized = client.optimize(request)
    print(optimized["result"]["selected_tables"])
    # client.generate(request) includes provider usage or a provider error.
    # client.compare(request) waits for both baseline and optimized reports.
```

Use `start_comparison`, `job`, and `cancel_job` to manage a job directly. `ContextPilotError` includes a stable error code and, when available, the HTTP request ID.

`HTTPClient.upload("report.pdf")` and `HTTPClient.upload("memo.docx")` use the same upload contract. Read `preview["tables"]` for generated table IDs and attach the returned parent upload IDs to the request.

## In process

```python
from contextpilot.multimodal_schemas import ImageInput, MultimodalOptimizationRequest
from contextpilot.preprocessing.table_loader import load_table
from contextpilot.sdk import LocalClient

client = LocalClient()
request = MultimodalOptimizationRequest(
    query="sum revenue",
    context="The source ledger uses cash basis accounting.",
    images=[ImageInput(image_id="chart", path="data/samples/images/revenue.png")],
    tables=[load_table("data/samples/application_ledger.csv")],
    strategy="fixed",
    token_budget=128,
)
result, trace = client.optimize(request)
print(result.build_llm_context())
```

Call `generate` or `compare` to use the configured provider. Inject a provider or a preconfigured engine through the constructor. Direct local SDK calls may use trusted local paths. HTTP calls accept upload IDs.
