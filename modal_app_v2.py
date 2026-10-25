"""Modal deployment v2: Claude LLM + Ridge post-processing.

Deploys as a separate app so the original explaining-markets-starter stays live.

    Deploy:    uv run modal deploy modal_app_v2.py
    Dev/local: uv run modal serve modal_app_v2.py
"""

import modal

app = modal.App("explaining-markets-v2")

image = (
    modal.Image.debian_slim()
    .pip_install("fastapi[standard]", "httpx", "anthropic", "pydantic", "yfinance")
    .add_local_python_source("explaining_markets", "predict")
    .add_local_file("analysis/out/ridge_model.json", "/root/analysis/out/ridge_model.json")
)

seen_webhooks = modal.Dict.from_name("em-webhook-dedupe-v2", create_if_missing=True)

secrets = [modal.Secret.from_dotenv(__file__)]


def _claim(webhook_id):
    if not webhook_id:
        return True
    return seen_webhooks.put(webhook_id, "in_flight", skip_if_exists=True)


async def _claim_aio(webhook_id):
    if not webhook_id:
        return True
    return await seen_webhooks.put.aio(webhook_id, "in_flight", skip_if_exists=True)


def _release(webhook_id, submitted):
    if not webhook_id:
        return
    if submitted:
        seen_webhooks[webhook_id] = "done"
    else:
        seen_webhooks.pop(webhook_id, None)


@app.function(image=image, secrets=secrets, timeout=600, retries=0)
def predict_and_submit(event: dict, webhook_id: str | None = None):
    from explaining_markets.client import submit_predictions
    from explaining_markets.config import Config
    from predict import predict

    submitted = False
    try:
        predictions = predict(event)
        submit_predictions(
            event_id=event["event_id"],
            predictions=predictions,
            config=Config.from_env(),
        )
        submitted = True
    except Exception as exc:
        print(f"[ERROR] prediction failed for event {event.get('event_id')}: {exc}")
    finally:
        _release(webhook_id, submitted)


@app.function(image=image, secrets=secrets)
@modal.asgi_app(label="explaining-markets-v2")
def web():
    from fastapi import FastAPI, Request, Response

    from explaining_markets import WebhookVerificationError, verify_webhook
    from explaining_markets.config import Config
    from explaining_markets.event_utils import log_deadline

    api = FastAPI(title="Explaining Markets v2 (Ridge post-processing)")

    @api.get("/")
    def health() -> dict:
        return {"ok": True, "service": "explaining-markets-v2"}

    @api.post("/")
    @api.post("/competition/webhook")
    async def competition_webhook(request: Request) -> Response:
        config = Config.from_env()

        raw_body = await request.body()
        try:
            event = verify_webhook(
                raw_body=raw_body,
                headers=request.headers,
                secret=config.webhook_secret,
            )
        except WebhookVerificationError as exc:
            return Response(content=str(exc), status_code=401)

        webhook_id = event.get("id")
        if not await _claim_aio(webhook_id):
            return Response(status_code=200)

        log_deadline(event)
        await predict_and_submit.spawn.aio(event, webhook_id)
        return Response(status_code=200)

    return api
