"""Tests that `langsmith_gateway` headers reach the gateway and nowhere else."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.load import dumpd
from langchain_core.utils._gateway import langsmith_gateway

from langchain_google_genai import ChatGoogleGenerativeAI

MODEL_NAME = "gemini-2.5-flash"
GATEWAY_URL = "https://gateway.test"
SERVICE_KEY = "service-key-secret"


class _CaptureStart(BaseCallbackHandler):
    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any]] = []

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: Any, **kwargs: Any
    ) -> None:
        self.calls.append((serialized, kwargs))


def _response(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/interactions"):
        body: dict[str, Any] = {
            "id": "int_1",
            "model": MODEL_NAME,
            "status": "completed",
            "steps": [
                {"type": "model_output", "content": [{"type": "text", "text": "ok"}]}
            ],
        }
    else:
        body = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "ok"}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
        }
    return httpx.Response(200, json=body, request=request)


@pytest.fixture
def requests_sent() -> list[httpx.Request]:
    return []


def _model(requests_sent: list[httpx.Request], **kwargs: Any) -> Any:
    def handle(request: httpx.Request) -> httpx.Response:
        requests_sent.append(request)
        return _response(request)

    kwargs.setdefault("google_api_key", "provider-key")
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        client_args={"transport": httpx.MockTransport(handle)},
        **kwargs,
    )


@pytest.mark.parametrize("use_interactions_api", [False, True])
@pytest.mark.parametrize("async_call", [False, True])
async def test_gateway_headers_sent_inside_context(
    requests_sent: list[httpx.Request], *, use_interactions_api: bool, async_call: bool
) -> None:
    with langsmith_gateway(
        api_key="gateway-key",
        base_url=GATEWAY_URL,
        headers={"X-Service-Key": SERVICE_KEY},
    ):
        llm = _model(requests_sent, use_interactions_api=use_interactions_api)
    # Headers are captured at construction, so they apply after the context exits.
    if async_call:
        await llm.ainvoke("hi")
    else:
        llm.invoke("hi")

    request = requests_sent[-1]
    assert str(request.url).startswith(f"{GATEWAY_URL}/gemini/")
    assert request.headers["x-service-key"] == SERVICE_KEY
    assert request.headers["x-goog-api-key"] == "gateway-key"


@pytest.mark.parametrize("use_interactions_api", [False, True])
def test_no_gateway_headers_outside_context(
    requests_sent: list[httpx.Request], *, use_interactions_api: bool
) -> None:
    with langsmith_gateway(
        api_key="gateway-key",
        base_url=GATEWAY_URL,
        headers={"X-Service-Key": SERVICE_KEY},
    ):
        pass
    llm = _model(requests_sent, use_interactions_api=use_interactions_api)
    llm.invoke("hi")

    assert "x-service-key" not in requests_sent[-1].headers
    assert llm._langsmith_gateway_headers == {}


@pytest.mark.parametrize("use_interactions_api", [False, True])
def test_gateway_headers_win_over_model_and_call_headers(
    requests_sent: list[httpx.Request], *, use_interactions_api: bool
) -> None:
    with langsmith_gateway(
        api_key="gateway-key",
        base_url=GATEWAY_URL,
        headers={"X-Service-Key": SERVICE_KEY},
    ):
        llm = _model(
            requests_sent,
            use_interactions_api=use_interactions_api,
            additional_headers={"x-service-key": "model-value", "X-Other": "kept"},
        )
    llm.invoke(
        "hi",
        http_options={"headers": {"X-SERVICE-KEY": "call-value", "X-Call": "kept"}},
    )

    request = requests_sent[-1]
    assert request.headers.get_list("x-service-key") == [SERVICE_KEY]
    assert request.headers["x-other"] == "kept"
    assert request.headers["x-call"] == "kept"


def test_interactions_extra_headers_cannot_override_gateway_headers(
    requests_sent: list[httpx.Request],
) -> None:
    with langsmith_gateway(
        api_key="gateway-key",
        base_url=GATEWAY_URL,
        headers={"X-Service-Key": SERVICE_KEY},
    ):
        llm = _model(requests_sent, use_interactions_api=True)
    llm.invoke("hi", extra_headers={"x-service-key": "call-value"})

    assert requests_sent[-1].headers.get_list("x-service-key") == [SERVICE_KEY]


def test_gateway_headers_not_sent_to_vertex() -> None:
    with langsmith_gateway(
        api_key="gateway-key",
        base_url=GATEWAY_URL,
        headers={"X-Service-Key": SERVICE_KEY},
    ):
        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            vertexai=True,
            project="test-project",
            location="us-central1",
            google_api_key="provider-key",
        )
    assert llm._langsmith_gateway_headers is None
    assert llm.client is not None
    headers = llm.client._api_client._http_options.headers or {}
    assert "X-Service-Key" not in headers


def test_gateway_headers_not_serialized_or_traced(
    requests_sent: list[httpx.Request],
) -> None:
    with langsmith_gateway(
        api_key="gateway-key",
        base_url=GATEWAY_URL,
        headers={"X-Service-Key": SERVICE_KEY},
    ):
        llm = _model(requests_sent)
    callback = _CaptureStart()
    llm.invoke("hi", config={"callbacks": [callback]})

    assert requests_sent[-1].headers["x-service-key"] == SERVICE_KEY
    traced = json.dumps(callback.calls, default=str)
    assert SERVICE_KEY not in traced
    assert SERVICE_KEY not in json.dumps(dumpd(llm))
    assert SERVICE_KEY not in repr(llm)
    assert SERVICE_KEY not in json.dumps(llm.model_dump(), default=str)
