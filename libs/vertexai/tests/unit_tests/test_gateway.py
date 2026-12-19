"""Tests for routing `ChatVertexAI` through the LangSmith gateway."""

from __future__ import annotations

import io
import json
from typing import Any

import google.auth
import pytest
import requests
from google.oauth2.credentials import Credentials
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.load import dumpd
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.utils._gateway import langsmith_gateway

from langchain_google_vertexai import ChatVertexAI, VertexAI

MODEL_NAME = "gemini-2.5-flash"
DEFAULT_GATEWAY = "https://gateway.smith.langchain.com"
GATEWAY_KEY = "lsv2-gateway-key"
SERVICE_KEY = "service-key-secret"
_SHORT_PATH = f"publishers/google/models/{MODEL_NAME}"


class _CaptureStart(BaseCallbackHandler):
    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any]] = []

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: Any, **kwargs: Any
    ) -> None:
        self.calls.append((serialized, kwargs))


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LANGSMITH_GATEWAY",
        "LANGSMITH_GATEWAY_API_KEY",
        "LANGSMITH_API_KEY",
        "GOOGLE_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setattr(
        google.auth, "default", lambda **kwargs: pytest.fail("Unexpected ADC lookup")
    )


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[requests.PreparedRequest]:
    captured: list[requests.PreparedRequest] = []

    def send(
        self: requests.Session, request: requests.PreparedRequest, **kwargs: Any
    ) -> requests.Response:
        captured.append(request)
        url = str(request.url)
        body: Any = {
            "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}}]
        }
        if ":countTokens" in url:
            body = {"totalTokens": 1}
        elif ":streamGenerateContent" in url:
            body = [body, body]
        response = requests.Response()
        response.status_code = 200
        response.headers["content-type"] = "application/json"
        response.encoding = "utf-8"
        response.raw = io.BytesIO(json.dumps(body).encode())
        response.url = url
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    return captured


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", GATEWAY_KEY)
    monkeypatch.setenv("GOOGLE_API_KEY", "google")


@pytest.mark.usefixtures("gateway")
async def test_gateway_requests(sent: list[requests.PreparedRequest]) -> None:
    llm = ChatVertexAI(model=MODEL_NAME, transport="grpc")
    assert llm.invoke("hi").content == "ok"
    assert (await llm.ainvoke("hi")).content == "ok"
    assert "".join(str(c.content) for c in llm.stream("hi")) == "okok"
    assert "".join([str(c.content) async for c in llm.astream("hi")]) == "okok"
    for request, operation in zip(
        sent, ["generateContent"] * 2 + ["streamGenerateContent"] * 2, strict=True
    ):
        assert (
            str(request.url).split("?")[0]
            == f"{DEFAULT_GATEWAY}/vertex/v1beta1/{_SHORT_PATH}:{operation}"
        )
        assert request.headers["x-goog-api-key"] == GATEWAY_KEY
        assert "authorization" not in request.headers
    assert llm.project is llm.api_endpoint is None


def test_custom_gateway_with_project(
    monkeypatch: pytest.MonkeyPatch, sent: list[requests.PreparedRequest]
) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "https://gateway.example.com/")
    monkeypatch.setenv("GOOGLE_API_KEY", "google")
    llm = ChatVertexAI(
        model=MODEL_NAME, endpoint_version="v1", project="p", location="europe-west4"
    )
    llm.invoke("hi")
    assert (
        str(sent[0].url).split("?")[0]
        == f"https://gateway.example.com/vertex/v1/projects/p/locations/europe-west4/{_SHORT_PATH}:generateContent"
    )
    assert sent[0].headers["x-goog-api-key"] == "google"


def test_gateway_without_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    with pytest.raises(ValueError, match="LANGSMITH_GATEWAY_API_KEY"):
        ChatVertexAI(model=MODEL_NAME)


@pytest.mark.usefixtures("gateway")
def test_gateway_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "gateway-only")
    default = ChatVertexAI(model=MODEL_NAME)
    assert default.client_options and default.client_options.api_key == "gateway-only"
    monkeypatch.delenv("GOOGLE_API_KEY")
    proxy = "https://proxy.example.com"
    direct = ChatVertexAI(model=MODEL_NAME, project="p", base_url=proxy)
    assert direct.client_options and direct.client_options.api_endpoint == proxy
    assert not direct._via_langsmith_gateway
    google = ChatVertexAI(
        model=MODEL_NAME, project="p", credentials=Credentials(token="t")
    )
    assert not google._via_langsmith_gateway
    monkeypatch.setenv("LANGSMITH_GATEWAY", "false")
    disabled = ChatVertexAI(model=MODEL_NAME, project="p", transport="grpc")
    assert not disabled._via_langsmith_gateway
    assert disabled._effective_transport == "grpc"
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    explicit = ChatVertexAI(model=MODEL_NAME, base_url=f"{DEFAULT_GATEWAY}/vertex")
    assert explicit.client_options and explicit.client_options.api_key == "gateway-only"


async def test_gateway_context(sent: list[requests.PreparedRequest]) -> None:
    with langsmith_gateway(
        api_key=GATEWAY_KEY,
        base_url="https://gateway.test",
        headers={"X-Service-Key": SERVICE_KEY},
    ):
        llm = ChatVertexAI(
            model=MODEL_NAME,
            base_url="https://elsewhere.example.com",
            additional_headers={"x-service-key": "model-value", "X-Other": "kept"},
        )
    callback = _CaptureStart()
    await llm.ainvoke("hi", config={"callbacks": [callback]})
    assert llm.get_num_tokens("hi") == 1
    assert llm.get_num_tokens_from_messages([HumanMessage(content="hi")]) == 1
    assert len(sent) == 3
    for request in sent:
        assert str(request.url).startswith("https://gateway.test/vertex/")
        assert request.headers["x-goog-api-key"] == GATEWAY_KEY
        assert request.headers["x-service-key"] == SERVICE_KEY
        assert request.headers["x-other"] == "kept"
    assert callback.calls
    serialized = json.dumps(
        [callback.calls, dumpd(llm), llm.model_dump(), repr(llm)], default=str
    )
    assert SERVICE_KEY not in serialized
    assert GATEWAY_KEY not in serialized


@pytest.mark.parametrize("field", ["client", "async_client"])
def test_gateway_rejects_injected_clients(field: str) -> None:
    with (
        langsmith_gateway(
            api_key=GATEWAY_KEY,
            base_url="https://gateway.test",
            headers={"X-Service-Key": SERVICE_KEY},
        ),
        pytest.raises(ValueError, match="client"),
    ):
        clients: dict[str, Any] = {field: object()}
        ChatVertexAI(model=MODEL_NAME, **clients)


def test_legacy_llm_ignores_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    llm = VertexAI(model_name=MODEL_NAME, project="my-project")
    assert not llm.client._via_langsmith_gateway
    assert (
        llm.client.client_options.api_endpoint
        == "us-central1-aiplatform.googleapis.com"
    )


@pytest.mark.usefixtures("gateway")
def test_gateway_cache_requires_project_or_full_name() -> None:
    llm = ChatVertexAI(model=MODEL_NAME)
    messages: list[BaseMessage] = [HumanMessage(content="hi")]
    with pytest.raises(ValueError, match="project"):
        llm._prepare_request_gemini(messages, cached_content="abc")
    name = "projects/my-project/locations/us-central1/cachedContents/abc"
    assert (
        llm._prepare_request_gemini(messages, cached_content=name).cached_content
        == name
    )
