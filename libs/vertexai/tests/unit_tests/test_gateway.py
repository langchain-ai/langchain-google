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

_TEXT_RESPONSE = {
    "candidates": [
        {
            "content": {"role": "model", "parts": [{"text": "ok"}]},
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
}
_TOOL_RESPONSE = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [
                    {"functionCall": {"name": "get_weather", "args": {"city": "SF"}}}
                ],
            },
            "finishReason": "STOP",
        }
    ]
}


class _Sent:
    """A request captured at the HTTP layer."""

    def __init__(self, method: str, url: str, headers: dict, body: Any) -> None:
        self.method = method
        self.url = url
        self.headers = {k.lower(): v for k, v in headers.items()}
        self.body: dict[str, Any] = json.loads(body) if body else {}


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


@pytest.fixture
def no_adc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if anything falls back to Application Default Credentials."""

    def _fail(*args: Any, **kwargs: Any) -> Any:
        msg = "google.auth.default() must not be called through the gateway"
        raise AssertionError(msg)

    monkeypatch.setattr(google.auth, "default", _fail)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[_Sent]:
    """Capture requests made by the REST transport and answer with Gemini JSON."""
    captured: list[_Sent] = []

    def fake_request(
        self: requests.Session, method: str, url: str, *args: Any, **kwargs: Any
    ) -> requests.Response:
        request = _Sent(method, url, dict(kwargs.get("headers") or {}), kwargs["data"])
        captured.append(request)
        body: Any = _TOOL_RESPONSE if request.body.get("tools") else _TEXT_RESPONSE
        if ":countTokens" in url:
            body = {"totalTokens": 1}
        if ":streamGenerateContent" in url:
            body = [body, body]
        response = requests.Response()
        response.status_code = 200
        response.headers["content-type"] = "application/json"
        response.encoding = "utf-8"
        response.raw = io.BytesIO(json.dumps(body).encode())
        response.url = url
        return response

    monkeypatch.setattr(requests.Session, "request", fake_request)
    return captured


def _enable_gateway(monkeypatch: pytest.MonkeyPatch, value: str = "true") -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", value)
    monkeypatch.setenv("LANGSMITH_API_KEY", GATEWAY_KEY)


@pytest.mark.usefixtures("no_adc")
def test_invoke_through_gateway_without_project_or_adc(
    monkeypatch: pytest.MonkeyPatch, sent: list[_Sent]
) -> None:
    _enable_gateway(monkeypatch)
    llm = ChatVertexAI(model=MODEL_NAME, transport="grpc")

    assert llm.invoke("hi").content == "ok"

    request = sent[-1]
    assert request.url == (
        f"{DEFAULT_GATEWAY}/vertex/v1beta1/{_SHORT_PATH}:generateContent"
    )
    assert request.headers["x-goog-api-key"] == GATEWAY_KEY
    assert "authorization" not in request.headers
    assert llm.project is None
    assert llm.api_endpoint is None


@pytest.mark.usefixtures("no_adc")
def test_custom_gateway_url_and_v1(
    monkeypatch: pytest.MonkeyPatch, sent: list[_Sent]
) -> None:
    _enable_gateway(monkeypatch, "https://gateway.example.com/")
    llm = ChatVertexAI(model=MODEL_NAME, endpoint_version="v1")

    llm.invoke("hi")

    assert sent[-1].url == (
        f"https://gateway.example.com/vertex/v1/{_SHORT_PATH}:generateContent"
    )


@pytest.mark.usefixtures("no_adc")
def test_explicit_project_uses_long_path(
    monkeypatch: pytest.MonkeyPatch, sent: list[_Sent]
) -> None:
    _enable_gateway(monkeypatch)
    llm = ChatVertexAI(model=MODEL_NAME, project="my-project", location="europe-west4")

    llm.invoke("hi")

    assert sent[-1].url == (
        f"{DEFAULT_GATEWAY}/vertex/v1beta1/projects/my-project/locations/"
        f"europe-west4/{_SHORT_PATH}:generateContent"
    )


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        (
            {
                "LANGSMITH_GATEWAY_API_KEY": "gateway",
                "LANGSMITH_API_KEY": "langsmith",
                "GOOGLE_API_KEY": "google",
            },
            "gateway",
        ),
        ({"LANGSMITH_API_KEY": "langsmith", "GOOGLE_API_KEY": "google"}, "langsmith"),
        ({"GOOGLE_API_KEY": "google"}, "google"),
    ],
)
def test_gateway_key_precedence(
    monkeypatch: pytest.MonkeyPatch,
    sent: list[_Sent],
    env: dict[str, str],
    expected: str,
) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "1")
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    ChatVertexAI(model=MODEL_NAME).invoke("hi")

    assert sent[-1].headers["x-goog-api-key"] == expected


def test_gateway_without_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    with pytest.raises(ValueError, match="LANGSMITH_GATEWAY_API_KEY"):
        ChatVertexAI(model=MODEL_NAME)


@pytest.mark.usefixtures("no_adc")
def test_stream_through_gateway(
    monkeypatch: pytest.MonkeyPatch, sent: list[_Sent]
) -> None:
    _enable_gateway(monkeypatch)
    llm = ChatVertexAI(model=MODEL_NAME)

    chunks = list(llm.stream("hi"))

    assert "".join(str(chunk.content) for chunk in chunks) == "okok"
    assert sent[-1].url.startswith(
        f"{DEFAULT_GATEWAY}/vertex/v1beta1/{_SHORT_PATH}:streamGenerateContent"
    )
    assert sent[-1].headers["x-goog-api-key"] == GATEWAY_KEY


@pytest.mark.usefixtures("no_adc")
def test_tool_call_through_gateway(
    monkeypatch: pytest.MonkeyPatch, sent: list[_Sent]
) -> None:
    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        return "sunny"

    _enable_gateway(monkeypatch)
    llm = ChatVertexAI(model=MODEL_NAME).bind_tools([get_weather])

    message = llm.invoke("weather in SF?")

    declarations = sent[-1].body["tools"][0]["functionDeclarations"]
    assert declarations[0]["name"] == "get_weather"
    assert message.tool_calls[0]["name"] == "get_weather"
    assert message.tool_calls[0]["args"] == {"city": "SF"}


@pytest.mark.usefixtures("no_adc")
async def test_async_invoke_and_stream_through_gateway(
    monkeypatch: pytest.MonkeyPatch, sent: list[_Sent]
) -> None:
    _enable_gateway(monkeypatch)
    llm = ChatVertexAI(model=MODEL_NAME)

    assert (await llm.ainvoke("hi")).content == "ok"
    assert sent[-1].url.endswith(f"/vertex/v1beta1/{_SHORT_PATH}:generateContent")

    chunks = [chunk async for chunk in llm.astream("hi")]
    assert "".join(str(chunk.content) for chunk in chunks) == "okok"
    assert ":streamGenerateContent" in sent[-1].url
    assert all(r.headers["x-goog-api-key"] == GATEWAY_KEY for r in sent)


@pytest.mark.parametrize("value", [None, "", "false", "0", "no"])
def test_gateway_disabled_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is not None:
        monkeypatch.setenv("LANGSMITH_GATEWAY", value)
    monkeypatch.setenv("LANGSMITH_API_KEY", GATEWAY_KEY)
    monkeypatch.setenv("GOOGLE_API_KEY", "google")

    llm = ChatVertexAI(model=MODEL_NAME, project="my-project", transport="grpc")

    assert not llm._via_langsmith_gateway
    assert llm.client_options is not None
    assert llm.client_options.api_key is None
    assert llm.client_options.api_endpoint == "us-central1-aiplatform.googleapis.com"
    assert llm._effective_transport == "grpc"
    assert llm.full_model_name == (
        f"projects/my-project/locations/us-central1/{_SHORT_PATH}"
    )


def test_explicit_base_url_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_gateway(monkeypatch)

    llm = ChatVertexAI(
        model=MODEL_NAME, project="my-project", base_url="https://proxy.example.com"
    )

    assert not llm._via_langsmith_gateway
    assert llm.client_options is not None
    assert llm.client_options.api_endpoint == "https://proxy.example.com"
    assert llm.client_options.api_key is None


def test_explicit_base_url_on_gateway_gets_gateway_key(
    monkeypatch: pytest.MonkeyPatch, sent: list[_Sent]
) -> None:
    _enable_gateway(monkeypatch)
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "gateway-only")

    llm = ChatVertexAI(model=MODEL_NAME, base_url=f"{DEFAULT_GATEWAY}/vertex")
    llm.invoke("hi")

    assert sent[-1].url.startswith(f"{DEFAULT_GATEWAY}/vertex/v1beta1/")
    assert sent[-1].headers["x-goog-api-key"] == "gateway-only"


def test_explicit_credentials_win(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_gateway(monkeypatch)

    llm = ChatVertexAI(
        model=MODEL_NAME, project="my-project", credentials=Credentials(token="t")
    )

    assert not llm._via_langsmith_gateway
    assert llm.client_options is not None
    assert llm.client_options.api_endpoint == "us-central1-aiplatform.googleapis.com"


@pytest.mark.usefixtures("no_adc")
def test_gateway_key_not_serialized_or_traced(
    monkeypatch: pytest.MonkeyPatch, sent: list[_Sent]
) -> None:
    _enable_gateway(monkeypatch)
    llm = ChatVertexAI(model=MODEL_NAME)
    callback = _CaptureStart()

    llm.invoke("hi", config={"callbacks": [callback]})

    assert sent[-1].headers["x-goog-api-key"] == GATEWAY_KEY
    assert GATEWAY_KEY not in json.dumps(callback.calls, default=str)
    assert GATEWAY_KEY not in json.dumps(dumpd(llm))
    assert GATEWAY_KEY not in repr(llm)
    assert DEFAULT_GATEWAY not in json.dumps(dumpd(llm))


@pytest.mark.usefixtures("no_adc")
@pytest.mark.parametrize("async_call", [False, True])
async def test_context_headers_sent_and_win(
    sent: list[_Sent], *, async_call: bool
) -> None:
    with langsmith_gateway(
        api_key="context-key",
        base_url="https://gateway.test",
        headers={"X-Service-Key": SERVICE_KEY},
    ):
        llm = ChatVertexAI(
            model=MODEL_NAME,
            base_url="https://elsewhere.example.com",
            additional_headers={"x-service-key": "model-value", "X-Other": "kept"},
        )
    # Headers are captured at construction, so they apply after the context exits.
    if async_call:
        await llm.ainvoke("hi")
    else:
        llm.invoke("hi")

    request = sent[-1]
    assert request.url.startswith("https://gateway.test/vertex/v1beta1/")
    assert request.headers["x-goog-api-key"] == "context-key"
    assert request.headers["x-service-key"] == SERVICE_KEY
    assert request.headers["x-other"] == "kept"


def test_no_context_headers_outside_context(sent: list[_Sent]) -> None:
    with langsmith_gateway(
        api_key="context-key",
        base_url="https://gateway.test",
        headers={"X-Service-Key": SERVICE_KEY},
    ):
        pass

    llm = ChatVertexAI(model=MODEL_NAME, project="my-project")

    assert llm._langsmith_gateway_headers == {}
    assert not llm._via_langsmith_gateway


@pytest.mark.usefixtures("no_adc")
def test_context_headers_not_serialized_or_traced(sent: list[_Sent]) -> None:
    with langsmith_gateway(
        api_key="context-key",
        base_url="https://gateway.test",
        headers={"X-Service-Key": SERVICE_KEY},
    ):
        llm = ChatVertexAI(model=MODEL_NAME)
    callback = _CaptureStart()

    llm.invoke("hi", config={"callbacks": [callback]})

    assert sent[-1].headers["x-service-key"] == SERVICE_KEY
    assert SERVICE_KEY not in json.dumps(callback.calls, default=str)
    assert SERVICE_KEY not in json.dumps(dumpd(llm))
    assert SERVICE_KEY not in repr(llm)
    assert SERVICE_KEY not in json.dumps(llm.model_dump(), default=str)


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


def test_gateway_cache_requires_project_or_full_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_gateway(monkeypatch)
    llm = ChatVertexAI(model=MODEL_NAME)
    messages: list[BaseMessage] = [HumanMessage(content="hi")]
    with pytest.raises(ValueError, match="project"):
        llm._prepare_request_gemini(messages, cached_content="abc")
    name = "projects/my-project/locations/us-central1/cachedContents/abc"
    assert (
        llm._prepare_request_gemini(messages, cached_content=name).cached_content
        == name
    )


def test_gateway_token_counts_include_context_headers(sent: list[_Sent]) -> None:
    with langsmith_gateway(
        api_key=GATEWAY_KEY,
        base_url="https://gateway.test",
        headers={"X-Service-Key": SERVICE_KEY},
    ):
        llm = ChatVertexAI(model=MODEL_NAME)
    assert llm.get_num_tokens("hi") == 1
    assert llm.get_num_tokens_from_messages([HumanMessage(content="hi")]) == 1
    assert len(sent) == 2
    assert all(request.headers["x-service-key"] == SERVICE_KEY for request in sent)
