"""Tests that a Gemini stream cut off before its finish signal raises."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from google.genai.types import (
    BlockedReason,
    Candidate,
    Content,
    FinishReason,
    GenerateContentResponse,
    GenerateContentResponsePromptFeedback,
    Part,
)
from langchain_core.exceptions import IncompleteStreamError
from langchain_core.utils._gateway import langsmith_gateway

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import (
    GoogleInteractionsAPIError,
    GoogleMalformedResponseError,
)
from tests.unit_tests._fake_interactions import (
    _route_fake_interactions,  # noqa: F401  (autouse fixture)
)
from tests.unit_tests.test_interactions_stream import _sse, _wired_llm

MODEL_NAME = "gemini-2.5-flash"
FAKE_API_KEY = "fake-api-key"


def _text(
    text: str, finish_reason: FinishReason | None = None
) -> GenerateContentResponse:
    return GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(role="model", parts=[Part(text=text)]),
                finish_reason=finish_reason,
            )
        ]
    )


TRUNCATED = [_text("Hel"), _text("lo")]
COMPLETE = [_text("Hel"), _text("lo", FinishReason.STOP)]
BLOCKED = [
    GenerateContentResponse(
        prompt_feedback=GenerateContentResponsePromptFeedback(
            block_reason=BlockedReason.SAFETY
        )
    )
]


@contextmanager
def _model(
    responses: list[GenerateContentResponse],
    *,
    streaming: bool = True,
    **kwargs: Any,
) -> Iterator[ChatGoogleGenerativeAI]:
    """Yield a model whose SDK client replays `responses`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=FAKE_API_KEY,
        streaming=streaming,
        **kwargs,
    )
    assert llm.client is not None

    async def _replay() -> AsyncIterator[GenerateContentResponse]:
        for response in responses:
            yield response

    async def _astream(**_: Any) -> AsyncIterator[GenerateContentResponse]:
        return _replay()

    with (
        patch.object(
            llm.client.models,
            "generate_content_stream",
            side_effect=lambda **_: iter(responses),
        ),
        patch.object(
            llm.client.aio.models,
            "generate_content_stream",
            side_effect=_astream,
        ),
        patch.object(
            llm.client.models,
            "generate_content",
            return_value=responses[0],
        ),
        patch.object(
            llm.client.aio.models,
            "generate_content",
            new_callable=AsyncMock,
            return_value=responses[0],
        ),
    ):
        yield llm


def _stream(llm: ChatGoogleGenerativeAI) -> str:
    return "".join(chunk.text for chunk in llm.stream("hi"))


def _invoke(llm: ChatGoogleGenerativeAI) -> str:
    return llm.invoke("hi").text


def _stream_events_v3(llm: ChatGoogleGenerativeAI) -> str:
    return llm.stream_events("hi", version="v3").output.text


async def _astream(llm: ChatGoogleGenerativeAI) -> str:
    return "".join([chunk.text async for chunk in llm.astream("hi")])


async def _ainvoke(llm: ChatGoogleGenerativeAI) -> str:
    return (await llm.ainvoke("hi")).text


def _invoke_non_streaming(llm: ChatGoogleGenerativeAI) -> str:
    return llm.invoke("hi").text


async def _ainvoke_non_streaming(llm: ChatGoogleGenerativeAI) -> str:
    return (await llm.ainvoke("hi")).text


async def _astream_events_v3(llm: ChatGoogleGenerativeAI) -> str:
    stream = await llm.astream_events("hi", version="v3")
    return (await stream).text


_SYNC_CALLS: list[Callable[[ChatGoogleGenerativeAI], str]] = [
    _stream,
    _invoke,
    _stream_events_v3,
]
_ASYNC_CALLS: list[Callable[[ChatGoogleGenerativeAI], Awaitable[str]]] = [
    _astream,
    _ainvoke,
    _astream_events_v3,
]


def _call(
    call: Callable[[ChatGoogleGenerativeAI], str],
    responses: list[GenerateContentResponse],
    **kwargs: Any,
) -> str:
    with _model(responses, **kwargs) as llm:
        return call(llm)


async def _acall(
    call: Callable[[ChatGoogleGenerativeAI], Awaitable[str]],
    responses: list[GenerateContentResponse],
) -> str:
    with _model(responses) as llm:
        return await call(llm)


@pytest.fixture(autouse=True)
def _no_gateway_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGSMITH_GATEWAY", raising=False)


@pytest.mark.parametrize("call", _SYNC_CALLS)
def test_truncated_stream_raises(call: Callable[[ChatGoogleGenerativeAI], str]) -> None:
    with pytest.raises(IncompleteStreamError):
        _call(call, TRUNCATED)


@pytest.mark.parametrize("call", _ASYNC_CALLS)
async def test_truncated_astream_raises(
    call: Callable[[ChatGoogleGenerativeAI], Awaitable[str]],
) -> None:
    with pytest.raises(IncompleteStreamError):
        await _acall(call, TRUNCATED)


@pytest.mark.parametrize("call", _SYNC_CALLS)
def test_complete_stream_passes(call: Callable[[ChatGoogleGenerativeAI], str]) -> None:
    assert _call(call, COMPLETE) == "Hello"


@pytest.mark.parametrize(
    "finish_reason",
    [
        FinishReason.MALFORMED_RESPONSE,
        FinishReason.MALFORMED_FUNCTION_CALL,
    ],
)
async def test_malformed_response_raises_async(
    finish_reason: FinishReason,
) -> None:
    response = [
        GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(role="model", parts=[]),
                    finish_reason=finish_reason,
                )
            ]
        )
    ]

    with pytest.raises(
        GoogleMalformedResponseError,
        match=finish_reason.name,
    ):
        await _acall(_ainvoke, response)


@pytest.mark.parametrize(
    "finish_reason",
    [
        FinishReason.MALFORMED_RESPONSE,
        FinishReason.MALFORMED_FUNCTION_CALL,
    ],
)
def test_malformed_stream_raises_after_final_chunk(
    finish_reason: FinishReason,
) -> None:
    with _model([_text("final content", finish_reason)]) as llm:
        chunks = []

        with pytest.raises(
            GoogleMalformedResponseError,
            match=finish_reason.name,
        ):
            for chunk in llm.stream("hi"):
                chunks.append(chunk)  # noqa: PERF402

        assert "".join(chunk.text for chunk in chunks) == "final content"


@pytest.mark.parametrize(
    "finish_reason",
    [
        FinishReason.MALFORMED_RESPONSE,
        FinishReason.MALFORMED_FUNCTION_CALL,
    ],
)
async def test_malformed_astream_raises_after_final_chunk(
    finish_reason: FinishReason,
) -> None:
    with _model([_text("final content", finish_reason)]) as llm:
        chunks = []

        with pytest.raises(
            GoogleMalformedResponseError,
            match=finish_reason.name,
        ):
            async for chunk in llm.astream("hi"):
                chunks.append(chunk)  # noqa: PERF401

        assert "".join(chunk.text for chunk in chunks) == "final content"


@pytest.mark.parametrize(
    "finish_reason",
    [
        FinishReason.MALFORMED_RESPONSE,
        FinishReason.MALFORMED_FUNCTION_CALL,
    ],
)
def test_malformed_response_raises(
    finish_reason: FinishReason,
) -> None:
    response = [
        GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(role="model", parts=[]),
                    finish_reason=finish_reason,
                )
            ]
        )
    ]

    with pytest.raises(
        GoogleMalformedResponseError,
        match=finish_reason.name,
    ):
        _call(_invoke, response)


@pytest.mark.parametrize(
    "finish_reason",
    [
        FinishReason.MALFORMED_RESPONSE,
        FinishReason.MALFORMED_FUNCTION_CALL,
    ],
)
def test_malformed_response_raises_non_streaming(
    finish_reason: FinishReason,
) -> None:
    response = [
        GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(role="model", parts=[]),
                    finish_reason=finish_reason,
                )
            ]
        )
    ]

    with (
        _model(response, streaming=False) as llm,
        pytest.raises(GoogleMalformedResponseError, match=finish_reason.name),
    ):
        _invoke_non_streaming(llm)


@pytest.mark.parametrize(
    "finish_reason",
    [
        FinishReason.MALFORMED_RESPONSE,
        FinishReason.MALFORMED_FUNCTION_CALL,
    ],
)
async def test_malformed_response_raises_async_non_streaming(
    finish_reason: FinishReason,
) -> None:
    response = [
        GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(role="model", parts=[]),
                    finish_reason=finish_reason,
                )
            ]
        )
    ]

    with (
        _model(response, streaming=False) as llm,
        pytest.raises(GoogleMalformedResponseError, match=finish_reason.name),
    ):
        await _ainvoke_non_streaming(llm)


def test_valid_response_passes_non_streaming() -> None:
    with _model([_text("Hello", FinishReason.STOP)], streaming=False) as llm:
        assert _invoke_non_streaming(llm) == "Hello"


async def test_valid_response_passes_async_non_streaming() -> None:
    with _model([_text("Hello", FinishReason.STOP)], streaming=False) as llm:
        assert await _ainvoke_non_streaming(llm) == "Hello"


@pytest.mark.parametrize("call", _ASYNC_CALLS)
async def test_complete_astream_passes(
    call: Callable[[ChatGoogleGenerativeAI], Awaitable[str]],
) -> None:
    assert await _acall(call, COMPLETE) == "Hello"


@pytest.mark.parametrize("call", _SYNC_CALLS)
def test_blocked_prompt_passes(call: Callable[[ChatGoogleGenerativeAI], str]) -> None:
    assert _call(call, BLOCKED) == ""


@pytest.mark.parametrize("call", _ASYNC_CALLS)
async def test_blocked_prompt_apasses(
    call: Callable[[ChatGoogleGenerativeAI], Awaitable[str]],
) -> None:
    assert await _acall(call, BLOCKED) == ""


def test_partial_message_is_kept_on_error() -> None:
    with pytest.raises(IncompleteStreamError) as exc_info:
        _call(_stream, TRUNCATED)
    assert exc_info.value.raw_message is not None
    assert exc_info.value.raw_message.text == "Hello"


def test_opt_out_returns_partial_reply() -> None:
    assert _call(_stream, TRUNCATED, require_finish_signal=False) == "Hello"


def test_custom_base_url_returns_partial_reply() -> None:
    base_url = "https://proxy.example.com"
    assert _call(_stream, TRUNCATED, base_url=base_url) == "Hello"


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, True),
        ({"base_url": "https://generativelanguage.googleapis.com"}, True),
        ({"base_url": "us-central1-aiplatform.googleapis.com"}, True),
        ({"base_url": {"api_endpoint": "generativelanguage.googleapis.com"}}, True),
        ({"base_url": "https://proxy.example.com"}, False),
        ({"base_url": "https://proxy.example.com/googleapis.com"}, False),
        ({"base_url": {"api_endpoint": "localhost:8080"}}, False),
        ({"require_finish_signal": False}, False),
        (
            {"base_url": "https://proxy.example.com", "require_finish_signal": True},
            True,
        ),
    ],
)
def test_default_is_on_only_for_google_api(
    kwargs: dict[str, Any], expected: bool
) -> None:
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=FAKE_API_KEY, **kwargs
    )
    assert llm._requires_finish_signal() is expected


def test_default_is_on_through_langsmith_gateway() -> None:
    with langsmith_gateway(api_key="lsv2_pt_example"):
        llm = ChatGoogleGenerativeAI(model=MODEL_NAME)
    assert llm.base_url
    assert llm._requires_finish_signal() is True


def test_default_is_on_with_gateway_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key="lsv2_pt_example")
    assert llm.base_url
    assert llm._requires_finish_signal() is True


# --- Interactions API ---

_CREATED: dict[str, Any] = {
    "event_type": "interaction.created",
    "interaction": {"id": "int_1", "status": "in_progress", "model": MODEL_NAME},
}
_TEXT_STEP: list[dict[str, Any]] = [
    {"event_type": "step.start", "index": 0, "step": {"type": "model_output"}},
    {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "Hel"}},
    {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "lo"}},
    {"event_type": "step.stop", "index": 0},
]


def _completed(status: str) -> dict[str, Any]:
    return {
        "event_type": "interaction.completed",
        "interaction": {"id": "int_1", "status": status, "model": MODEL_NAME},
    }


def _interactions_model(events: list[dict[str, Any]], **kwargs: Any) -> Any:
    llm, _, _, _ = _wired_llm([_sse(event) for event in events], **kwargs)
    return llm


@pytest.mark.parametrize(
    "status", ["completed", "incomplete", "requires_action", "requires_continuation"]
)
def test_interactions_finished_stream_passes(status: str) -> None:
    events = [_CREATED, *_TEXT_STEP, _completed(status)]
    assert _stream(_interactions_model(events)) == "Hello"


async def test_interactions_finished_astream_passes() -> None:
    events = [_CREATED, *_TEXT_STEP, _completed("completed")]
    assert await _astream(_interactions_model(events)) == "Hello"


def test_interactions_stream_cut_before_any_status_raises() -> None:
    with pytest.raises(IncompleteStreamError):
        _stream(_interactions_model(_TEXT_STEP))


async def test_interactions_astream_cut_before_any_status_raises() -> None:
    with pytest.raises(IncompleteStreamError):
        await _astream(_interactions_model(_TEXT_STEP))


def test_interactions_stream_cut_while_in_progress_raises() -> None:
    # The stream dropped mid-interaction; there is nothing stored to poll.
    with pytest.raises(GoogleInteractionsAPIError):
        _stream(_interactions_model([_CREATED, *_TEXT_STEP]))
