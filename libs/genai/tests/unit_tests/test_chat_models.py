"""Test chat model integration."""

import asyncio
import base64
import json
import logging
import os
import warnings
import weakref
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, cast
from unittest.mock import ANY, AsyncMock, Mock, patch

import pytest
from google.genai.errors import ClientError, ServerError
from google.genai.types import (
    Blob,
    Candidate,
    Content,
    FinishReason,
    FunctionCall,
    FunctionResponse,
    GenerateContentResponse,
    GenerateContentResponseUsageMetadata,
    HttpOptions,
    HttpRetryOptions,
    Language,
    MediaProcessing,
    MultiSpeakerVoiceConfig,
    Part,
    PrebuiltVoiceConfig,
    SpeakerVoiceConfig,
    SpeechConfig,
    ThinkingConfig,
    ThinkingLevel,
    ToolCall,
    ToolResponse,
    VoiceConfig,
)
from google.genai.types import (
    Outcome as CodeExecutionResultOutcome,
)
from google.protobuf.struct_pb2 import Struct
from langchain_core._api import LangChainBetaWarning
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAPIError,
    ModelAuthenticationError,
    ModelError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    OutputParserException,
)
from langchain_core.load import dumps, loads
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    FunctionMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages import content as types
from langchain_core.messages.ai import UsageMetadata, add_usage
from langchain_core.messages.block_translators.google_genai import (
    _convert_to_v1_from_genai,
)
from langchain_core.messages.tool import tool_call as create_tool_call
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from pydantic import BaseModel, Field, SecretStr
from pydantic_core._pydantic_core import ValidationError

from langchain_google_genai import (
    HarmBlockThreshold,
    HarmCategory,
    Modality,
    __version__,
)
from langchain_google_genai._compat import (
    _convert_from_v1_to_generativelanguage_v1beta,
)
from langchain_google_genai.chat_models import (
    _FUNCTION_CALL_THOUGHT_SIGNATURES_MAP_KEY,
    DUMMY_THOUGHT_SIGNATURE,
    ChatGoogleGenerativeAI,
    ChatGoogleGenerativeAIError,
    GoogleContextOverflowError,
    _ClientCleanup,
    _convert_to_parts,
    _convert_tool_message_to_parts,
    _finish_reason_fields,
    _get_ai_message_tool_messages_parts,
    _get_default_model_profile,
    _handle_client_error,
    _handle_server_error,
    _is_gemini_3_or_later,
    _is_gemini_25_model,
    _is_rerouted_gemini_25_model,
    _merge_http_options,
    _parse_chat_history,
    _parse_response_candidate,
    _response_to_result,
    _uses_fixed_sampling_and_disallows_prefill,
    _validate_video_metadata,
)

MODEL_NAME = "gemini-3.5-flash"

FAKE_API_KEY = "fake-api-key"

SMALL_VIEWABLE_BASE64_IMAGE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAIAQMAAAD+wSzIAAAABlBMVEX///+/v7+jQ3Y5AAAADklEQVQI12P4AIX8EAgALgAD/aNpbtEAAAAASUVORK5CYII="  # noqa: E501


def test_integration_initialization() -> None:
    """Test chat model initialization."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        top_k=2,
        top_p=1,
        temperature=0.7,
        n=2,
    )
    ls_params = llm._get_ls_params()
    assert ls_params == {
        "ls_provider": "google_genai",
        "ls_model_name": MODEL_NAME,
        "ls_model_type": "chat",
        "ls_temperature": 0.7,
    }
    assert llm.metadata is not None
    assert llm.metadata["lc_versions"]["langchain-google-genai"] == __version__

    # Ensure temperature is propagated to request config
    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.temperature == 0.7

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        max_output_tokens=10,
    )
    ls_params = llm._get_ls_params()
    assert ls_params == {
        "ls_provider": "google_genai",
        "ls_model_name": MODEL_NAME,
        "ls_model_type": "chat",
        "ls_temperature": None,
        "ls_max_tokens": 10,
    }

    # Ensure temperature is propagated to request config
    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert getattr(config, "temperature", None) is None
    assert config.max_output_tokens == 10

    ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=SecretStr(FAKE_API_KEY),
        top_k=2,
        top_p=1,
        temperature=0.7,
    )

    # test initialization with an invalid argument to check warning
    with patch("langchain_google_genai.chat_models.logger.warning") as mock_warning:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            llm = ChatGoogleGenerativeAI(
                model=MODEL_NAME,
                google_api_key=SecretStr(FAKE_API_KEY),
                safety_setting={
                    "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_LOW_AND_ABOVE"
                },  # Invalid arg
            )
        assert llm.model == f"{MODEL_NAME}"
        mock_warning.assert_called_once()
        call_args = mock_warning.call_args[0][0]
        assert "Unexpected argument 'safety_setting'" in call_args
        assert "Did you mean: 'safety_settings'?" in call_args


@pytest.mark.parametrize("response_metadata", [{}, {"output_version": "v1"}])
@pytest.mark.parametrize("vertexai", [False, True])
def test_empty_ai_message_content_is_normalized_for_vertex(
    response_metadata: dict[str, str], vertexai: bool
) -> None:
    """Test empty AI content lists never produce a partless model turn."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        project="test-project" if vertexai else None,
        vertexai=vertexai,
    )
    messages = [
        HumanMessage(content="Hello"),
        AIMessage(content=[], response_metadata=response_metadata),
        HumanMessage(content="What is your name?"),
    ]

    request = llm._prepare_request(messages)

    empty_ai_content = request["contents"][1]
    assert empty_ai_content.role == "model"
    assert empty_ai_content.parts is not None
    assert len(empty_ai_content.parts) == 1
    assert empty_ai_content.parts[0].text == ""


def test_seed_initialization() -> None:
    """Test chat model initialization with `seed` parameter."""
    # Test with explicit seed
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        seed=42,
    )
    assert llm.seed == 42
    assert llm.model == MODEL_NAME

    # Test without seed (should default to None)
    llm_no_seed = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm_no_seed.seed is None


def test_safety_settings_initialization() -> None:
    """Test chat model initialization with `safety_settings` parameter."""
    safety_settings: dict[HarmCategory, HarmBlockThreshold] = {
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE
    }

    # Test initialization with safety_settings
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        temperature=0.7,
        safety_settings=safety_settings,
    )

    # Verify the safety_settings are stored correctly
    assert llm.safety_settings == safety_settings
    assert llm.temperature == 0.7
    assert llm.model == f"{MODEL_NAME}"


def test_safety_settings_passed_to_api_from_instance() -> None:
    """Test that instance `safety_settings` are passed forward."""
    safety_settings_dict: dict[HarmCategory, HarmBlockThreshold] = {
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
    }

    mock_client = Mock()
    mock_models = Mock()
    mock_generate_content = Mock()
    mock_generate_content.return_value = GenerateContentResponse(
        candidates=[Candidate(content=Content(parts=[Part(text="test response")]))]
    )
    mock_models.generate_content = mock_generate_content
    mock_client.return_value.models = mock_models

    with patch("langchain_google_genai.chat_models.Client", mock_client):
        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            safety_settings=safety_settings_dict,
        )

    # This should use instance settings
    response = llm.invoke("test query")
    assert response.content == "test response"

    # Verify safety settings were included in API call
    mock_generate_content.assert_called_once()
    call_kwargs = mock_generate_content.call_args
    config = call_kwargs.kwargs.get("config")

    assert config is not None
    assert config.safety_settings is not None
    invoked_safety_settings_dict = {
        s.category: s.threshold for s in config.safety_settings
    }
    assert invoked_safety_settings_dict == safety_settings_dict


def test_initialization_inside_threadpool() -> None:
    # new threads don't have a running event loop,
    # thread pool executor easiest way to create one
    with ThreadPoolExecutor() as executor:
        executor.submit(
            ChatGoogleGenerativeAI,
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
        ).result()


def test_api_key_is_string() -> None:
    chat = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert isinstance(chat.google_api_key, SecretStr)


def test_api_key_masked_when_passed_via_constructor(
    capsys: pytest.CaptureFixture,
) -> None:
    chat = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    print(chat.google_api_key, end="")  # noqa: T201
    captured = capsys.readouterr()

    assert captured.out == "**********"


def test_profile() -> None:
    model = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert model.profile
    assert model.profile["reasoning_output"]

    model = ChatGoogleGenerativeAI(
        model="foo",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert model.profile == {}


def test_carbon_profile() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-4-carbon",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm.profile is not None
    expected = {
        "max_input_tokens": 1048576,
        "max_output_tokens": 65536,
        "text_inputs": True,
        "image_inputs": True,
        "audio_inputs": True,
        "pdf_inputs": True,
        "video_inputs": True,
        "text_outputs": True,
        "image_outputs": False,
        "audio_outputs": False,
        "video_outputs": False,
        "reasoning_output": True,
        "tool_calling": True,
        "structured_output": True,
        "temperature": False,
        "image_url_inputs": True,
        "image_tool_message": True,
        "tool_choice": True,
    }
    assert {key: llm.profile.get(key) for key in expected} == expected


@pytest.mark.parametrize("reasoning_effort", ["low", "medium", "high"])
def test_carbon_request(reasoning_effort: Literal["low", "medium", "high"]) -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-4-carbon",
        google_api_key=SecretStr(FAKE_API_KEY),
        reasoning_effort=reasoning_effort,
    )
    request = llm._prepare_request([HumanMessage(content="Solve this problem")])
    config = request["config"]
    assert request["model"] == "gemini-4-carbon"
    assert config.temperature is None
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == reasoning_effort.upper()


@pytest.mark.parametrize(
    "model_name",
    [
        "gemini-2.0-flash",
        "gemini-2.5-pro",
        "gemini-3.5-flash",
        "gemini-4-argon",
        "gemini-4-carbon",
        "models/gemini-4-carbon",
        "projects/test/locations/global/publishers/google/models/gemini-4-carbon",
        "us.gemini-4-carbon",
        "gemini-helium",
        "models/gemini-helium",
    ],
)
def test_code_execution_supported_models(model_name: str) -> None:
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    with patch(
        "langchain_core.language_models.chat_models.BaseChatModel.invoke",
        return_value=AIMessage(content="2"),
    ) as invoke:
        llm.invoke("Calculate 1 + 1", code_execution=True)

    tools = invoke.call_args.kwargs["tools"]
    assert len(tools) == 1
    assert tools[0].code_execution is not None


@pytest.mark.parametrize(
    "model_name",
    [
        "gemma-3-27b-it",
        "gemini-20-flash",
        "custom-gemini-4-carbon",
        "gemini-5-pro",
        "gemini-pro",
        "gemini-flash-latest",
    ],
)
def test_code_execution_unsupported_models(model_name: str) -> None:
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    with pytest.raises(ValueError, match="Code execution is only supported on Gemini"):
        llm.invoke("Calculate 1 + 1", code_execution=True)


def test_parse_history() -> None:
    convert_system_message_to_human = False
    system_input = "You're supposed to answer math questions."
    text_question1, text_answer1 = "How much is 2+2?", "4"
    function_name = "calculator"
    function_call_1 = {
        "name": function_name,
        "args": {"arg1": "2", "arg2": "2", "op": "+"},
        "id": "0",
    }
    function_answer1 = json.dumps({"result": 4})
    function_call_2 = {
        "name": function_name,
        "arguments": json.dumps({"arg1": "2", "arg2": "2", "op": "*"}),
    }
    function_answer2 = json.dumps({"result": 4})
    function_call_3 = {
        "name": function_name,
        "args": {"arg1": "2", "arg2": "2", "op": "*"},
        "id": "1",
    }
    function_answer_3 = json.dumps({"result": 4})
    function_call_4 = {
        "name": function_name,
        "args": {"arg1": "2", "arg2": "3", "op": "*"},
        "id": "2",
    }
    function_answer_4 = json.dumps({"result": 6})
    text_answer1 = "They are same"

    system_message = SystemMessage(content=system_input)
    message1 = HumanMessage(content=text_question1)
    message2 = AIMessage(
        content="",
        tool_calls=[function_call_1],
    )
    message3 = ToolMessage(
        name="calculator", content=function_answer1, tool_call_id="0"
    )
    message4 = AIMessage(
        content="",
        additional_kwargs={
            "function_call": function_call_2,
        },
    )
    message5 = FunctionMessage(name="calculator", content=function_answer2)
    message6 = AIMessage(content="", tool_calls=[function_call_3, function_call_4])
    message7 = ToolMessage(
        name="calculator", content=function_answer_3, tool_call_id="1"
    )
    message8 = ToolMessage(
        name="calculator", content=function_answer_4, tool_call_id="2"
    )
    message9 = AIMessage(content=text_answer1)
    messages = [
        system_message,
        message1,
        message2,
        message3,
        message4,
        message5,
        message6,
        message7,
        message8,
        message9,
    ]
    system_instruction, history = _parse_chat_history(messages)
    assert len(history) == 8
    assert history[0] == Content(role="user", parts=[Part(text=text_question1)])
    assert history[1] == Content(
        role="model",
        parts=[
            Part(
                function_call=FunctionCall(
                    name="calculator",
                    args=function_call_1["args"],
                )
            )
        ],
    )
    assert history[2] == Content(
        role="user",
        parts=[
            Part(
                function_response=FunctionResponse(
                    name="calculator",
                    response={"result": 4},
                )
            )
        ],
    )
    assert history[3] == Content(
        role="model",
        parts=[
            Part(
                function_call=FunctionCall(
                    name="calculator",
                    args=json.loads(function_call_2["arguments"]),
                )
            )
        ],
    )
    assert history[4] == Content(
        role="user",
        parts=[
            Part(
                function_response=FunctionResponse(
                    name="calculator",
                    response={"result": 4},
                )
            )
        ],
    )
    assert history[5] == Content(
        role="model",
        parts=[
            Part(
                function_call=FunctionCall(
                    name="calculator",
                    args=function_call_3["args"],
                )
            ),
            Part(
                function_call=FunctionCall(
                    name="calculator",
                    args=function_call_4["args"],
                )
            ),
        ],
    )
    assert history[6] == Content(
        role="user",
        parts=[
            Part(
                function_response=FunctionResponse(
                    name="calculator",
                    response={"result": 4},
                )
            ),
            Part(
                function_response=FunctionResponse(
                    name="calculator",
                    response={"result": 6},
                )
            ),
        ],
    )
    assert history[7] == Content(role="model", parts=[Part(text=text_answer1)])
    if convert_system_message_to_human:
        assert system_instruction is None
    else:
        assert system_instruction == Content(parts=[Part(text=system_input)])


@pytest.mark.parametrize(
    "model",
    [
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-4-carbon",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "gemini-helium",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
    ],
)
def test_fixed_sampling_models_reject_model_prefill(model: str) -> None:
    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    with pytest.raises(ValueError, match="does not support model prefilling"):
        llm._prepare_request(
            [HumanMessage(content="Complete this"), AIMessage(content="Once upon")]
        )


def test_fixed_sampling_model_accepts_tool_response_as_final_turn() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    messages: list[BaseMessage] = [
        HumanMessage(content="Look this up"),
        AIMessage(
            content="",
            tool_calls=[{"name": "lookup", "args": {}, "id": "call-1"}],
        ),
        ToolMessage(content="result", tool_call_id="call-1"),
    ]

    request = llm._prepare_request(messages)

    assert request["contents"][-1].role == "user"
    assert request["contents"][-1].parts[0].function_response is not None


def test_other_models_preserve_model_prefill() -> None:
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    request = llm._prepare_request(
        [HumanMessage(content="Complete this"), AIMessage(content="Once upon")]
    )

    assert request["contents"][-1].role == "model"


@pytest.mark.parametrize("content", ['["a"]', '{"a":"b"}', "function output"])
def test_parse_function_history(content: str | list[str | dict]) -> None:
    function_message = FunctionMessage(name="search_tool", content=content)
    _parse_chat_history([function_message])


@pytest.mark.parametrize(
    "headers", [None, {}, {"X-User-Header": "Coco", "X-User-Header2": "Jamboo"}]
)
def test_additional_headers_support(headers: dict[str, str] | None) -> None:
    mock_client = Mock()
    mock_models = Mock()
    mock_generate_content = Mock()
    mock_generate_content.return_value = GenerateContentResponse(
        candidates=[Candidate(content=Content(parts=[Part(text="test response")]))],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=5,
            total_token_count=15,
        ),
    )
    mock_models.generate_content = mock_generate_content
    mock_client.return_value.models = mock_models
    api_endpoint = "http://127.0.0.1:8000/ai"
    param_api_key = FAKE_API_KEY
    param_secret_api_key = SecretStr(param_api_key)

    with patch("langchain_google_genai.chat_models.Client", mock_client):
        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=param_secret_api_key,
            base_url=api_endpoint,
            additional_headers=headers,
        )

    expected_default_metadata: tuple = ()
    if not headers:
        assert chat.additional_headers == headers
    else:
        assert chat.additional_headers
        assert all(header in chat.additional_headers for header in headers)
        expected_default_metadata = tuple(headers.items())
        assert chat.default_metadata == expected_default_metadata

    response = chat.invoke("test")
    assert response.content == "test response"

    mock_client.assert_called_once_with(
        api_key=param_api_key,
        http_options=ANY,
    )
    call_http_options = mock_client.call_args_list[0].kwargs["http_options"]
    assert call_http_options.base_url == api_endpoint

    # Verify user-agent header is set (lowercase to match google-genai SDK)
    assert "user-agent" in call_http_options.headers
    assert "langchain-google-genai" in call_http_options.headers["user-agent"]
    assert "ChatGoogleGenerativeAI" in call_http_options.headers["user-agent"]

    # Verify user-provided headers are included
    if headers:
        for key, value in headers.items():
            assert call_http_options.headers[key] == value


def _mock_chat(**model_kwargs: Any) -> tuple[ChatGoogleGenerativeAI, Mock]:
    """Build a `ChatGoogleGenerativeAI` whose client is mocked.

    Returns the chat model and the `generate_content` mock so callers can
    inspect the `config` forwarded to the API.
    """
    mock_client = Mock()
    mock_models = Mock()
    mock_generate_content = Mock(
        return_value=GenerateContentResponse(
            candidates=[Candidate(content=Content(parts=[Part(text="test response")]))],
        )
    )
    mock_models.generate_content = mock_generate_content
    mock_client.return_value.models = mock_models
    with patch("langchain_google_genai.chat_models.Client", mock_client):
        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            **model_kwargs,
        )
    return chat, mock_generate_content


def test_per_request_http_options_dict_injects_headers() -> None:
    """A per-invocation `http_options` dict reaches the request config."""
    chat, mock_generate_content = _mock_chat()

    chat.invoke(
        "test",
        http_options={"headers": {"Authorization": "Bearer token"}},
    )

    config = mock_generate_content.call_args.kwargs["config"]
    assert config.http_options is not None
    assert config.http_options.headers == {"Authorization": "Bearer token"}


def test_per_request_http_options_object_injects_headers() -> None:
    """A per-invocation `HttpOptions` object is accepted as well as a dict."""
    chat, mock_generate_content = _mock_chat()

    chat.invoke(
        "test",
        http_options=HttpOptions(headers={"Authorization": "Bearer token"}),
    )

    config = mock_generate_content.call_args.kwargs["config"]
    assert config.http_options is not None
    assert config.http_options.headers == {"Authorization": "Bearer token"}


def test_per_request_http_options_preserves_model_timeout() -> None:
    """Per-request headers merge without clobbering the model's timeout.

    The `timeout` derived from the model config must survive when the
    per-request `http_options` only sets headers (previously this collided and
    raised a duplicate-keyword error).
    """
    chat, mock_generate_content = _mock_chat(timeout=30)

    chat.invoke(
        "test",
        http_options={"headers": {"Authorization": "Bearer token"}},
    )

    http_options = mock_generate_content.call_args.kwargs["config"].http_options
    assert http_options.headers == {"Authorization": "Bearer token"}
    assert http_options.timeout == 30 * 1000  # seconds -> milliseconds


def test_merge_http_options_precedence() -> None:
    """Explicit per-request fields win; headers merge; base fields persist."""
    base = HttpOptions(timeout=5000, base_url="https://internal")
    override = HttpOptions(
        base_url="https://gateway",
        headers={"Authorization": "Bearer token"},
    )

    merged = _merge_http_options(base, override)

    assert merged.base_url == "https://gateway"  # override wins
    assert merged.timeout == 5000  # base persists (not set on override)
    assert merged.headers == {"Authorization": "Bearer token"}


def test_merge_http_options_merges_header_dicts() -> None:
    """Headers from base and override combine, with override keys winning."""
    base = HttpOptions(headers={"X-Base": "1", "X-Shared": "base"})
    override = HttpOptions(headers={"X-Override": "2", "X-Shared": "override"})

    merged = _merge_http_options(base, override)

    assert merged.headers == {
        "X-Base": "1",
        "X-Override": "2",
        "X-Shared": "override",
    }


def test_merge_http_options_preserves_nested_retry_model() -> None:
    """Per-request `retry_options` remain SDK model objects after merging."""
    override_retry_options = HttpRetryOptions(attempts=9)
    base = HttpOptions(retry_options=HttpRetryOptions(attempts=3))
    override = HttpOptions(retry_options=override_retry_options)

    merged = _merge_http_options(base, override)

    assert merged.retry_options is override_retry_options
    assert merged.retry_options.attempts == 9


async def test_per_request_http_options_async_injects_headers() -> None:
    """Per-invocation `http_options` reaches the request config via `ainvoke`.

    The async path threads kwargs through separate runnable plumbing than the
    sync path, so it is verified independently.
    """
    with patch(
        "langchain_google_genai.chat_models.ChatGoogleGenerativeAI.client", create=True
    ):
        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
        )
        mock_method = AsyncMock(
            return_value=GenerateContentResponse(
                candidates=[Candidate(content=Content(parts=[Part(text="ok")]))]
            )
        )
        # `llm.client` is typed `Client | None`; treat the mock as `Any` so
        # attribute assignment on the async path isn't flagged by mypy.
        mock_client: Any = llm.client
        mock_client.aio.models.generate_content = mock_method

        await llm.ainvoke(
            "test",
            http_options={"headers": {"Authorization": "Bearer token"}},
        )

    config = mock_method.call_args.kwargs["config"]
    assert config.http_options is not None
    assert config.http_options.headers == {"Authorization": "Bearer token"}


def test_per_request_http_options_preserves_model_retries() -> None:
    """Per-request headers merge without clobbering the model's `retry_options`.

    Mirrors the timeout case for the second half of the merge contract.
    """
    chat, mock_generate_content = _mock_chat(max_retries=3)

    chat.invoke(
        "test",
        http_options={"headers": {"Authorization": "Bearer token"}},
    )

    http_options = mock_generate_content.call_args.kwargs["config"].http_options
    assert http_options.headers == {"Authorization": "Bearer token"}
    assert http_options.retry_options is not None
    assert http_options.retry_options.attempts == 3


def test_per_request_http_options_overrides_model_retries() -> None:
    """Per-request `retry_options` win over the model-derived retry default."""
    retry_options = HttpRetryOptions(attempts=9)
    chat, mock_generate_content = _mock_chat(max_retries=3)

    chat.invoke("test", http_options=HttpOptions(retry_options=retry_options))

    http_options = mock_generate_content.call_args.kwargs["config"].http_options
    assert http_options.retry_options is retry_options
    assert http_options.retry_options.attempts == 9


def test_per_request_http_options_overrides_model_timeout() -> None:
    """An explicit per-request `timeout` wins over the model-derived one."""
    chat, mock_generate_content = _mock_chat(timeout=30)

    # `HttpOptions.timeout` is in milliseconds (native google-genai unit).
    chat.invoke("test", http_options={"timeout": 99_000})

    http_options = mock_generate_content.call_args.kwargs["config"].http_options
    assert http_options.timeout == 99_000


def test_base_url_set_in_constructor() -> None:
    chat = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        base_url="http://localhost:8000",
    )
    assert chat.base_url == "http://localhost:8000"


def test_base_url_passed_to_client() -> None:
    with patch("langchain_google_genai.chat_models.Client") as mock_client:
        ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            base_url="http://localhost:8000",
        )
        mock_client.assert_called_once_with(
            api_key=FAKE_API_KEY,
            http_options=ANY,
        )
        call_http_options = mock_client.call_args_list[0].kwargs["http_options"]
        assert call_http_options.base_url == "http://localhost:8000"
        assert "langchain-google-genai" in call_http_options.headers["user-agent"]


def test_api_version_defaults_to_v1beta(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Gemini Developer API defaults to `v1beta`, not the SDK's `v1`."""
    monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
    with patch("langchain_google_genai.chat_models.Client") as mock_client:
        ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
        )
        call_http_options = mock_client.call_args_list[0].kwargs["http_options"]
        assert call_http_options.api_version == "v1beta"


def test_api_version_env_var_defers_to_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """`GOOGLE_GENAI_API_VERSION` is left for the SDK to apply."""
    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1")
    with patch("langchain_google_genai.chat_models.Client") as mock_client:
        ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
        )
        call_http_options = mock_client.call_args_list[0].kwargs["http_options"]
        assert call_http_options.api_version is None


def test_api_version_forwarded_to_http_options_gemini() -> None:
    """`api_version` is forwarded into `HttpOptions` for the Gemini backend."""
    with patch("langchain_google_genai.chat_models.Client") as mock_client:
        ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            api_version="v1",
        )
        call_http_options = mock_client.call_args_list[0].kwargs["http_options"]
        assert call_http_options.api_version == "v1"


def test_api_version_forwarded_to_http_options_vertex() -> None:
    """`api_version` is forwarded into `HttpOptions` for the Vertex backend.

    Covers the API gateway proxy scenario: a custom `base_url` plus a
    non-default `api_version` (e.g. `'v1'`) are both passed through
    `HttpOptions`, overriding the SDK's `v1beta1` default for Vertex.
    """
    with patch("langchain_google_genai.chat_models.Client") as mock_client:
        ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            vertexai=True,
            base_url="https://gateway.example.com/api/gemini",
            api_version="v1",
            additional_headers={"Authorization": "Bearer fake-token"},
        )
        call_http_options = mock_client.call_args_list[0].kwargs["http_options"]
        assert call_http_options.api_version == "v1"
        assert call_http_options.base_url == "https://gateway.example.com/api/gemini"


def test_api_version_vertex_defers_to_sdk() -> None:
    """Vertex AI keeps the SDK's default API version."""
    with patch("langchain_google_genai.chat_models.Client") as mock_client:
        ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            vertexai=True,
            project="test-project",
        )
        call_http_options = mock_client.call_args_list[0].kwargs["http_options"]
        assert call_http_options.api_version is None


def test_async_client_property() -> None:
    """Test that async_client property exposes `client.aio`."""
    chat = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    # Verify client is initialized
    client = chat.client
    assert client is not None
    # Verify async_client returns client.aio
    assert chat.async_client is client.aio
    # Verify async_client has the expected async methods
    assert hasattr(chat.async_client, "models")


def test_async_client_raises_when_client_not_initialized() -> None:
    """Test that async_client raises `ValueError` if client is `None`."""
    chat = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    # Force client to None to test error handling
    chat.client = None
    with pytest.raises(ValueError, match="Client not initialized"):
        _ = chat.async_client


def test_api_endpoint_via_client_options() -> None:
    """Test that `api_endpoint` via `client_options` is used in API calls."""
    mock_generate_content = Mock()
    api_endpoint = "https://custom-endpoint.com"
    param_api_key = FAKE_API_KEY
    param_secret_api_key = SecretStr(param_api_key)

    with patch("langchain_google_genai.chat_models.Client") as mock_client_class:
        mock_client_instance = Mock()
        mock_client_class.return_value = mock_client_instance

        mock_generate_content.return_value = GenerateContentResponse(
            candidates=[Candidate(content=Content(parts=[Part(text="test response")]))]
        )
        mock_client_instance.models.generate_content = mock_generate_content

        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=param_secret_api_key,
            client_options={"api_endpoint": api_endpoint},
        )

        response = chat.invoke("test")
        assert response.content == "test response"
        mock_client_class.assert_called_once_with(
            api_key=param_api_key,
            http_options=ANY,
        )
        call_http_options = mock_client_class.call_args_list[0].kwargs["http_options"]
        assert call_http_options.base_url == api_endpoint
        assert "langchain-google-genai" in call_http_options.headers["user-agent"]


async def test_async_api_endpoint_via_client_options() -> None:
    """Test that `api_endpoint` via `client_options` is used in async API calls."""
    api_endpoint = "https://async-custom-endpoint.com"
    param_api_key = FAKE_API_KEY
    param_secret_api_key = SecretStr(param_api_key)

    with patch("langchain_google_genai.chat_models.Client") as mock_client_class:
        mock_client_instance = Mock()
        mock_client_class.return_value = mock_client_instance

        # Mock the aio.models.generate_content method for async calls
        mock_aio = Mock()
        mock_client_instance.aio = mock_aio
        mock_aio_models = Mock()
        mock_aio.models = mock_aio_models
        mock_aio_models.generate_content = AsyncMock(
            return_value=GenerateContentResponse(
                candidates=[
                    Candidate(
                        content=Content(
                            parts=[Part(text="async custom endpoint response")]
                        )
                    )
                ]
            )
        )

        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=param_secret_api_key,
            client_options={"api_endpoint": api_endpoint},
        )

        response = await chat.ainvoke("async custom endpoint test")
        assert response.content == "async custom endpoint response"
        mock_client_class.assert_called_once_with(
            api_key=param_api_key,
            http_options=ANY,
        )
        call_http_options = mock_client_class.call_args_list[0].kwargs["http_options"]
        assert call_http_options.base_url == api_endpoint
        assert "langchain-google-genai" in call_http_options.headers["user-agent"]


def test_default_metadata_field_alias() -> None:
    """Test `default_metadata` and `default_metadata_input` fields work correctly."""
    # Test with default_metadata_input field name (alias) - should accept None without
    # error
    # This is the main issue: LangSmith Playground passes None to default_metadata_input
    chat1 = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        default_metadata_input=None,
    )
    # When None is passed to alias, it should use the default factory and be overridden
    # by validator
    assert chat1.default_metadata == ()

    # Test with empty list for default_metadata_input (should not cause validation
    # error)
    chat2 = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        default_metadata_input=[],
    )
    # Empty list should be accepted and overridden by validator
    assert chat2.default_metadata == ()

    # Test with tuple for default_metadata_input (should not cause validation error)
    chat3 = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        default_metadata_input=[("X-Test", "test")],
    )
    # The validator will override this with additional_headers, so it should be empty
    assert chat3.default_metadata == ()


@pytest.mark.parametrize(
    ("raw_candidate", "expected"),
    [
        (
            {"content": {"parts": [{"text": "Mike age is 30"}]}},
            AIMessage(
                content="Mike age is 30",
                additional_kwargs={},
            ),
        ),
        (
            {
                "content": {
                    "parts": [
                        {"text": "Mike age is 30"},
                        {"text": "Arthur age is 30"},
                    ]
                }
            },
            AIMessage(
                content=["Mike age is 30", "Arthur age is 30"],
                additional_kwargs={},
            ),
        ),
        (
            {
                "content": {
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": "image/bmp",
                                "data": base64.b64decode(
                                    "Qk0eAAAAAAAAABoAAAAMAAAAAQABAAEAGAAAAP8A"
                                ),
                            }
                        }
                    ]
                }
            },
            AIMessage(
                content=[
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/bmp;base64,"
                            "Qk0eAAAAAAAAABoAAAAMAAAAAQABAAEAGAAAAP8A"
                        },
                    }
                ]
            ),
        ),
        (
            {
                "content": {
                    "parts": [
                        {"text": "This is a 1x1 BMP."},
                        {
                            "inline_data": {
                                "mime_type": "image/bmp",
                                "data": base64.b64decode(
                                    "Qk0eAAAAAAAAABoAAAAMAAAAAQABAAEAGAAAAP8A"
                                ),
                            }
                        },
                    ]
                }
            },
            AIMessage(
                content=[
                    "This is a 1x1 BMP.",
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/bmp;base64,"
                            "Qk0eAAAAAAAAABoAAAAMAAAAAQABAAEAGAAAAP8A"
                        },
                    },
                ]
            ),
        ),
        (
            {
                "content": {
                    "parts": [
                        {
                            "function_call": FunctionCall(
                                name="Information", args={"name": "Ben"}
                            )
                        }
                    ]
                }
            },
            AIMessage(
                content="",
                additional_kwargs={
                    "function_call": {
                        "name": "Information",
                        "arguments": json.dumps({"name": "Ben"}),
                    },
                },
                tool_calls=[
                    create_tool_call(
                        name="Information",
                        args={"name": "Ben"},
                        id="00000000-0000-0000-0000-00000000000",
                    ),
                ],
            ),
        ),
        (
            {
                "content": {
                    "parts": [
                        {
                            "function_call": FunctionCall(
                                name="Information",
                                args={"info": ["A", "B", "C"]},
                            )
                        }
                    ]
                }
            },
            AIMessage(
                content="",
                additional_kwargs={
                    "function_call": {
                        "name": "Information",
                        "arguments": json.dumps({"info": ["A", "B", "C"]}),
                    },
                },
                tool_calls=[
                    create_tool_call(
                        name="Information",
                        args={"info": ["A", "B", "C"]},
                        id="00000000-0000-0000-0000-00000000000",
                    ),
                ],
            ),
        ),
        (
            {
                "content": {
                    "parts": [
                        {
                            "function_call": FunctionCall(
                                name="Information",
                                args={
                                    "people": [
                                        {"name": "Joe", "age": 30},
                                        {"name": "Martha"},
                                    ]
                                },
                            )
                        }
                    ]
                }
            },
            AIMessage(
                content="",
                additional_kwargs={
                    "function_call": {
                        "name": "Information",
                        "arguments": json.dumps(
                            {
                                "people": [
                                    {"name": "Joe", "age": 30},
                                    {"name": "Martha"},
                                ]
                            }
                        ),
                    },
                },
                tool_calls=[
                    create_tool_call(
                        name="Information",
                        args={
                            "people": [
                                {"name": "Joe", "age": 30},
                                {"name": "Martha"},
                            ]
                        },
                        id="00000000-0000-0000-0000-00000000000",
                    ),
                ],
            ),
        ),
        (
            {
                "content": {
                    "parts": [
                        {
                            "function_call": FunctionCall(
                                name="Information",
                                args={"info": [[1, 2, 3], [4, 5, 6]]},
                            )
                        }
                    ]
                }
            },
            AIMessage(
                content="",
                additional_kwargs={
                    "function_call": {
                        "name": "Information",
                        "arguments": json.dumps({"info": [[1, 2, 3], [4, 5, 6]]}),
                    },
                },
                tool_calls=[
                    create_tool_call(
                        name="Information",
                        args={"info": [[1, 2, 3], [4, 5, 6]]},
                        id="00000000-0000-0000-0000-00000000000",
                    ),
                ],
            ),
        ),
        (
            {
                "content": {
                    "parts": [
                        {"text": "Mike age is 30"},
                        {
                            "function_call": FunctionCall(
                                name="Information", args={"name": "Ben"}
                            )
                        },
                    ]
                }
            },
            AIMessage(
                content="Mike age is 30",
                additional_kwargs={
                    "function_call": {
                        "name": "Information",
                        "arguments": json.dumps({"name": "Ben"}),
                    },
                },
                tool_calls=[
                    create_tool_call(
                        name="Information",
                        args={"name": "Ben"},
                        id="00000000-0000-0000-0000-00000000000",
                    ),
                ],
            ),
        ),
        (
            {
                "content": {
                    "parts": [
                        {
                            "function_call": FunctionCall(
                                name="Information", args={"name": "Ben"}
                            )
                        },
                        {"text": "Mike age is 30"},
                    ]
                }
            },
            AIMessage(
                content="Mike age is 30",
                additional_kwargs={
                    "function_call": {
                        "name": "Information",
                        "arguments": json.dumps({"name": "Ben"}),
                    },
                },
                tool_calls=[
                    create_tool_call(
                        name="Information",
                        args={"name": "Ben"},
                        id="00000000-0000-0000-0000-00000000000",
                    ),
                ],
            ),
        ),
    ],
)
def test_parse_response_candidate(raw_candidate: dict, expected: AIMessage) -> None:
    with patch("langchain_google_genai.chat_models.uuid.uuid4") as uuid4:
        uuid4.return_value = "00000000-0000-0000-0000-00000000000"
        response_candidate = Candidate.model_validate(raw_candidate)
        result = _parse_response_candidate(response_candidate)
        assert result.content == expected.content
        assert result.tool_calls == expected.tool_calls
        for key, value in expected.additional_kwargs.items():
            if key == "function_call":
                res_fc = result.additional_kwargs[key]
                exp_fc = value
                assert res_fc["name"] == exp_fc["name"]

                assert json.loads(res_fc["arguments"]) == json.loads(
                    exp_fc["arguments"]
                )
            else:
                res_kw = result.additional_kwargs[key]
                exp_kw = value
                assert res_kw == exp_kw


def test_parse_response_candidate_includes_model_provider() -> None:
    """Test `_parse_response_candidate` has `model_provider` in `response_metadata`."""
    raw_candidate = {
        "content": {"parts": [{"text": "Hello, world!"}]},
        "finish_reason": "STOP",
        "safety_ratings": [],
    }

    response_candidate = Candidate.model_validate(raw_candidate)
    result = _parse_response_candidate(response_candidate)

    assert hasattr(result, "response_metadata")
    assert result.response_metadata["model_provider"] == "google_genai"

    # Streaming
    result = _parse_response_candidate(response_candidate, streaming=True)

    assert hasattr(result, "response_metadata")
    assert result.response_metadata["model_provider"] == "google_genai"


def test_parse_response_candidate_includes_model_name() -> None:
    """Test that `_parse_response_candidate` includes `model_name` in
    `response_metadata`."""
    raw_candidate = {
        "content": {"parts": [{"text": "Hello, world!"}]},
        "finish_reason": "STOP",
        "safety_ratings": [],
    }

    response_candidate = Candidate.model_validate(raw_candidate)
    result = _parse_response_candidate(response_candidate, model_name=MODEL_NAME)

    assert hasattr(result, "response_metadata")
    assert result.response_metadata["model_provider"] == "google_genai"
    assert result.response_metadata["model_name"] == MODEL_NAME

    # No name

    result = _parse_response_candidate(response_candidate)

    assert hasattr(result, "response_metadata")
    assert result.response_metadata["model_provider"] == "google_genai"
    assert "model_name" not in result.response_metadata


def test_streaming_chunk_concatenation_no_model_name_duplication() -> None:
    """Test that `model_name` is not duplicated when streaming chunks are concatenated.

    When chunks are combined using the += operator, string values in `response_metadata`
    get concatenated. To prevent `model_name` duplication, it should only be included
    in the last chunk (when `finish_reason` exists), not in every chunk.
    """

    # Create streaming chunks - first chunk without finish_reason
    raw_chunk1 = {
        "content": {"parts": [{"text": "Hello"}]},
        "safety_ratings": [],
    }
    chunk1_candidate = Candidate.model_validate(raw_chunk1)
    response1 = GenerateContentResponse(
        candidates=[chunk1_candidate], model_version=MODEL_NAME
    )

    # Second chunk without finish_reason
    raw_chunk2 = {
        "content": {"parts": [{"text": " world"}]},
        "safety_ratings": [],
    }
    chunk2_candidate = Candidate.model_validate(raw_chunk2)
    response2 = GenerateContentResponse(
        candidates=[chunk2_candidate], model_version=MODEL_NAME
    )

    # Final chunk with finish_reason
    raw_chunk3 = {
        "content": {"parts": [{"text": "!"}]},
        "finish_reason": "STOP",
        "safety_ratings": [],
    }
    chunk3_candidate = Candidate.model_validate(raw_chunk3)
    response3 = GenerateContentResponse(
        candidates=[chunk3_candidate], model_version=MODEL_NAME
    )

    # Convert to LangChain messages (simulating what _stream does)
    result1 = _response_to_result(response1, stream=True)
    result2 = _response_to_result(response2, stream=True)
    result3 = _response_to_result(response3, stream=True)

    msg1 = cast("AIMessageChunk", result1.generations[0].message)
    msg2 = cast("AIMessageChunk", result2.generations[0].message)
    msg3 = cast("AIMessageChunk", result3.generations[0].message)

    # First two chunks should NOT have model_name in response_metadata
    assert "model_name" not in msg1.response_metadata
    assert "model_name" not in msg2.response_metadata

    # Only the last chunk should have model_name
    assert msg3.response_metadata["model_name"] == MODEL_NAME

    # Concatenate chunks (simulating user code with +=)
    full = msg1 + msg2 + msg3

    # Verify model_name is not duplicated
    assert full.response_metadata["model_name"] == MODEL_NAME
    assert full.response_metadata["model_name"].count("gemini") == 1, (
        "model_name should not be duplicated"
    )


def test_serialize() -> None:
    llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key="test-key")
    serialized = dumps(llm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LangChainBetaWarning)
        llm_loaded = loads(
            serialized,
            secrets_map={"GOOGLE_API_KEY": "test-key"},
            valid_namespaces=["langchain_google_genai"],
            allowed_objects="all",
        )
    # Pydantic 2 equality will fail on complex attributes like clients with
    # different IDs
    llm.client = None
    llm_loaded.client = None
    assert llm == llm_loaded


def test_serialize_with_thinking_config() -> None:
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key="test-key",
        thinking_config={"include_thoughts": True, "thinkingBudget": 2048},
    )
    serialized = dumps(llm)
    assert "not_implemented" not in serialized

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LangChainBetaWarning)
        llm_loaded = loads(
            serialized,
            secrets_map={"GOOGLE_API_KEY": "test-key"},
            valid_namespaces=["langchain_google_genai"],
            allowed_objects="all",
        )
    llm.client = None
    llm_loaded.client = None
    assert llm == llm_loaded


def test_thinking_config_object_is_stored_as_serializable_dict() -> None:
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key="test-key",
        thinking_config=ThinkingConfig(include_thoughts=True, thinking_budget=2048),
    )

    assert llm.thinking_config == {"include_thoughts": True, "thinking_budget": 2048}


@pytest.mark.parametrize(
    "tool_message",
    [
        ToolMessage(name="tool_name", content="test_content", tool_call_id="1"),
        # Legacy agent does not set `name`
        ToolMessage(
            additional_kwargs={"name": "tool_name"},
            content="test_content",
            tool_call_id="1",
        ),
    ],
)
def test__convert_tool_message_to_parts__sets_tool_name(
    tool_message: ToolMessage,
) -> None:
    parts = _convert_tool_message_to_parts(tool_message)
    assert len(parts) == 1
    part = parts[0]
    assert part.function_response is not None
    assert part.function_response.name == "tool_name"
    assert part.function_response.response == {"output": "test_content"}


def test_supports_thinking() -> None:
    """Test that `_supports_thinking` correctly identifies model capabilities."""
    llm_image_gen = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-preview-image-generation",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert not llm_image_gen._supports_thinking()
    llm_tts = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-preview-tts",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert not llm_tts._supports_thinking()
    llm_normal = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm_normal._supports_thinking()
    llm_pro = ChatGoogleGenerativeAI(
        model="gemini-3.1-pro-preview",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm_pro._supports_thinking()
    llm_15 = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert not llm_15._supports_thinking()


def test_temperature_range_pydantic_validation() -> None:
    """Test that temperature is in the range `[0.0, 2.0]`."""
    with pytest.raises(ValidationError):
        ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=2.1)

    with pytest.raises(ValidationError):
        ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=-0.1)

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        temperature=1.5,
    )
    ls_params = llm._get_ls_params()
    assert ls_params == {
        "ls_provider": "google_genai",
        "ls_model_name": MODEL_NAME,
        "ls_model_type": "chat",
        "ls_temperature": 1.5,
    }


def test_temperature_range_model_validation() -> None:
    """Test that temperature is in the range `[0.0, 2.0]`."""
    with pytest.raises(ValueError):
        ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=2.5)

    with pytest.raises(ValueError):
        ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=-0.5)


def test_temperature_default_by_model_version() -> None:
    """Test that legacy models get 0.7 temperature by default.

    Also ensures Gemini 3 and later models get None.
    """
    llm_gemini_3 = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm_gemini_3.temperature is None

    llm_gemini_4 = ChatGoogleGenerativeAI(
        model="gemini-4-pro",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm_gemini_4.temperature is None

    llm_gemini_2_5 = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm_gemini_2_5.temperature == 0.7


@patch("langchain_google_genai.chat_models.Client")
def test_model_kwargs(mock_client: Mock) -> None:
    """Test we can transfer unknown params to `model_kwargs`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        convert_system_message_to_human=True,
        model_kwargs={"foo": "bar"},
    )
    assert llm.model == MODEL_NAME
    assert llm.convert_system_message_to_human is True
    assert llm.model_kwargs == {"foo": "bar"}
    with pytest.warns(match="transferred to model_kwargs"):
        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            convert_system_message_to_human=True,
            foo="bar",
        )
        assert llm.model == MODEL_NAME
        assert llm.convert_system_message_to_human is True
        assert llm.model_kwargs == {"foo": "bar"}


@pytest.mark.parametrize(
    "is_async,method_name,client_method",
    [
        (False, "_generate", "models.generate_content"),  # Sync
        (True, "_agenerate", "aio.models.generate_content"),  # Async
    ],
)
@pytest.mark.parametrize(
    "instance_timeout,call_timeout,expected_timeout_ms,should_have_timeout",
    [
        (5.0, None, 5000, True),  # Instance-level timeout (converted to ms)
        (5.0, 10.0, 10000, True),  # Call-level overrides instance (in ms)
        (None, None, None, False),  # No timeout anywhere
    ],
)
async def test_timeout_parameter_handling(
    is_async: bool,
    method_name: str,
    client_method: str,
    instance_timeout: float | None,
    call_timeout: float | None,
    expected_timeout_ms: int | None,
    should_have_timeout: bool,
) -> None:
    """Test timeout parameter handling for sync and async methods."""
    with patch(
        "langchain_google_genai.chat_models.ChatGoogleGenerativeAI.client", create=True
    ):
        # Create LLM with optional instance-level timeout
        llm_kwargs: dict[str, Any] = {
            "model": MODEL_NAME,
            "google_api_key": SecretStr(FAKE_API_KEY),
        }
        if instance_timeout is not None:
            llm_kwargs["timeout"] = instance_timeout

        llm = ChatGoogleGenerativeAI(**llm_kwargs)

        # Mock the client method
        mock_response = GenerateContentResponse(
            candidates=[Candidate(content=Content(parts=[Part(text="Test response")]))]
        )

        if is_async:
            mock_method = AsyncMock(return_value=mock_response)
        else:
            mock_method = Mock(return_value=mock_response)

        # Set up the mock on the client
        client_parts = client_method.split(".")
        mock_client = llm.client
        for part in client_parts[:-1]:
            mock_client = getattr(mock_client, part)
        setattr(mock_client, client_parts[-1], mock_method)

        messages: list[BaseMessage] = [HumanMessage(content="Hello")]

        # Call the appropriate method with optional call-level timeout
        method = getattr(llm, method_name)
        call_kwargs: dict[str, Any] = {}
        if call_timeout is not None:
            call_kwargs["timeout"] = call_timeout

        if is_async:
            await method(messages, **call_kwargs)
        else:
            method(messages, **call_kwargs)

        # Verify http_options were set correctly in config
        mock_method.assert_called_once()
        call_args = mock_method.call_args
        config = call_args.kwargs.get("config") or call_args[0][0].kwargs.get("config")

        if should_have_timeout:
            assert config.http_options is not None
            assert config.http_options.timeout == expected_timeout_ms
        else:
            assert config.http_options is None or config.http_options.timeout is None


@pytest.mark.parametrize(
    "instance_timeout,expected_timeout_ms,should_have_timeout",
    [
        (5.0, 5000, True),  # Instance-level timeout (converted to ms)
        (None, None, False),  # No timeout
    ],
)
def test_timeout_streaming_parameter_handling(
    instance_timeout: float | None,
    expected_timeout_ms: int | None,
    should_have_timeout: bool,
) -> None:
    """Test timeout parameter handling for streaming methods."""
    # Create LLM with optional instance-level timeout
    llm_kwargs: dict[str, Any] = {
        "model": MODEL_NAME,
        "google_api_key": SecretStr(FAKE_API_KEY),
    }
    if instance_timeout is not None:
        llm_kwargs["timeout"] = instance_timeout

    llm = ChatGoogleGenerativeAI(**llm_kwargs)
    assert llm.client is not None

    # Mock the client method
    def mock_stream() -> Iterator[GenerateContentResponse]:
        yield GenerateContentResponse(
            candidates=[Candidate(content=Content(parts=[Part(text="chunk1")]))]
        )

    with patch.object(
        llm.client.models, "generate_content_stream", return_value=mock_stream()
    ):
        # Call _stream (which should include timeout in config)
        messages: list[BaseMessage] = [HumanMessage(content="Hello")]
        request = llm._prepare_request(messages)

        # Verify timeout was set correctly in config
        config = request["config"]
        if should_have_timeout:
            assert config.http_options is not None
            assert config.http_options.timeout == expected_timeout_ms
        else:
            assert config.http_options is None or config.http_options.timeout is None


@pytest.mark.parametrize(
    "instance_max_retries,call_max_retries,expected_max_retries,should_have_max_retries",
    [
        (1, None, 1, True),  # Instance-level max_retries
        (3, 5, 5, True),  # Call-level overrides instance
        (6, None, 6, True),  # Default instance value
    ],
)
def test_max_retries_parameter_handling(
    instance_max_retries: int,
    call_max_retries: int | None,
    expected_max_retries: int,
    should_have_max_retries: bool,
) -> None:
    """Test `max_retries` handling for sync and async methods."""
    # Instance-level max_retries
    llm_kwargs: dict[str, Any] = {
        "model": MODEL_NAME,
        "google_api_key": SecretStr(FAKE_API_KEY),
        "max_retries": instance_max_retries,
    }

    llm = ChatGoogleGenerativeAI(**llm_kwargs)

    messages: list[BaseMessage] = [HumanMessage(content="Hello")]

    # Prepare request with optional call-level max_retries
    call_kwargs: dict[str, Any] = {}
    if call_max_retries is not None:
        call_kwargs["max_retries"] = call_max_retries

    request = llm._prepare_request(messages, **call_kwargs)

    # Verify max_retries was set correctly in http_options.retry_options
    config = request["config"]
    if should_have_max_retries:
        assert config.http_options is not None
        assert config.http_options.retry_options is not None
        assert config.http_options.retry_options.attempts == expected_max_retries
    else:
        assert config.http_options is None or config.http_options.retry_options is None


@pytest.mark.parametrize(
    ("raw_response", "expected_grounding_metadata"),
    [
        (
            # Case 1: Response with grounding_metadata
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Test response"}]},
                        "grounding_metadata": {
                            "grounding_chunks": [
                                {
                                    "web": {
                                        "uri": "https://example.com",
                                        "title": "Example Site",
                                    }
                                }
                            ],
                            "grounding_supports": [
                                {
                                    "segment": {
                                        "start_index": 0,
                                        "end_index": 13,
                                        "text": "Test response",
                                        "part_index": 0,
                                    },
                                    "grounding_chunk_indices": [0],
                                    "confidence_scores": [0.95],
                                    "rendered_parts": None,
                                }
                            ],
                            "web_search_queries": ["test query"],
                        },
                    }
                ],
                "prompt_feedback": {
                    "block_reason": "BLOCKED_REASON_UNSPECIFIED",
                    "safety_ratings": [],
                },
                "usage_metadata": {
                    "prompt_token_count": 10,
                    "candidates_token_count": 5,
                    "total_token_count": 15,
                },
            },
            {
                "google_maps_widget_context_token": None,
                "grounding_chunks": [
                    {
                        "image": None,
                        "maps": None,
                        "retrieved_context": None,
                        "web": {
                            "domain": None,
                            "uri": "https://example.com",
                            "title": "Example Site",
                        },
                    }
                ],
                "grounding_supports": [
                    {
                        "segment": {
                            "start_index": 0,
                            "end_index": 13,
                            "text": "Test response",
                            "part_index": 0,
                        },
                        "grounding_chunk_indices": [0],
                        "confidence_scores": [0.95],
                        "rendered_parts": None,
                    }
                ],
                "image_search_queries": [],
                "retrieval_metadata": None,
                "retrieval_queries": None,
                "search_entry_point": None,
                "source_flagging_uris": None,
                "web_search_queries": ["test query"],
            },
        ),
        (
            # Case 2: Response without grounding_metadata
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Test response"}]},
                    }
                ],
                "prompt_feedback": {
                    "block_reason": "BLOCKED_REASON_UNSPECIFIED",
                    "safety_ratings": [],
                },
                "usage_metadata": {
                    "prompt_token_count": 10,
                    "candidates_token_count": 5,
                    "total_token_count": 15,
                },
            },
            {},
        ),
        (
            # Case 3: Response with image_search_queries in grounding_metadata
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Test response"}]},
                        "grounding_metadata": {
                            "grounding_chunks": [
                                {
                                    "web": {
                                        "uri": "https://example.com",
                                        "title": "Example Site",
                                    }
                                }
                            ],
                            "grounding_supports": [
                                {
                                    "segment": {
                                        "start_index": 0,
                                        "end_index": 13,
                                        "text": "Test response",
                                        "part_index": 0,
                                    },
                                    "grounding_chunk_indices": [0],
                                    "confidence_scores": [0.95],
                                    "rendered_parts": None,
                                }
                            ],
                            "web_search_queries": ["test query"],
                            "image_search_queries": ["cat images"],
                        },
                    }
                ],
                "prompt_feedback": {
                    "block_reason": "BLOCKED_REASON_UNSPECIFIED",
                    "safety_ratings": [],
                },
                "usage_metadata": {
                    "prompt_token_count": 10,
                    "candidates_token_count": 5,
                    "total_token_count": 15,
                },
            },
            {
                "google_maps_widget_context_token": None,
                "grounding_chunks": [
                    {
                        "image": None,
                        "maps": None,
                        "retrieved_context": None,
                        "web": {
                            "domain": None,
                            "uri": "https://example.com",
                            "title": "Example Site",
                        },
                    }
                ],
                "grounding_supports": [
                    {
                        "segment": {
                            "start_index": 0,
                            "end_index": 13,
                            "text": "Test response",
                            "part_index": 0,
                        },
                        "grounding_chunk_indices": [0],
                        "confidence_scores": [0.95],
                        "rendered_parts": None,
                    }
                ],
                "image_search_queries": ["cat images"],
                "retrieval_metadata": None,
                "retrieval_queries": None,
                "search_entry_point": None,
                "source_flagging_uris": None,
                "web_search_queries": ["test query"],
            },
        ),
    ],
)
def test_response_to_result_grounding_metadata(
    raw_response: dict, expected_grounding_metadata: dict
) -> None:
    """Test that `_response_to_result` includes `grounding_metadata` in the response."""
    response = GenerateContentResponse.model_validate(raw_response)
    result = _response_to_result(response, stream=False)

    assert len(result.generations) == len(raw_response["candidates"])
    for generation in result.generations:
        grounding_metadata = (
            generation.generation_info.get("grounding_metadata", {})
            if generation.generation_info is not None
            else {}
        )
        assert grounding_metadata == expected_grounding_metadata

        # Check content format based on whether grounding metadata is present
        if expected_grounding_metadata:
            content_blocks = generation.message.content_blocks
            assert isinstance(content_blocks, list)
            assert len(content_blocks) == 1
            content_block = content_blocks[0]
            assert isinstance(content_block, dict)
            assert content_block["type"] == "text"
            assert content_block["text"] == "Test response"
            assert "annotations" in content_block
            assert len(content_block["annotations"]) == 1
            annotation = content_block["annotations"][0]
            assert annotation["type"] == "citation"
            assert annotation["cited_text"] == "Test response"
            assert annotation["url"] == "https://example.com"
            assert annotation["title"] == "Example Site"
        else:
            assert generation.message.content == "Test response"


def test_grounding_metadata_to_citations_conversion() -> None:
    """Test grounding metadata is properly converted to citations in content blocks."""
    raw_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": (
                                "Spain won the UEFA Euro 2024 championship by "
                                "defeating England 2-1 in the final."
                            )
                        }
                    ]
                },
                "grounding_metadata": {
                    "grounding_chunks": [
                        {
                            "web": {
                                "uri": "https://uefa.com/euro2024",
                                "title": "UEFA Euro 2024 Results",
                            }
                        },
                        {
                            "web": {
                                "uri": "https://bbc.com/sport/football",
                                "title": "BBC Sport Football",
                            }
                        },
                    ],
                    "grounding_supports": [
                        {
                            "segment": {
                                "start_index": 0,
                                "end_index": 40,
                                "text": "Spain won the UEFA Euro 2024 championship",
                                "part_index": 0,
                            },
                            "grounding_chunk_indices": [0],
                            "confidence_scores": [0.95],
                            "rendered_parts": None,
                        },
                        {
                            "segment": {
                                "start_index": 41,
                                "end_index": 78,
                                "text": "by defeating England 2-1 in the final",
                                "part_index": 0,
                            },
                            "grounding_chunk_indices": [0, 1],
                            "confidence_scores": [0.92, 0.88],
                        },
                    ],
                    "web_search_queries": [
                        "UEFA Euro 2024 winner",
                        "Euro 2024 final score",
                    ],
                },
            }
        ],
        "prompt_feedback": {
            "block_reason": "BLOCKED_REASON_UNSPECIFIED",
            "safety_ratings": [],
        },
        "usage_metadata": {
            "prompt_token_count": 10,
            "candidates_token_count": 20,
            "total_token_count": 30,
        },
    }

    response = GenerateContentResponse.model_validate(raw_response)
    result = _response_to_result(response, stream=False)

    assert len(result.generations) == 1
    message = result.generations[0].message

    assert "grounding_metadata" in message.response_metadata

    # Verify grounding metadata structure uses snake_case
    gm = message.response_metadata["grounding_metadata"]
    assert "grounding_chunks" in gm
    assert "grounding_supports" in gm
    assert "web_search_queries" in gm

    # Verify all required fields are present with correct casing
    assert len(gm["grounding_chunks"]) == 2
    assert len(gm["grounding_supports"]) == 2

    # Verify first support has all fields including start_index
    first_support = gm["grounding_supports"][0]
    assert "segment" in first_support
    assert "start_index" in first_support["segment"]
    assert first_support["segment"]["start_index"] == 0
    assert "end_index" in first_support["segment"]
    assert "grounding_chunk_indices" in first_support
    assert "confidence_scores" in first_support

    content_blocks = message.content_blocks
    text_blocks_with_citations = [
        block
        for block in content_blocks
        if block.get("type") == "text" and block.get("annotations")
    ]
    assert len(text_blocks_with_citations) > 0, "Expected citations in text blocks"

    for block in text_blocks_with_citations:
        annotations = cast("list[Any]", block.get("annotations", []))
        citations = [ann for ann in annotations if ann.get("type") == "citation"]
        assert len(citations) > 0, "Expected at least one citation"

        for citation in citations:
            assert citation.get("type") == "citation"
            assert "id" in citation
            if "url" in citation:
                assert isinstance(citation["url"], str)


def test_empty_grounding_metadata_no_citations() -> None:
    """Test that empty grounding metadata doesn't create citations."""
    raw_response = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "This is a response without grounding."}]
                },
                "grounding_metadata": {},
            }
        ],
        "prompt_feedback": {
            "block_reason": "BLOCKED_REASON_UNSPECIFIED",
            "safety_ratings": [],
        },
        "usage_metadata": {
            "prompt_token_count": 5,
            "candidates_token_count": 8,
            "total_token_count": 13,
        },
    }

    response = GenerateContentResponse.model_validate(raw_response)
    result = _response_to_result(response, stream=False)

    message = result.generations[0].message
    content_blocks = message.content_blocks

    text_blocks_with_citations = [
        block
        for block in content_blocks
        if block.get("type") == "text" and block.get("annotations")
    ]

    assert len(text_blocks_with_citations) == 0


def test_grounding_metadata_missing_optional_fields() -> None:
    """Test handling of grounding metadata with missing optional fields."""
    raw_response = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Sample text"}]},
                "grounding_metadata": {
                    "grounding_chunks": [
                        {
                            "web": {
                                "uri": "https://example.com",
                                # Missing 'title'
                            }
                        }
                    ],
                    "grounding_supports": [
                        {
                            "segment": {
                                # Missing 'text'
                                "start_index": 0,
                                "end_index": 11,
                                "part_index": 0,
                            },
                            "grounding_chunk_indices": [0],
                        }
                    ],
                    # Missing 'web_search_queries' (optional field)
                },
            }
        ],
        "prompt_feedback": {
            "block_reason": "BLOCKED_REASON_UNSPECIFIED",
            "safety_ratings": [],
        },
        "usage_metadata": {
            "prompt_token_count": 5,
            "candidates_token_count": 3,
            "total_token_count": 8,
        },
    }

    response = GenerateContentResponse.model_validate(raw_response)
    result = _response_to_result(response, stream=False)

    message = result.generations[0].message

    # Verify grounding metadata is present even with missing optional fields
    assert "grounding_metadata" in message.response_metadata
    gm = message.response_metadata["grounding_metadata"]

    # Verify structure is correct (snake_case from MessageToDict)
    assert "grounding_chunks" in gm
    assert "grounding_supports" in gm

    # Verify optional fields can be missing
    chunk = gm["grounding_chunks"][0]
    assert "web" in chunk
    assert "uri" in chunk["web"]
    # Title is missing, which is OK

    support = gm["grounding_supports"][0]
    assert "segment" in support
    # Text is missing from segment, which is OK
    assert "start_index" in support["segment"]
    assert "end_index" in support["segment"]

    # web_search_queries is optional and missing in this test


def test_grounding_metadata_multiple_parts() -> None:
    """Test grounding metadata with multiple content parts."""
    raw_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "First part. "},
                        {"text": "Second part with citation."},
                    ]
                },
                "grounding_metadata": {
                    "grounding_chunks": [
                        {"web": {"uri": "https://example.com", "title": "Example"}}
                    ],
                    "grounding_supports": [
                        {
                            "segment": {
                                "start_index": 12,  # Points to second part
                                "end_index": 38,
                                "text": "Second part with citation",
                                "part_index": 1,  # Indicates which part
                            },
                            "grounding_chunk_indices": [0],
                        }
                    ],
                },
            }
        ],
        "prompt_feedback": {
            "block_reason": "BLOCKED_REASON_UNSPECIFIED",
            "safety_ratings": [],
        },
        "usage_metadata": {
            "prompt_token_count": 10,
            "candidates_token_count": 10,
            "total_token_count": 20,
        },
    }

    response = GenerateContentResponse.model_validate(raw_response)
    result = _response_to_result(response, stream=False)

    message = result.generations[0].message

    # Verify grounding metadata is present
    assert "grounding_metadata" in message.response_metadata
    grounding = message.response_metadata["grounding_metadata"]
    # grounding metadata from proto.Message.to_dict() uses snake_case
    assert len(grounding["grounding_supports"]) == 1
    assert grounding["grounding_supports"][0]["segment"]["part_index"] == 1


def test_maps_grounding_content_blocks() -> None:
    """Test that `content_blocks` works with Maps grounding metadata."""
    raw_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": (
                                "Here are some great Italian restaurants near the "
                                "Eiffel Tower: Chez Pippo and La Casa di Alfio."
                            )
                        }
                    ]
                },
                "grounding_metadata": {
                    "grounding_chunks": [
                        {
                            "web": None,
                            "maps": {
                                "uri": "https://maps.google.com/?cid=8846610044005889834",
                                "title": "Chez Pippo",
                                "placeId": "places/ChIJ123",
                            },
                        },
                        {
                            "web": None,
                            "maps": {
                                "uri": "https://maps.google.com/?cid=3067710458301396100",
                                "title": "La Casa di Alfio",
                                "placeId": "places/ChIJ456",
                            },
                        },
                    ],
                    "grounding_supports": [
                        {
                            "segment": {
                                "start_index": 57,
                                "end_index": 67,
                                "text": "Chez Pippo",
                                "part_index": 0,
                            },
                            "grounding_chunk_indices": [0],
                            "confidence_scores": None,
                        },
                        {
                            "segment": {
                                "start_index": 72,
                                "end_index": 87,
                                "text": "La Casa di Alfio",
                                "part_index": 0,
                            },
                            "grounding_chunk_indices": [1],
                            "confidence_scores": None,
                        },
                    ],
                    "web_search_queries": [],
                },
            }
        ],
        "prompt_feedback": {
            "block_reason": "BLOCKED_REASON_UNSPECIFIED",
            "safety_ratings": [],
        },
        "usage_metadata": {
            "prompt_token_count": 15,
            "candidates_token_count": 25,
            "total_token_count": 40,
        },
    }

    response = GenerateContentResponse.model_validate(raw_response)
    result = _response_to_result(response, stream=False)

    message = result.generations[0].message

    assert "grounding_metadata" in message.response_metadata
    gm = message.response_metadata["grounding_metadata"]
    assert len(gm["grounding_chunks"]) == 2
    assert gm["grounding_chunks"][0]["maps"] is not None
    assert gm["grounding_chunks"][0]["web"] is None

    content_blocks = message.content_blocks
    assert isinstance(content_blocks, list)

    # Verify citations are created from maps data
    text_blocks_with_citations = [
        block
        for block in content_blocks
        if block.get("type") == "text" and block.get("annotations")
    ]
    assert len(text_blocks_with_citations) > 0, "Expected citations in text blocks"

    for block in text_blocks_with_citations:
        annotations = cast("list[Any]", block.get("annotations", []))
        citations = [ann for ann in annotations if ann.get("type") == "citation"]
        assert len(citations) > 0, "Expected at least one citation from maps"

        for citation in citations:
            assert citation.get("type") == "citation"
            assert "id" in citation
            # Maps citations should have maps.google.com URLs
            if "url" in citation:
                assert isinstance(citation["url"], str)
                assert "maps.google.com" in citation["url"]
            # Maps citations should have place_id in extras
            if "extras" in citation:
                google_ai_metadata = citation["extras"].get("google_ai_metadata", {})
                # At least one citation should have a place_id
                if "place_id" in google_ai_metadata:
                    assert google_ai_metadata["place_id"].startswith("places/")


def test_thinking_config_merging_with_generation_config() -> None:
    """Test that `thinking_config` is properly merged when passed in
    `generation_config`."""
    # Mock response with thinking content followed by regular text
    mock_response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(
                    parts=[
                        Part(text="Let me think about this...", thought=True),
                        Part(text="There are 2 O's in Google."),
                    ]
                ),
                finish_reason="STOP",
            )
        ],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=20,
            candidates_token_count=15,
            total_token_count=35,
            cached_content_token_count=0,
        ),
    )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm.client is not None

    with patch.object(
        llm.client.models, "generate_content", return_value=mock_response
    ) as mock_client_method:
        result = llm.invoke(
            "How many O's are in Google?",
            generation_config={"thinking_config": {"include_thoughts": True}},
        )

        # Verify the call was made with merged config
        mock_client_method.assert_called_once()
        call_args = mock_client_method.call_args
        # Extract config from kwargs or positional args
        config = call_args.kwargs.get("config")
        if config is None and len(call_args.args) > 0:
            # Config might be in positional args as well
            for arg in call_args.args:
                if hasattr(arg, "thinking_config"):
                    config = arg
                    break

        assert config is not None
        assert hasattr(config, "thinking_config")
        assert config.thinking_config.include_thoughts is True

        # Verify response structure
        assert isinstance(result, AIMessage)
        content = result.content

        # Should have thinking content first
        assert isinstance(content[0], dict)
        assert content[0].get("type") == "thinking"
        assert isinstance(content[0].get("thinking"), str)
        assert content[0]["thinking"] == "Let me think about this..."

        # Should have regular text content second
        assert isinstance(content[1], dict)
        assert content[1].get("type") == "text"
        assert content[1].get("text") == "There are 2 O's in Google."

        # Verify usage metadata
        assert result.usage_metadata is not None
        assert result.usage_metadata["input_tokens"] == 20
        assert result.usage_metadata["output_tokens"] == 15
        assert result.usage_metadata["total_tokens"] == 35


def test_constructor_thinking_config_is_propagated() -> None:
    """Test that constructor-level `thinking_config` is sent in request config."""
    mock_response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(parts=[Part(text="There are 2 O's in Google.")]),
                finish_reason="STOP",
            )
        ],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=20,
            candidates_token_count=15,
            total_token_count=35,
            cached_content_token_count=0,
        ),
    )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_config={"include_thoughts": True, "thinkingBudget": 2048},
    )
    assert llm.client is not None
    assert llm.model_kwargs == {}

    with patch.object(
        llm.client.models, "generate_content", return_value=mock_response
    ) as mock_client_method:
        llm.invoke("How many O's are in Google?")

        mock_client_method.assert_called_once()
        config = mock_client_method.call_args.kwargs.get("config")
        assert config is not None
        assert config.thinking_config is not None
        assert config.thinking_config.include_thoughts is True
        assert config.thinking_config.thinking_budget == 2048


def test_modalities_override_in_generation_config() -> None:
    """Test response modalities in invoke `generation_config` override model-defined."""
    from langchain_google_genai import Modality

    # Mock response with both image and text content
    mock_response = Mock()
    mock_response.candidates = [
        Candidate(
            content=Content(
                parts=[
                    Part(
                        inline_data=Blob(
                            mime_type="image/jpeg",
                            data=base64.b64decode(
                                "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsjHBYWICwgIyYnKSopGR8tMC0oMCUoKSj/2wBDAQcHBwoIChMKChMoGhYaKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCj/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAv/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAX/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCdABmX/9k="
                            ),
                        )
                    ),
                    Part(text="Meow! Here's a cat image for you."),
                ]
            ),
            finish_reason="STOP",
        )
    ]
    # Create proper usage metadata
    mock_response.usage_metadata = GenerateContentResponseUsageMetadata(
        prompt_token_count=10,
        candidates_token_count=5,
        total_token_count=15,
    )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key="fake-key",
        response_modalities=[Modality.TEXT],  # Initially only TEXT
    )

    with patch.object(llm, "_generate") as mock_generate:
        mock_generate.return_value = ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content=[
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": (
                                        "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAA"
                                        "YEEBQYFBAYGEBQYEHBWIEHCKCKJCHQDWQFXQYGBCUFHYAHSUFGHJSHB"
                                        "YWICWGIYYNKSOPGR8TMC0OMCUOKSI/2WBDAQCHBWICHKMCHMOGBYA"
                                        "KCGOKCGOKSOKCGOKCGOKCGOKCGOKCGOKSOKCGOKSOKCGOKSOKCGOKS"
                                        "OKCGOKSOKCGOKSOKCGJ/WAARICAABAAEDAISIAAHEBAEB/8QAFQABAAAAAA"
                                        "AAAAAAAAAAAAAAAV/XAAUEUAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAA"
                                        "AAAAAAAAAAAAAAAAAX/XAAUEQUAAAAAAAAAAAAAAAAAAAA/9OADAMB"
                                        "AAIRAXEAPWCDABMX/9K="
                                    )
                                },
                            },
                            "Meow! Here's a cat image for you.",
                        ],
                        usage_metadata={
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "total_tokens": 15,
                        },
                    )
                )
            ]
        )

        # Invoke with generation_config that should override the model's
        # response_modalities
        result = llm.invoke(
            "Generate an image of a cat. Then, say meow!",
            config={"tags": ["meow"]},
            generation_config={
                "top_k": 2,
                "top_p": 1,
                "temperature": 0.7,
                "response_modalities": ["TEXT", "IMAGE"],  # Override to include IMAGE
            },
        )

        # Verify the response structure matches expected multimodal output
        assert isinstance(result, AIMessage)
        assert isinstance(result.content, list)
        assert len(result.content) == 2

        # First item should be the image
        assert isinstance(result.content[0], dict)
        assert result.content[0].get("type") == "image_url"
        assert "url" in result.content[0].get("image_url", {})

        # Second item should be the text
        assert isinstance(result.content[1], str)
        assert not result.content[1].startswith(" ")
        assert "Meow" in result.content[1]

        # Verify usage metadata is present and valid
        assert result.usage_metadata is not None
        assert result.usage_metadata["input_tokens"] > 0
        assert result.usage_metadata["output_tokens"] > 0
        assert result.usage_metadata["total_tokens"] > 0
        assert (
            result.usage_metadata["input_tokens"]
            + result.usage_metadata["output_tokens"]
        ) == result.usage_metadata["total_tokens"]

        # Verify that the _generate method was called
        mock_generate.assert_called_once()


def test_chat_google_genai_image_content_blocks() -> None:
    """Test generating an image with mocked response and `content_blocks`
    translation."""
    mock_response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(
                    parts=[
                        Part(text="Meow!"),
                        Part(
                            inline_data=Blob(
                                mime_type="image/png",
                                data=base64.b64decode(
                                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAf"
                                    "FcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
                                ),
                            )
                        ),
                    ]
                ),
                finish_reason="STOP",
            )
        ],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=5,
            total_token_count=15,
        ),
    )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm.client is not None

    with patch.object(
        llm.client.models, "generate_content", return_value=mock_response
    ):
        result = llm.invoke(
            "Say 'meow!' and then Generate an image of a cat.",
            generation_config={
                "top_k": 2,
                "top_p": 1,
                "temperature": 0.7,
                "response_modalities": ["TEXT", "IMAGE"],
            },
        )

    assert isinstance(result, AIMessage)
    assert isinstance(result.content, list)
    assert isinstance(result.content[0], str)
    assert isinstance(result.content[1], dict)
    assert result.content[1].get("type") == "image_url"
    assert not result.content[0].startswith(" ")

    content_blocks = result.content_blocks
    assert len(content_blocks) == 2

    text_block = content_blocks[0]
    assert text_block["type"] == "text"
    assert isinstance(text_block["text"], str)

    image_block = content_blocks[1]
    assert isinstance(image_block, dict)
    assert image_block["type"] == "image"
    assert "base64" in image_block
    assert "mime_type" in image_block
    assert image_block["mime_type"] == "image/png"
    assert image_block["base64"] == (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDw"
        "AChwGA60e6kgAAAABJRU5ErkJggg=="
    )

    # Pre-v1 we returned images using chat completions format. This translation logic
    # is already covered by unit tests in langchain core, but we add a simple test here
    # to ensure our translator function is wired up correctly
    image_blocks_v1 = _convert_to_v1_from_genai(result)
    assert len(image_blocks_v1) == 2
    assert image_blocks_v1[0] == text_block
    assert image_blocks_v1[1] == image_block


def test_content_blocks_translation_with_mixed_image_content() -> None:
    """Test converting with mixed image and text content."""
    mixed_content = [
        "Here is the image you requested:",
        {
            "type": "image_url",
            "image_url": {
                "url": base64.b64encode(
                    base64.b64decode(
                        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
                        "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
                    )
                ).decode(),
            },
        },
    ]
    msg = AIMessage(content=mixed_content)  # type: ignore[arg-type]
    msg.response_metadata = {"model_provider": "google_genai"}

    content_blocks = msg.content_blocks

    assert len(content_blocks) == 2

    # First block should be text
    text_block = content_blocks[0]
    assert text_block["type"] == "text"
    assert text_block["text"] == "Here is the image you requested:"

    # Second block should be ImageContentBlock
    image_block = content_blocks[1]
    assert image_block["type"] == "image"
    assert "base64" in image_block


def test_chat_google_genai_invoke_with_audio_mocked() -> None:
    """Test generating audio with mocked response and `content_blocks` translation."""
    mock_response = GenerateContentResponse(
        candidates=[
            Candidate(
                # Empty content when audio is in additional_kwargs
                content=Content(parts=[]),
                finish_reason="STOP",
            )
        ],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=5,
            total_token_count=15,
        ),
    )

    wav_bytes = (  # (minimal WAV header)
        b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
        b"\x44\xac\x00\x00\x88X\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        response_modalities=[Modality.AUDIO],
    )
    assert llm.client is not None

    with patch.object(
        llm.client.models, "generate_content", return_value=mock_response
    ):
        with patch(
            "langchain_google_genai.chat_models._parse_response_candidate"
        ) as mock_parse:
            mock_parse.return_value = AIMessage(
                content="",
                additional_kwargs={"audio": wav_bytes},
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                },
                response_metadata={"model_provider": "google_genai"},
            )

            result = llm.invoke(
                "Please say The quick brown fox jumps over the lazy dog",
            )

    assert isinstance(result, AIMessage)
    assert result.content == ""
    audio_data = result.additional_kwargs.get("audio")
    assert isinstance(audio_data, bytes)
    assert len(audio_data) >= 12
    assert audio_data[0:4] == b"RIFF"
    assert audio_data[8:12] == b"WAVE"

    # Test content_blocks translation to AudioContentBlock
    blocks = result.content_blocks
    audio_blocks = [block for block in blocks if block["type"] == "audio"]
    assert len(audio_blocks) >= 1
    audio_block = audio_blocks[0]
    assert audio_block["type"] == "audio"
    assert "base64" in audio_block
    assert audio_block["base64"] == base64.b64encode(wav_bytes).decode()


def test_auto_audio_modality_for_tts_models() -> None:
    """Test that TTS models automatically set output modality to AUDIO."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-preview-tts",
        google_api_key=SecretStr(FAKE_API_KEY),
        # Note: NOT setting response_modalities explicitly
    )
    assert llm.client is not None

    # Mock the generate_content method to capture the config
    with patch.object(llm.client.models, "generate_content") as mock_generate:
        mock_response = GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(parts=[Part.from_text(text="test")]),
                    finish_reason="STOP",
                )
            ],
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_token_count=10,
                candidates_token_count=5,
                total_token_count=15,
            ),
        )
        mock_generate.return_value = mock_response

        llm.invoke("test message")

        # Verify that generate_content was called with AUDIO in response_modalities
        assert mock_generate.called
        call_kwargs = mock_generate.call_args.kwargs
        config = call_kwargs.get("config")
        assert config is not None
        assert config.response_modalities == ["AUDIO"]


def test_explicit_modality_overrides_tts_default() -> None:
    """Test that explicitly setting `response_modalities` overrides TTS auto-config."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-preview-tts",
        google_api_key=SecretStr(FAKE_API_KEY),
        response_modalities=[Modality.TEXT],  # Explicitly set to TEXT
    )
    assert llm.client is not None

    # Mock the generate_content method to capture the config
    with patch.object(llm.client.models, "generate_content") as mock_generate:
        mock_response = GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(parts=[Part.from_text(text="test")]),
                    finish_reason="STOP",
                )
            ],
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_token_count=10,
                candidates_token_count=5,
                total_token_count=15,
            ),
        )
        mock_generate.return_value = mock_response

        llm.invoke("test message")

        # Verify that generate_content was called with TEXT (not AUDIO)
        assert mock_generate.called
        call_kwargs = mock_generate.call_args.kwargs
        config = call_kwargs.get("config")
        assert config is not None
        assert config.response_modalities == ["TEXT"]


def test_tts_default_speech_config() -> None:
    """Test that TTS models default `speech_config` to prebuilt voice `Kore`."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-preview-tts",
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    request = llm._prepare_request([HumanMessage(content="Hello")])
    config = request["config"]
    assert config.response_modalities == ["AUDIO"]
    assert config.speech_config == SpeechConfig(
        voice_config=VoiceConfig(
            prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Kore")
        )
    )

    request_none = llm._prepare_request(
        [HumanMessage(content="Hello")], speech_config=None, voice_name=None
    )
    assert request_none["config"].speech_config == SpeechConfig(
        voice_config=VoiceConfig(
            prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Kore")
        )
    )


def test_tts_speech_config_kwarg_preserved() -> None:
    """Test that per-call `speech_config` is not overwritten by TTS defaults."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-preview-tts",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    custom_sc = SpeechConfig(
        voice_config=VoiceConfig(
            prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Zephyr")
        ),
        language_code="en-US",
    )

    request = llm._prepare_request(
        [HumanMessage(content="Hello")], speech_config=custom_sc
    )
    assert request["config"].response_modalities == ["AUDIO"]
    assert request["config"].speech_config == custom_sc

    # Dict form is validated and preserved as well
    dict_sc = {"voice_config": {"prebuilt_voice_config": {"voice_name": "Fenrir"}}}
    request_dict = llm._prepare_request(
        [HumanMessage(content="Hello")], speech_config=dict_sc
    )
    assert request_dict["config"].speech_config == SpeechConfig(
        voice_config=VoiceConfig(
            prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Fenrir")
        )
    )

    # Multi-speaker speech_config on a -tts- preview model is preserved
    llm_preview = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-tts-preview",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    multi_sc = SpeechConfig(
        multi_speaker_voice_config=MultiSpeakerVoiceConfig(
            speaker_voice_configs=[
                SpeakerVoiceConfig(
                    speaker="Alice",
                    voice_config=VoiceConfig(
                        prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Kore")
                    ),
                ),
                SpeakerVoiceConfig(
                    speaker="Bob",
                    voice_config=VoiceConfig(
                        prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Puck")
                    ),
                ),
            ]
        )
    )
    request_multi = llm_preview._prepare_request(
        [HumanMessage(content="Hello")], speech_config=multi_sc
    )
    assert request_multi["config"].speech_config == multi_sc


def test_tts_voice_name_kwarg() -> None:
    """Test that `voice_name` configures `speech_config` without leaking."""
    llm_tts = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-preview-tts",
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    request = llm_tts._prepare_request(
        [HumanMessage(content="Hello")], voice_name="Puck"
    )
    assert request["config"].response_modalities == ["AUDIO"]
    assert request["config"].speech_config == SpeechConfig(
        voice_config=VoiceConfig(
            prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Puck")
        )
    )

    # Explicit speech_config takes precedence over voice_name
    custom_sc = SpeechConfig(
        voice_config=VoiceConfig(
            prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Zephyr")
        )
    )
    request_both = llm_tts._prepare_request(
        [HumanMessage(content="Hello")],
        speech_config=custom_sc,
        voice_name="Puck",
    )
    assert request_both["config"].speech_config == custom_sc

    # Non-TTS models also accept voice_name without leaking extra kwargs
    llm_standard = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    request_std = llm_standard._prepare_request(
        [HumanMessage(content="Hello")], voice_name="Puck"
    )
    assert request_std["config"].speech_config == SpeechConfig(
        voice_config=VoiceConfig(
            prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Puck")
        )
    )
    request_std_none = llm_standard._prepare_request(
        [HumanMessage(content="Hello")], voice_name=None
    )
    assert request_std_none["config"].speech_config is None


def test_tts_generation_config_voice_name_and_speech_config() -> None:
    """Test `voice_name` and `speech_config` inside `generation_config`."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-preview-tts",
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    request = llm._prepare_request(
        [HumanMessage(content="Hello")],
        generation_config={"voice_name": "Puck"},
    )
    assert request["config"].speech_config == SpeechConfig(
        voice_config=VoiceConfig(
            prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Puck")
        )
    )

    custom_sc = SpeechConfig(
        voice_config=VoiceConfig(
            prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Zephyr")
        )
    )
    request_both = llm._prepare_request(
        [HumanMessage(content="Hello")],
        generation_config={"speech_config": custom_sc, "voice_name": "Puck"},
    )
    assert request_both["config"].speech_config == custom_sc

    # Unrelated generation_config fields keep kwarg speech_config intact
    request_merge = llm._prepare_request(
        [HumanMessage(content="Hello")],
        speech_config=custom_sc,
        generation_config={"temperature": 0.5},
    )
    assert request_merge["config"].speech_config == custom_sc
    assert request_merge["config"].temperature == 0.5


def test_compat() -> None:
    block: types.TextContentBlock = {"type": "text", "text": "foo"}
    result = _convert_from_v1_to_generativelanguage_v1beta([block], "google_genai")
    expected = [{"text": "foo"}]
    assert result == expected

    block = {"type": "text", "text": "foo", "extras": {"signature": "bar"}}
    result = _convert_from_v1_to_generativelanguage_v1beta([block], "google_genai")
    expected = [{"text": "foo", "thought_signature": "bar"}]
    assert result == expected


def test_thought_signature_conversion() -> None:
    """Test comprehensive thought signature conversion scenarios."""

    # Test ReasoningContentBlock with signature
    reasoning_block = {
        "type": "reasoning",
        "reasoning": "Let me think about this...",
        "extras": {"signature": "signature123"},
    }
    result = _convert_from_v1_to_generativelanguage_v1beta(
        [reasoning_block],  # type: ignore[list-item]
        "google_genai",
    )
    expected = [
        {
            "thought": True,
            "text": "Let me think about this...",
            "thought_signature": "signature123",
        }
    ]
    assert result == expected

    # Test ReasoningContentBlock without signature (should be skipped)
    reasoning_without_sig = {
        "type": "reasoning",
        "reasoning": "Thinking without signature...",
        "extras": {},
    }
    result = _convert_from_v1_to_generativelanguage_v1beta(
        [reasoning_without_sig],  # type: ignore[list-item]
        "google_genai",
    )
    assert result == []

    # Without an extras key (should be skipped)
    reasoning_no_extras = {
        "type": "reasoning",
        "reasoning": "Thinking without extras...",
    }
    result = _convert_from_v1_to_generativelanguage_v1beta(
        [reasoning_no_extras],  # type: ignore[list-item]
        "google_genai",
    )
    assert result == []

    # Test TextContentBlock
    text_no_sig = {"type": "text", "text": "Hello world"}
    result = _convert_from_v1_to_generativelanguage_v1beta(
        [text_no_sig],  # type: ignore[list-item]
        "google_genai",
    )
    expected = [{"text": "Hello world"}]
    assert result == expected

    # Test TextContentBlock with empty signature
    text_empty_sig = {"type": "text", "text": "Hello", "extras": {"signature": ""}}
    result = _convert_from_v1_to_generativelanguage_v1beta(
        [text_empty_sig],  # type: ignore[list-item]
        "google_genai",
    )
    expected = [{"text": "Hello"}]
    assert result == expected

    # Test non-google_genai provider ignores signatures
    text_with_sig_other_provider = {
        "type": "text",
        "text": "foo",
        "extras": {"signature": "bar"},
    }
    result = _convert_from_v1_to_generativelanguage_v1beta(
        [text_with_sig_other_provider],  # type: ignore[list-item]
        "other_provider",
    )
    expected = [{"text": "foo"}]
    assert result == expected

    # Foreign reasoning blocks are dropped entirely (text and signature)
    reasoning_other_provider = {
        "type": "reasoning",
        "reasoning": "thinking...",
        "extras": {"signature": "sig123"},
    }
    result = _convert_from_v1_to_generativelanguage_v1beta(
        [reasoning_other_provider],  # type: ignore[list-item]
        "other_provider",
    )
    assert result == []


def test_compat_image_url_block() -> None:
    """Test that ImageContentBlock with url produces correct file_data."""
    block = {
        "type": "image",
        "url": "https://example.com/image.jpg",
        "mime_type": "image/png",
    }
    result = _convert_from_v1_to_generativelanguage_v1beta(
        [block],  # type: ignore[list-item]
        "google_genai",
    )
    assert len(result) == 1
    assert "file_data" in result[0]
    assert result[0]["file_data"]["file_uri"] == "https://example.com/image.jpg"
    assert result[0]["file_data"]["mime_type"] == "image/png"


def test_compat_file_url_block() -> None:
    """Test that FileContentBlock with url produces correct file_data."""
    block = {
        "type": "file",
        "url": "https://example.com/document.pdf",
        "mime_type": "application/pdf",
    }
    result = _convert_from_v1_to_generativelanguage_v1beta(
        [block],  # type: ignore[list-item]
        "google_genai",
    )
    assert len(result) == 1
    assert "file_data" in result[0]
    assert result[0]["file_data"]["file_uri"] == "https://example.com/document.pdf"
    assert result[0]["file_data"]["mime_type"] == "application/pdf"


def test_compat_image_url_block_non_google_provider() -> None:
    """Test that ImageContentBlock with url is ignored for non-google providers."""
    block = {
        "type": "image",
        "url": "https://example.com/image.jpg",
    }
    result = _convert_from_v1_to_generativelanguage_v1beta(
        [block],  # type: ignore[list-item]
        "other_provider",
    )
    assert result == []


def test_thought_signature_extraction_from_response() -> None:
    """Test thought signature extraction from API response Parts."""

    # Test thought part with signature
    binary_signature = b"test_signature_data"
    thought_part = Part(
        text="I need to think about this...",
        thought=True,
        thought_signature=binary_signature,
    )

    candidate = Candidate(content=Content(parts=[thought_part]))

    # Parse candidate (the function will extract signature if present)
    result = _parse_response_candidate(candidate, streaming=False)

    # Check that signature was extracted and base64 encoded
    assert isinstance(result.content, list)
    thinking_blocks = [
        b for b in result.content if isinstance(b, dict) and b.get("type") == "thinking"
    ]
    assert len(thinking_blocks) == 1
    assert "signature" in thinking_blocks[0]

    # Verify signature is base64 encoded
    extracted_sig = thinking_blocks[0]["signature"]
    assert extracted_sig == base64.b64encode(binary_signature).decode("ascii")

    # Test text part with signature
    text_part_with_sig = Part(
        text="Final answer here", thought_signature=binary_signature
    )

    candidate_text = Candidate(content=Content(parts=[text_part_with_sig]))
    result_text = _parse_response_candidate(candidate_text, streaming=False)

    assert isinstance(result_text.content, list)
    text_blocks = [
        b
        for b in result_text.content
        if isinstance(b, dict) and b.get("type") == "text"
    ]
    assert len(text_blocks) == 1
    assert "extras" in text_blocks[0]
    assert "signature" in text_blocks[0]["extras"]
    assert text_blocks[0]["extras"]["signature"] == base64.b64encode(
        binary_signature
    ).decode("ascii")

    # Test part without signature
    regular_part = Part(text="Regular text without signature")
    candidate_regular = Candidate(content=Content(parts=[regular_part]))
    result_regular = _parse_response_candidate(candidate_regular, streaming=False)

    # Should be simple string content without signatures
    assert isinstance(result_regular.content, str)
    assert result_regular.content == "Regular text without signature"

    # Test empty signature handling
    empty_sig_part = Part(text="Text with empty signature", thought_signature=b"")
    candidate_empty = Candidate(content=Content(parts=[empty_sig_part]))
    result_empty = _parse_response_candidate(candidate_empty, streaming=False)

    # Empty signature should be ignored
    assert isinstance(result_empty.content, str)
    assert result_empty.content == "Text with empty signature"

    # Test invalid signature handling (None bytes)
    invalid_sig_part = Part(text="Text with None signature", thought_signature=None)
    candidate_invalid = Candidate(content=Content(parts=[invalid_sig_part]))
    result_invalid = _parse_response_candidate(candidate_invalid, streaming=False)

    # None signature should be ignored
    assert isinstance(result_invalid.content, str)
    assert result_invalid.content == "Text with None signature"


def test_signature_round_trip_conversion() -> None:
    """Test complete round-trip signature handling in conversation context."""

    # Create a mock response with thought signature
    binary_sig = b"test_sig_data"
    mock_response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(
                    parts=[
                        Part(
                            text="I need to think...",
                            thought=True,
                            thought_signature=binary_sig,
                        ),
                        Part(text="Final answer", thought_signature=binary_sig),
                    ]
                )
            )
        ]
    )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        output_version="v1",
        include_thoughts=True,
    )
    assert llm.client is not None

    with patch.object(
        llm.client.models, "generate_content", return_value=mock_response
    ):
        result = llm.invoke("Test message")
        assert isinstance(result.content, list)
        sig_blocks = []
        for block in result.content:
            if isinstance(block, dict):
                if block.get("type") == "reasoning" and "signature" in block:
                    sig_blocks.append(block)
                elif block.get("extras") and "signature" in block["extras"]:
                    sig_blocks.append(block)

        assert len(sig_blocks) >= 1, (
            f"Expected signature blocks, got content: {result.content}"
        )

        with patch(
            "langchain_google_genai.chat_models._convert_from_v1_to_generativelanguage_v1beta"
        ) as mock_convert:
            from langchain_google_genai._compat import (
                _convert_from_v1_to_generativelanguage_v1beta as real_convert,
            )

            mock_convert.side_effect = real_convert

            conversation = [
                HumanMessage(content="First message"),
                result,
                HumanMessage(content="Follow up"),
            ]
            follow_up_response = GenerateContentResponse(
                candidates=[
                    Candidate(content=Content(parts=[Part(text="Follow up response")]))
                ]
            )

            with patch.object(
                llm.client.models, "generate_content", return_value=follow_up_response
            ):
                follow_up = llm.invoke(conversation)

            assert mock_convert.call_count >= 1
            calls_with_signatures = []
            for call in mock_convert.call_args_list:
                content_blocks, model_provider = call[0]
                if model_provider == "google_genai":
                    for block in content_blocks:
                        if isinstance(block, dict):
                            if block.get("type") == "reasoning" and block.get(
                                "extras", {}
                            ).get("signature"):
                                calls_with_signatures.append(call)
                                break
                            if block.get("type") == "text" and block.get(
                                "extras", {}
                            ).get("signature"):
                                calls_with_signatures.append(call)
                                break

            assert len(calls_with_signatures) >= 1, (
                "Expected at least one call to convert signatures"
            )

            assert isinstance(follow_up, AIMessage)
            assert follow_up.content is not None


def test_parse_response_candidate_adds_index_to_signature() -> None:
    part1 = Part(text="Thinking...", thought=True)
    sig = b"mysig"
    part2 = Part(
        function_call=FunctionCall(name="tool", args={}), thought_signature=sig
    )

    candidate = Candidate(content=Content(parts=[part1, part2]))

    msg = _parse_response_candidate(candidate)
    function_call_map = msg.additional_kwargs[
        "__gemini_function_call_thought_signatures__"
    ]
    tool_call_id = msg.tool_calls[0]["id"]
    assert function_call_map[tool_call_id] == base64.b64encode(sig).decode("ascii")


def test_parse_chat_history_uses_index_for_signature() -> None:
    sig_bytes = b"dummy_signature"
    sig_b64 = base64.b64encode(sig_bytes).decode("ascii")
    content = [{"type": "thinking", "thinking": "I should use the tool."}]

    tool_calls = [{"name": "my_tool", "args": {"param": "value"}, "id": "call_1"}]

    message = AIMessage(
        content=content,  # type: ignore[arg-type]
        tool_calls=tool_calls,
        additional_kwargs={
            "__gemini_function_call_thought_signatures__": {"call_1": sig_b64}
        },
    )

    _, formatted_messages = _parse_chat_history([message])
    model_content = formatted_messages[0]
    assert model_content.role == "model"
    assert model_content.parts is not None
    assert len(model_content.parts) == 2

    thinking_part = model_content.parts[0]
    assert thinking_part.thought is True
    assert thinking_part.text == "I should use the tool."

    function_part = model_content.parts[1]
    assert function_part.function_call is not None
    assert function_part.function_call.name == "my_tool"
    assert function_part.thought_signature == sig_bytes


@pytest.mark.parametrize(
    ("content", "expected_text", "expected_thought", "expected_signature"),
    [
        pytest.param(
            "Let me look that up.",
            "Let me look that up.",
            None,
            None,
            id="string",
        ),
        pytest.param(
            [{"type": "text", "text": "One moment."}],
            "One moment.",
            None,
            None,
            id="text-block",
        ),
        pytest.param(
            [{"type": "thinking", "thinking": "Thinking.", "signature": "c2ln"}],
            "Thinking.",
            True,
            b"sig",
            id="v0-thinking",
        ),
        pytest.param(
            [
                {
                    "type": "reasoning",
                    "reasoning": "Thinking.",
                    "extras": {"signature": "c2ln"},
                }
            ],
            "Thinking.",
            True,
            b"sig",
            id="v1-reasoning",
        ),
    ],
)
def test_parse_chat_history_tool_calls_preserves_content(
    content: str | list[str | dict[Any, Any]],
    expected_text: str,
    expected_thought: bool | None,
    expected_signature: bytes | None,
) -> None:
    """Preserve assistant content beside tool calls (regression for #1706)."""
    message = AIMessage(
        content=content,
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].text == expected_text
    assert parts[0].thought is expected_thought
    assert parts[0].thought_signature == expected_signature
    assert parts[1].function_call is not None


def test_parse_chat_history_tool_calls_v1_content_blocks_round_trip() -> None:
    """Preserve signed reasoning through v1 projection (regression for #1964)."""
    sig_bytes = b"thinking_signature"
    sig_b64 = base64.b64encode(sig_bytes).decode("ascii")
    message = AIMessage(
        content=[
            {"type": "thinking", "thinking": "Let me think.", "signature": sig_b64}
        ],
        tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}],
        response_metadata={"model_provider": "google_genai"},
    )
    v1_message = message.model_copy(
        update={
            "content": message.content_blocks,
            "response_metadata": {
                **message.response_metadata,
                "output_version": "v1",
            },
        }
    )
    assert v1_message.content[0]["type"] == "reasoning"  # type: ignore[index]
    assert any(
        isinstance(block, dict) and block.get("type") == "tool_call"
        for block in v1_message.content
    )

    _, formatted_messages = _parse_chat_history([v1_message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    thought_parts = [part for part in parts if part.thought]
    function_call_parts = [part for part in parts if part.function_call]
    assert len(thought_parts) == 1
    assert len(function_call_parts) == 1
    assert thought_parts[0].text == "Let me think."
    assert thought_parts[0].thought_signature == sig_bytes
    assert function_call_parts[0].function_call is not None
    assert function_call_parts[0].function_call.name == "search"
    assert function_call_parts[0].function_call.args == {"q": "x"}


def test_parse_chat_history_tool_calls_normalizes_anthropic_tool_use() -> None:
    message = AIMessage(
        content=[
            {"type": "text", "text": "Let me look that up."},
            {
                "type": "tool_use",
                "id": "call_1",
                "name": "search",
                "input": {"q": "x"},
            },
        ],
        tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}],
        response_metadata={"model_provider": "anthropic"},
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].text == "Let me look that up."
    assert parts[1].function_call is not None
    assert parts[1].function_call.name == "search"
    assert parts[1].function_call.args == {"q": "x"}


def test_parse_chat_history_tool_calls_drops_invalid_foreign_calls() -> None:
    message = AIMessage(
        content=[
            {
                "type": "function_call",
                "name": "search",
                "arguments": "{}",
                "call_id": "call_1",
                "id": "fc_1",
            },
            {
                "type": "function_call",
                "name": "broken",
                "arguments": "{",
                "call_id": "call_bad",
                "id": "fc_bad",
            },
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        invalid_tool_calls=[
            {
                "name": "broken",
                "args": "{",
                "id": "call_bad",
                "error": "Invalid JSON",
            }
        ],
        response_metadata={"model_provider": "openai"},
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].function_call is not None
    assert parts[0].function_call.name == "search"


def test_parse_chat_history_tool_calls_drops_foreign_web_search_pair() -> None:
    message = AIMessage(
        content=[
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {
                    "type": "search",
                    "query": "weather",
                    "sources": [{"type": "url", "url": "https://example.com/weather"}],
                },
            },
            {
                "type": "function_call",
                "name": "lookup",
                "arguments": "{}",
                "call_id": "call_1",
                "id": "fc_1",
            },
        ],
        tool_calls=[{"name": "lookup", "args": {}, "id": "call_1"}],
        response_metadata={"model_provider": "openai"},
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].function_call is not None
    assert parts[0].function_call.name == "lookup"
    assert parts[0].code_execution_result is None


def test_parse_chat_history_tool_calls_keeps_foreign_code_interpreter_pair() -> None:
    message = AIMessage(
        content=[
            {
                "type": "code_interpreter_call",
                "id": "ci_1",
                "code": "print(1)",
                "outputs": ["1"],
                "status": "completed",
            },
            {
                "type": "function_call",
                "name": "lookup",
                "arguments": "{}",
                "call_id": "call_1",
                "id": "fc_1",
            },
        ],
        tool_calls=[{"name": "lookup", "args": {}, "id": "call_1"}],
        response_metadata={"model_provider": "openai"},
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 3
    assert parts[0].executable_code is not None
    assert parts[0].executable_code.code == "print(1)"
    assert parts[1].code_execution_result is not None
    assert parts[1].code_execution_result.output == "['1']"
    assert parts[2].function_call is not None
    assert parts[2].function_call.name == "lookup"


@pytest.mark.parametrize(
    ("output_version", "content"),
    [
        pytest.param(
            None,
            [{"type": "redacted_thinking", "data": "encrypted"}],
            id="v0",
        ),
        pytest.param(
            "v1",
            [
                {
                    "type": "non_standard",
                    "value": {"type": "redacted_thinking", "data": "encrypted"},
                }
            ],
            id="v1",
        ),
    ],
)
def test_parse_chat_history_tool_calls_drops_foreign_non_standard_block(
    output_version: str | None,
    content: list[str | dict[Any, Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    response_metadata = {"model_provider": "anthropic"}
    if output_version is not None:
        response_metadata["output_version"] = output_version
    message = AIMessage(
        content=content,
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata=response_metadata,
    )

    with caplog.at_level(logging.WARNING):
        _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].function_call is not None
    assert "Dropping" in caplog.text


def test_parse_chat_history_without_tool_calls_drops_foreign_non_standard() -> None:
    signature = base64.b64encode(b"anthropic_signature").decode("ascii")
    message = AIMessage(
        content=[
            {"type": "text", "text": "Visible response."},
            {
                "type": "non_standard",
                "value": {
                    "type": "thinking",
                    "thinking": "Private reasoning.",
                    "signature": signature,
                },
            },
        ],
        response_metadata={"model_provider": "anthropic"},
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].text == "Visible response."
    assert parts[0].thought_signature is None


@pytest.mark.parametrize(
    ("output_version", "content"),
    [
        pytest.param(
            None,
            [{"type": "media", "mime_type": "image/png", "data": "invalid!!"}],
            id="v0",
        ),
        pytest.param(
            "v1",
            [{"type": "image", "mime_type": "image/png", "base64": "invalid!!"}],
            id="v1",
        ),
    ],
)
def test_parse_chat_history_drops_malformed_foreign_media(
    output_version: str | None,
    content: list[str | dict[Any, Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Drop malformed foreign media without losing an otherwise valid tool call."""
    response_metadata = {"model_provider": "openai"}
    if output_version is not None:
        response_metadata["output_version"] = output_version
    message = AIMessage(
        content=content,
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata=response_metadata,
    )

    with caplog.at_level(logging.WARNING):
        _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].function_call is not None
    assert "Dropping" in caplog.text


def test_parse_chat_history_falls_back_for_foreign_server_tools(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Avoid a partless model turn when every foreign server-tool block is dropped."""
    message = AIMessage(
        content=[
            {
                "type": "server_tool_call",
                "name": "web_search",
                "id": "srv_1",
                "args": {"query": "x"},
            },
            {
                "type": "server_tool_result",
                "tool_call_id": "srv_1",
                "status": "success",
                "output": {},
            },
        ],
        response_metadata={"model_provider": "anthropic"},
    )

    with caplog.at_level(logging.WARNING):
        _, formatted_messages = _parse_chat_history(
            [HumanMessage("hi"), message, HumanMessage("again")],
            model=MODEL_NAME,
        )

    parts = formatted_messages[1].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].text == ""
    assert "AI message at index 1" in caplog.text
    assert "2 content block(s) were dropped" in caplog.text


def test_parse_chat_history_falls_back_for_unsupported_vertex_gcs() -> None:
    """Avoid a partless model turn when Developer API replay drops Vertex GCS."""
    message = AIMessage(
        content=[
            {
                "type": "file_data",
                "file_uri": "gs://bucket/document.pdf",
                "mime_type": "application/pdf",
            }
        ],
        response_metadata={"model_provider": "google_vertexai"},
    )

    _, formatted_messages = _parse_chat_history(
        [HumanMessage("hi"), message, HumanMessage("again")],
        model=MODEL_NAME,
    )

    parts = formatted_messages[1].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].text == ""


def test_parse_chat_history_falls_back_for_unsigned_v1_reasoning() -> None:
    """Avoid a partless model turn when v1 reasoning has no thought signature."""
    message = AIMessage(
        content=[{"type": "reasoning", "reasoning": "hmm"}],
        response_metadata={
            "model_provider": "google_genai",
            "output_version": "v1",
        },
    )

    _, formatted_messages = _parse_chat_history(
        [HumanMessage("hi"), message, HumanMessage("again")],
        model=MODEL_NAME,
    )

    parts = formatted_messages[1].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].text == ""


def test_parse_chat_history_falls_back_for_invalid_unknown_provider_media() -> None:
    """Avoid a partless model turn when the only unknown-provider block is invalid."""
    message = AIMessage(
        content=[
            {
                "type": "media",
                "mime_type": "image/png",
                "data": "not valid base64!!",
            }
        ]
    )

    _, formatted_messages = _parse_chat_history(
        [HumanMessage("hi"), message, HumanMessage("again")],
        model=MODEL_NAME,
    )

    parts = formatted_messages[1].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].text == ""


def test_filter_messages_empty_foreign_vertex_model_turn_remains_replayable() -> None:
    """Preserve the Vertex empty-content workaround through foreign block filtering."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=FAKE_API_KEY,
        project="test-project",
        vertexai=True,
    )
    message = AIMessage(
        content=[],
        response_metadata={"model_provider": "anthropic"},
    )

    request = llm._prepare_request([HumanMessage("hi"), message, HumanMessage("again")])

    parts = request["contents"][1].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].text == ""


@pytest.mark.parametrize(
    ("output_version", "content"),
    [
        pytest.param(
            None,
            [{"type": "media", "mime_type": "image/png", "data": "invalid!!"}],
            id="v0",
        ),
        pytest.param(
            "v1",
            [{"type": "image", "mime_type": "image/png", "base64": "invalid!!"}],
            id="v1",
        ),
    ],
)
def test_parse_chat_history_rejects_malformed_native_media(
    output_version: str | None,
    content: list[str | dict[Any, Any]],
) -> None:
    """Keep native replay strict so invalid input cannot silently change a request."""
    response_metadata = {"model_provider": "google_genai"}
    if output_version is not None:
        response_metadata["output_version"] = output_version
    message = AIMessage(
        content=content,
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata=response_metadata,
    )

    with pytest.raises(ValueError, match="valid base64"):
        _parse_chat_history([message])


def test_convert_to_parts_still_raises_on_unknown_type() -> None:
    with pytest.raises(ValueError, match="Unrecognized message part type: bogus"):
        _convert_to_parts([{"type": "bogus"}])


@pytest.mark.parametrize(
    ("message_type", "content"),
    [
        pytest.param(
            HumanMessage,
            [{"text": "hi", "index": 0}],
            id="human-index",
        ),
        pytest.param(
            HumanMessage,
            [{"text": "hi", "id": "x"}],
            id="human-id",
        ),
        pytest.param(
            SystemMessage,
            [{"text": "hi", "index": 0}],
            id="system-index",
        ),
        pytest.param(
            SystemMessage,
            [{"text": "hi", "id": "x"}],
            id="system-id",
        ),
    ],
)
def test_parse_chat_history_tolerates_extra_keys_in_typeless_parts(
    message_type: type[HumanMessage] | type[SystemMessage],
    content: list[str | dict[Any, Any]],
) -> None:
    """Keep permissive typeless-dict fallback for human and system messages."""
    system_instruction, formatted_messages = _parse_chat_history(
        [message_type(content=content)]
    )

    if message_type is SystemMessage:
        assert system_instruction is not None
        parts = system_instruction.parts
    else:
        parts = formatted_messages[0].parts
    assert parts is not None
    assert parts == [Part(text=str(content[0]))]


def test_convert_to_parts_accepts_projected_typeless_text() -> None:
    """Keep valid projected text dictionaries on the v1beta conversion path."""
    parts = _convert_to_parts(
        [{"text": "hi"}],
        allow_v1beta_dicts=True,
    )

    assert parts == [Part(text="hi")]


def test_parse_chat_history_v1_projected_parts_round_trip() -> None:
    """Convert every projected v1beta replay shape into a real Gemini part."""
    projected_content = [
        {"text": "hi", "thought_signature": "c2ln"},
        {"inline_data": {"mime_type": "image/png", "data": "aW1hZ2U="}},
        {
            "file_data": {
                "mime_type": "application/pdf",
                "file_uri": "files/document",
            }
        },
        {"thought": True, "text": "Thinking."},
    ]
    message = AIMessage(
        content=[{"type": "text", "text": "source"}],
        response_metadata={
            "model_provider": "google_genai",
            "output_version": "v1",
        },
    )

    with patch(
        "langchain_google_genai.chat_models."
        "_convert_from_v1_to_generativelanguage_v1beta",
        return_value=projected_content,
    ):
        _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 4
    assert parts[0].text == "hi"
    assert parts[0].thought_signature == b"sig"
    assert parts[1].inline_data == Blob(mime_type="image/png", data=b"image")
    assert parts[2].file_data is not None
    assert parts[2].file_data.mime_type == "application/pdf"
    assert parts[2].file_data.file_uri == "files/document"
    assert parts[3].thought is True
    assert parts[3].text == "Thinking."


def test_parse_chat_history_rejects_malformed_native_v1beta_projection() -> None:
    """Surface invalid projected dictionaries during strict native v1 replay."""
    message = AIMessage(
        content=[{"type": "text", "text": "source"}],
        response_metadata={
            "model_provider": "google_genai",
            "output_version": "v1",
        },
    )

    with (
        patch(
            "langchain_google_genai.chat_models."
            "_convert_from_v1_to_generativelanguage_v1beta",
            return_value=[{"text": "hi", "index": 0}],
        ),
        pytest.raises(ValidationError),
    ):
        _parse_chat_history([message])


def test_parse_chat_history_drops_malformed_foreign_v1beta_projection(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Drop invalid projected dictionaries during lenient foreign v1 replay."""
    message = AIMessage(
        content=[{"type": "text", "text": "source"}],
        response_metadata={
            "model_provider": "openai",
            "output_version": "v1",
        },
    )

    with (
        patch(
            "langchain_google_genai.chat_models."
            "_convert_from_v1_to_generativelanguage_v1beta",
            return_value=[{"text": "hi", "id": "x"}],
        ),
        caplog.at_level(logging.WARNING),
    ):
        _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert parts == [Part(text="")]
    assert "Dropping content block that cannot be represented" in caplog.text


def test_parse_chat_history_preserves_human_non_standard_media() -> None:
    message = HumanMessage(
        content_blocks=[
            {
                "type": "non_standard",
                "value": {
                    "type": "media",
                    "mime_type": "image/png",
                    "data": base64.b64encode(b"image data").decode("ascii"),
                },
            }
        ]
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].inline_data is not None
    assert parts[0].inline_data.mime_type == "image/png"
    assert parts[0].inline_data.data == b"image data"


def test_parse_chat_history_preserves_native_ai_non_standard_media() -> None:
    message = AIMessage(
        content=[
            {
                "type": "non_standard",
                "value": {
                    "type": "media",
                    "mime_type": "audio/mpeg",
                    "file_uri": "files/native-audio",
                },
            }
        ],
        response_metadata={"model_provider": "google_genai"},
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].file_data is not None
    assert parts[0].file_data.mime_type == "audio/mpeg"
    assert parts[0].file_data.file_uri == "files/native-audio"


def test_parse_chat_history_tool_calls_drops_foreign_non_standard_media() -> None:
    message = AIMessage(
        content=[
            {
                "type": "media",
                "mime_type": "image/png",
                "data": base64.b64encode(b"foreign image").decode("ascii"),
            }
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={"model_provider": "openai"},
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].function_call is not None


@pytest.mark.parametrize("output_version", [None, "v1"])
def test_parse_chat_history_tool_calls_foreign_reasoning_block(
    output_version: str | None,
) -> None:
    """Drop foreign reasoning rather than replaying it as a thought (#1603).

    Both the v1 and non-v1 conversions must drop it: `output_version` is stamped by
    the producing integration, so it cannot decide whether foreign reasoning leaks.
    """
    response_metadata = {"model_provider": "openai"}
    if output_version:
        response_metadata["output_version"] = output_version
    message = AIMessage(
        content=[
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "I should search."}],
            }
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata=response_metadata,
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].function_call is not None


def test_parse_chat_history_drops_bedrock_v1_reasoning_block() -> None:
    """Bedrock chain-of-thought must not leak into Gemini requests."""
    bedrock_reply = AIMessage(
        content=[
            {
                "type": "reasoning_content",
                "reasoning_content": {
                    "text": "Considering Paris.",
                    "signature": "bedrock-sig",
                },
            },
            {"type": "text", "text": "Paris."},
        ],
        response_metadata={"model_provider": "bedrock_converse"},
    )
    # Restamp as v1 content so replay goes through the v1 converter rather than
    # the non-v1 path; both are covered, but this test pins the v1 one.
    for_gemini = bedrock_reply.model_copy(
        update={
            "content": bedrock_reply.content_blocks,
            "response_metadata": {
                **bedrock_reply.response_metadata,
                "output_version": "v1",
            },
        }
    )

    _, contents = _parse_chat_history(
        [
            HumanMessage(content="Capital of France?"),
            for_gemini,
            HumanMessage(content="Of Italy?"),
        ]
    )

    model = next(c for c in contents if c.role == "model")
    parts = model.parts
    assert parts is not None
    assert all(part.thought is not True for part in parts)
    assert [(part.thought, part.thought_signature, part.text) for part in parts] == [
        (None, None, "Paris.")
    ]


def test_convert_to_parts_openai_summary_reasoning_without_metadata() -> None:
    message = AIMessage(
        content=[
            {
                "type": "reasoning",
                "id": "rs_abc123",
                "summary": [
                    {"type": "summary_text", "text": "Let me think step by step..."}
                ],
            },
            {"type": "text", "text": "The answer is 4."},
        ],
        tool_calls=[],
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].thought is True
    assert parts[0].text == "Let me think step by step..."
    assert parts[1].thought is not True
    assert parts[1].text == "The answer is 4."


def test_convert_to_parts_reasoning_summary_not_a_list_is_dropped() -> None:
    assert _convert_to_parts([{"type": "reasoning", "summary": "notalist"}]) == []


def test_parse_chat_history_tool_calls_unknown_provider_drops_foreign_block(
    caplog: pytest.LogCaptureFixture,
) -> None:
    message = AIMessage(
        content=[
            {"type": "text", "text": "Let me look that up."},
            {"type": "tool_use", "id": "call_1", "name": "search", "input": {}},
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
    )

    with caplog.at_level(logging.WARNING):
        _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].text == "Let me look that up."
    assert parts[1].function_call is not None
    assert parts[1].function_call.name == "search"
    assert "Dropping content block that cannot" in caplog.text


@pytest.mark.parametrize(
    ("model_provider", "output_version", "content", "expected"),
    [
        *[
            pytest.param(
                provider,
                None,
                [{"type": "thinking", "thinking": "Thinking.", "signature": "c2ln"}],
                [("Thinking.", True)],
                id=f"{provider}-v0-thinking",
            )
            for provider in ("google_genai", "google_vertexai")
        ],
        *[
            pytest.param(
                provider,
                "v1",
                [
                    {
                        "type": "reasoning",
                        "reasoning": "Thinking.",
                        "extras": {"signature": "c2ln"},
                    },
                    {
                        "type": "text",
                        "text": "Answer.",
                        "extras": {"signature": "c2ln"},
                    },
                ],
                [("Thinking.", True), ("Answer.", None)],
                id=f"{provider}-v1-content",
            )
            for provider in ("google_genai", "google_vertexai")
        ],
        *[
            pytest.param(
                "google_vertexai",
                output_version,
                [{"type": "text", "text": "Answer.", "thought_signature": "c2ln"}],
                [("Answer.", None)],
                id=f"vertex-text-{output_version or 'v0'}",
            )
            for output_version in (None, "v1")
        ],
    ],
)
def test_parse_chat_history_preserves_native_signatures(
    model_provider: str,
    output_version: str | None,
    content: list[str | dict[Any, Any]],
    expected: list[tuple[str, bool | None]],
) -> None:
    """Treat Vertex and Developer API signatures as the same native format."""
    response_metadata = {"model_provider": model_provider}
    if output_version is not None:
        response_metadata["output_version"] = output_version
    message = AIMessage(
        content=content,
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata=response_metadata,
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == len(expected) + 1
    assert [(part.text, part.thought) for part in parts[:-1]] == expected
    assert all(part.thought_signature == b"sig" for part in parts[:-1])
    assert parts[-1].function_call is not None


def test_parse_chat_history_tool_calls_v1_unknown_provider_preserves_signature() -> (
    None
):
    signature = base64.b64encode(b"checkpoint_sig").decode("ascii")
    message = AIMessage(
        content=[
            {
                "type": "reasoning",
                "reasoning": "Thinking.",
                "extras": {"signature": signature},
            }
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={"output_version": "v1"},
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].thought is True
    assert parts[0].text == "Thinking."
    assert parts[0].thought_signature == b"checkpoint_sig"
    assert parts[1].function_call is not None


def test_parse_chat_history_tool_calls_summary_reasoning_kept_without_metadata() -> (
    None
):
    message = AIMessage(
        content=[
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "I should search."}],
            }
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].thought is True
    assert parts[0].text == "I should search."


@pytest.mark.parametrize(
    ("block", "response_metadata", "expected_signature"),
    [
        pytest.param(
            {"type": "thinking", "thinking": "", "signature": "c2ln"},
            {},
            b"sig",
            id="v0-thinking",
        ),
        pytest.param(
            {"type": "reasoning", "reasoning": "", "extras": {"signature": "c2ln"}},
            {},
            b"sig",
            id="v0-reasoning",
        ),
        pytest.param(
            {"type": "text", "text": "", "extras": {"signature": "c2ln"}},
            {},
            b"sig",
            id="v0-text",
        ),
        pytest.param(
            {"type": "reasoning", "reasoning": "", "extras": {"signature": "c2ln"}},
            {"model_provider": "google_genai", "output_version": "v1"},
            b"sig",
            id="v1-signed",
        ),
        pytest.param(
            {"type": "reasoning", "reasoning": ""},
            {"model_provider": "google_genai", "output_version": "v1"},
            None,
            id="v1-unsigned",
        ),
    ],
)
def test_parse_chat_history_handles_empty_thought_blocks(
    block: dict[str, Any],
    response_metadata: dict[str, Any],
    expected_signature: bytes | None,
) -> None:
    """Retain signature-only thoughts while dropping genuinely empty thoughts."""
    message = AIMessage(
        content=[block],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata=response_metadata,
    )

    _, formatted_messages = _parse_chat_history(
        [message], model="gemini-3.1-pro-preview"
    )

    parts = formatted_messages[0].parts
    assert parts is not None
    content_parts = [part for part in parts if part.function_call is None]
    if expected_signature is None:
        assert content_parts == []
    else:
        assert len(content_parts) == 1
        assert content_parts[0].thought_signature == expected_signature
        assert content_parts[0].thought_signature != DUMMY_THOUGHT_SIGNATURE
    assert len([part for part in parts if part.function_call is not None]) == 1


@pytest.mark.parametrize(
    ("block", "expected_text", "expected_thought"),
    [
        pytest.param(
            {"type": "text", "text": "Looking it up."},
            "Looking it up.",
            None,
            id="text",
        ),
        pytest.param(
            # Foreign reasoning is dropped outright, not merely de-signatured.
            {"type": "reasoning", "reasoning": "I should search."},
            None,
            None,
            id="reasoning",
        ),
        pytest.param(
            {"type": "text", "text": ""},
            None,
            None,
            id="signature-only",
        ),
    ],
)
def test_parse_chat_history_strips_foreign_signatures(
    block: dict[str, Any],
    expected_text: str | None,
    expected_thought: bool | None,
) -> None:
    block["extras"] = {"signature": "b3BlbmFpX3NpZw=="}
    message = AIMessage(
        content=[block],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={"model_provider": "openai"},
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    content_parts = [part for part in parts if part.function_call is None]
    if expected_text is None:
        assert content_parts == []
    else:
        assert len(content_parts) == 1
        assert content_parts[0].text == expected_text
        assert content_parts[0].thought is expected_thought
        assert content_parts[0].thought_signature is None
    assert len([part for part in parts if part.function_call is not None]) == 1


def test_parse_chat_history_tool_calls_strips_tool_call_chunk_blocks() -> None:
    message = AIMessage(
        content=[
            {
                "type": "tool_call_chunk",
                "name": "search",
                "args": "{}",
                "id": "call_1",
                "index": 0,
            }
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len([p for p in parts if p.function_call]) == 1


@pytest.mark.parametrize("output_version", [None, "v1"])
@pytest.mark.parametrize("index", [0, None], ids=["indexed", "unindexed"])
def test_parse_chat_history_consumes_legacy_function_call_signature(
    output_version: str | None,
    index: int | None,
) -> None:
    """Map indexed and early unindexed signature sidecars to rebuilt calls."""
    signature = base64.b64encode(b"legacy_sig").decode("ascii")
    response_metadata = {"model_provider": "google_vertexai"}
    if output_version is not None:
        response_metadata["output_version"] = output_version
    signature_block: dict[str, Any] = {
        "type": "function_call_signature",
        "signature": signature,
    }
    if index is not None:
        signature_block["index"] = index
    message = AIMessage(
        content=[
            {"type": "text", "text": "Calling a tool."},
            signature_block,
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata=response_metadata,
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].text == "Calling a tool."
    assert parts[1].function_call is not None
    assert parts[1].thought_signature == b"legacy_sig"


@pytest.mark.parametrize(
    ("model_provider", "file_uri"),
    [
        ("google_genai", "files/abc"),
        ("google_vertexai", "gs://bucket/document.pdf"),
    ],
)
def test_parse_chat_history_tool_calls_normalizes_native_blocks(
    model_provider: str, file_uri: str
) -> None:
    message = AIMessage(
        content=[
            {
                "type": "file_data",
                "file_uri": file_uri,
                "mime_type": "application/pdf",
            },
            {
                "type": "function_call",
                "name": "search",
                "args": {"q": "x"},
                "id": "call_1",
            },
        ],
        tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}],
        response_metadata={"model_provider": model_provider},
    )

    _, formatted_messages = _parse_chat_history(
        [message], use_vertexai=model_provider == "google_vertexai"
    )

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].file_data is not None
    assert parts[0].file_data.file_uri == file_uri
    assert parts[0].file_data.mime_type == "application/pdf"
    assert parts[1].function_call is not None
    assert parts[1].function_call.name == "search"
    assert parts[1].function_call.args == {"q": "x"}


@pytest.mark.parametrize(
    "block",
    [
        pytest.param(
            {
                "type": "file_data",
                "file_uri": "gs://bucket/document.pdf",
                "mime_type": "application/pdf",
            },
            id="file-data",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": "gs://bucket/image.png"}},
            id="nested-image-url",
        ),
    ],
)
def test_parse_chat_history_drops_vertex_gcs_for_gemini_backend(
    block: dict[str, Any],
) -> None:
    """Filter Vertex-only GCS references according to the destination backend."""
    message = AIMessage(
        content=[block],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={"model_provider": "google_vertexai"},
    )

    _, formatted_messages = _parse_chat_history([message], use_vertexai=False)

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].function_call is not None


@pytest.mark.parametrize("vertexai", [False, True])
def test_prepare_request_checks_target_backend_for_vertex_gcs_history(
    vertexai: bool,
) -> None:
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=FAKE_API_KEY,
        project="test-project" if vertexai else None,
        vertexai=vertexai,
    )
    message = AIMessage(
        content=[
            {
                "type": "image",
                "url": "gs://bucket/image.png",
                "mime_type": "image/png",
            },
            {
                "type": "file",
                "url": "gs://bucket/document.pdf",
                "mime_type": "application/pdf",
            },
            {"type": "tool_call", "name": "search", "args": {}, "id": "call_1"},
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={
            "model_provider": "google_vertexai",
            "output_version": "v1",
        },
    )

    request = llm._prepare_request([message])

    parts = request["contents"][0].parts
    assert parts is not None
    file_uris = [
        part.file_data.file_uri for part in parts if part.file_data is not None
    ]
    expected_uris = (
        ["gs://bucket/image.png", "gs://bucket/document.pdf"] if vertexai else []
    )
    assert file_uris == expected_uris
    assert len([part for part in parts if part.function_call is not None]) == 1


@pytest.mark.parametrize(
    ("block", "output_version", "expected_uri", "expected_mime_type"),
    [
        pytest.param(
            {
                "type": "media",
                "file_uri": "files/native-audio",
                "mime_type": "audio/mpeg",
            },
            None,
            "files/native-audio",
            "audio/mpeg",
            id="v0-media",
        ),
        pytest.param(
            {
                "type": "non_standard",
                "value": {
                    "type": "media",
                    "file_uri": "files/native-audio",
                    "mime_type": "audio/mpeg",
                },
            },
            "v1",
            "files/native-audio",
            "audio/mpeg",
            id="v1-non-standard-media",
        ),
        pytest.param(
            {"type": "file", "file_id": "files/abc", "mime_type": "application/pdf"},
            "v1",
            "files/abc",
            "application/pdf",
            id="v1-file-id",
        ),
    ],
)
def test_parse_chat_history_replays_native_file_blocks(
    block: dict[str, Any],
    output_version: str | None,
    expected_uri: str,
    expected_mime_type: str,
) -> None:
    """Replay native file shapes that core may otherwise wrap as non-standard."""
    response_metadata = {"model_provider": "google_genai"}
    call_block_type = "function_call"
    if output_version is not None:
        response_metadata["output_version"] = output_version
        call_block_type = "tool_call"
    message = AIMessage(
        content=[
            block,
            {"type": call_block_type, "name": "search", "args": {}, "id": "call_1"},
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata=response_metadata,
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].file_data is not None
    assert parts[0].file_data.file_uri == expected_uri
    assert parts[0].file_data.mime_type == expected_mime_type
    assert parts[1].function_call is not None


def test_parse_chat_history_tool_calls_v1_foreign_file_id_dropped() -> None:
    message = AIMessage(
        content=[
            {
                "type": "file",
                "file_id": "file-openai-abc",
                "mime_type": "application/pdf",
            },
            {"type": "tool_call", "name": "search", "args": {}, "id": "call_1"},
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={
            "model_provider": "openai",
            "output_version": "v1",
        },
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].function_call is not None
    assert parts[0].function_call.name == "search"


def test_parse_chat_history_tool_calls_v1_text_signature_decoded() -> None:
    signature = base64.b64encode(b"text_sig").decode("ascii")
    message = AIMessage(
        content=[
            {"type": "text", "text": "hi", "extras": {"signature": signature}},
            {"type": "tool_call", "name": "search", "args": {}, "id": "call_1"},
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={
            "model_provider": "google_genai",
            "output_version": "v1",
        },
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert parts[0].text == "hi"
    assert parts[0].thought_signature == b"text_sig"


@pytest.mark.parametrize(
    ("block", "expected_mime_type", "expected_data"),
    [
        pytest.param(
            {"type": "image", "base64": "aGVsbG8=", "mime_type": "image/png"},
            "image/png",
            b"hello",
            id="image",
        ),
        pytest.param(
            {"type": "file", "base64": "d29ybGQ=", "mime_type": "text/plain"},
            "text/plain",
            b"world",
            id="file",
        ),
    ],
)
def test_parse_chat_history_tool_calls_v1_preserves_inline_media(
    block: dict[str, Any],
    expected_mime_type: str,
    expected_data: bytes,
) -> None:
    """Convert projected v1beta media dictionaries into real Gemini media parts."""
    message = AIMessage(
        content=[
            block,
            {"type": "tool_call", "id": "call_1", "name": "search", "args": {}},
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={
            "model_provider": "google_genai",
            "output_version": "v1",
        },
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].inline_data is not None
    assert parts[0].inline_data.mime_type == expected_mime_type
    assert parts[0].inline_data.data == expected_data
    assert parts[0].text is None
    assert parts[1].function_call is not None


def test_parse_chat_history_tool_calls_v1_preserves_code_execution() -> None:
    """Keep projected code execution separate from the rebuilt function call."""
    message = AIMessage(
        content=[
            {
                "type": "server_tool_call",
                "name": "code_interpreter",
                "args": {"code": "print(1)", "language": "python"},
                "id": "srv_1",
            },
            {
                "type": "server_tool_result",
                "extras": {"block_type": "code_execution_result", "outcome": 1},
                "output": "1",
            },
            {"type": "tool_call", "id": "call_1", "name": "search", "args": {}},
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={
            "model_provider": "google_genai",
            "output_version": "v1",
        },
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 3
    executable_part = parts[0]
    assert executable_part.executable_code is not None
    assert executable_part.executable_code.code == "print(1)"
    assert executable_part.executable_code.language == Language.PYTHON
    result_part = parts[1]
    assert result_part.code_execution_result is not None
    assert result_part.code_execution_result.output == "1"
    assert result_part.code_execution_result.outcome == (
        CodeExecutionResultOutcome.OUTCOME_OK
    )
    assert parts[2].function_call is not None


@pytest.mark.parametrize("output_version", [None, "v1"])
def test_parse_chat_history_tool_calls_skips_empty_text(
    output_version: str | None,
) -> None:
    response_metadata = {"model_provider": "google_genai"}
    if output_version is not None:
        response_metadata["output_version"] = output_version
    message = AIMessage(
        content=[{"type": "text", "text": ""}],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata=response_metadata,
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].function_call is not None


def test_parse_chat_history_tool_calls_v1_no_duplicate_function_calls() -> None:
    """Emit calls once when both v1 content and `tool_calls` contain them."""
    message = AIMessage(
        content="Searching now.",
        tool_calls=[
            {"name": "search", "args": {"q": "a"}, "id": "call_1"},
            {"name": "search", "args": {"q": "b"}, "id": "call_2"},
        ],
        response_metadata={"model_provider": "google_genai"},
    )
    v1_message = message.model_copy(
        update={
            "content": message.content_blocks,
            "response_metadata": {
                **message.response_metadata,
                "output_version": "v1",
            },
        }
    )
    assert any(
        isinstance(block, dict) and block.get("type") == "tool_call"
        for block in v1_message.content
    )

    _, formatted_messages = _parse_chat_history([v1_message])

    parts = formatted_messages[0].parts
    assert parts is not None
    function_call_parts = [part for part in parts if part.function_call]
    assert len(function_call_parts) == 2
    assert function_call_parts[0].function_call is not None
    assert function_call_parts[1].function_call is not None
    assert function_call_parts[0].function_call.args == {"q": "a"}
    assert function_call_parts[1].function_call.args == {"q": "b"}
    assert [part for part in parts if part.text == "Searching now."]


def test_system_message_only_raises_error() -> None:
    """Test that invoking with only a `SystemMessage` raises a helpful error."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    # Should raise ValueError when only SystemMessage is provided
    with pytest.raises(
        ValueError,
        match=r"contents are required\.",
    ):
        llm.invoke([SystemMessage(content="You are a helpful assistant")])


def test_convert_to_parts_text_only() -> None:
    """Test `_convert_to_parts` with text content."""
    # Test single string
    result = _convert_to_parts("Hello, world!")
    assert len(result) == 1
    assert result[0].text == "Hello, world!"
    assert result[0].inline_data is None
    # Test list of strings
    result = _convert_to_parts(["Hello", "world", "!"])
    assert len(result) == 3
    assert result[0].text == "Hello"
    assert result[1].text == "world"
    assert result[2].text == "!"


def test_convert_to_parts_text_content_block() -> None:
    """Test `_convert_to_parts` with text content blocks."""
    content = [{"type": "text", "text": "Hello, world!"}]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].text == "Hello, world!"


def test_convert_to_parts_image_url() -> None:
    """Test `_convert_to_parts` with `image_url` content blocks."""
    content = [{"type": "image_url", "image_url": {"url": SMALL_VIEWABLE_BASE64_IMAGE}}]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].inline_data is not None
    assert result[0].inline_data.mime_type == "image/png"


def test_convert_to_parts_image_url_string() -> None:
    """Test `_convert_to_parts` with `image_url` as string."""
    content = [{"type": "image_url", "image_url": SMALL_VIEWABLE_BASE64_IMAGE}]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].inline_data is not None
    assert result[0].inline_data.mime_type == "image/png"


def test_convert_to_parts_file_data_url() -> None:
    """Test `_convert_to_parts` with file data URL."""
    content = [
        {
            "type": "file",
            "source_type": "url",
            "url": "https://example.com/image.jpg",
            "mime_type": "image/jpeg",
        }
    ]
    with patch("langchain_google_genai.chat_models.ImageBytesLoader") as mock_loader:
        mock_loader_instance = Mock()
        mock_loader_instance._bytes_from_url.return_value = b"fake_image_data"
        mock_loader.return_value = mock_loader_instance
        result = _convert_to_parts(content)
        assert len(result) == 1
        assert result[0].inline_data is not None
        assert result[0].inline_data.mime_type == "image/jpeg"
        assert result[0].inline_data.data == b"fake_image_data"


def test_convert_to_parts_file_data_base64() -> None:
    """Test `_convert_to_parts` with file data base64."""
    content = [
        {
            "type": "file",
            "source_type": "base64",
            "data": "SGVsbG8gV29ybGQ=",  # "Hello World" in base64
            "mime_type": "text/plain",
        }
    ]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].inline_data is not None
    assert result[0].inline_data.mime_type == "text/plain"
    assert result[0].inline_data.data == b"Hello World"


def test_convert_to_parts_file_data_auto_mime_type() -> None:
    """Test `_convert_to_parts` with auto-detected mime type."""
    content = [
        {
            "type": "file",
            "source_type": "base64",
            "data": "SGVsbG8gV29ybGQ=",
            # No mime_type specified, should be auto-detected
        }
    ]
    with patch("langchain_google_genai.chat_models.mimetypes.guess_type") as mock_guess:
        mock_guess.return_value = ("text/plain", None)
        result = _convert_to_parts(content)
        assert len(result) == 1
        assert result[0].inline_data is not None
        assert result[0].inline_data.mime_type == "text/plain"


def test_convert_to_parts_file_with_file_id() -> None:
    """Test `_convert_to_parts` with `FileContentBlock` containing `file_id`."""
    content = [
        {
            "type": "file",
            "file_id": "files/abc123xyz",
            "mime_type": "application/pdf",
        }
    ]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].file_data is not None
    assert result[0].file_data.file_uri == "files/abc123xyz"
    assert result[0].file_data.mime_type == "application/pdf"


def test_convert_to_parts_file_with_file_id_default_mime_type() -> None:
    """Test `_convert_to_parts` with `file_id` but no `mime_type` specified."""
    content = [
        {
            "type": "file",
            "file_id": "files/xyz789",
        }
    ]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].file_data is not None
    assert result[0].file_data.file_uri == "files/xyz789"
    assert result[0].file_data.mime_type == "application/octet-stream"


def test_convert_to_parts_media_with_data() -> None:
    """Test `_convert_to_parts` with media type containing data."""
    content = [{"type": "media", "mime_type": "video/mp4", "data": b"fake_video_data"}]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].inline_data is not None
    assert result[0].inline_data.mime_type == "video/mp4"
    assert result[0].inline_data.data == b"fake_video_data"


def test_convert_to_parts_media_with_file_uri() -> None:
    """Test `_convert_to_parts` with media type containing file_uri."""
    content = [
        {
            "type": "media",
            "mime_type": "application/pdf",
            "file_uri": "gs://bucket/file.pdf",
        }
    ]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].file_data is not None
    assert result[0].file_data.mime_type == "application/pdf"
    assert result[0].file_data.file_uri == "gs://bucket/file.pdf"


def test_convert_to_parts_media_with_video_metadata() -> None:
    """Test `_convert_to_parts` with media type containing video metadata."""
    content = [
        {
            "type": "media",
            "mime_type": "video/mp4",
            "file_uri": "gs://bucket/video.mp4",
            "video_metadata": {"start_offset": "10s", "end_offset": "20s"},
        }
    ]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].file_data is not None
    assert result[0].video_metadata is not None
    assert result[0].video_metadata.start_offset == "10s"
    assert result[0].video_metadata.end_offset == "20s"


@pytest.mark.parametrize(
    "video_metadata",
    [
        {"start_offset": "1s", "end_offset": "5s"},
        {"start_offset": "0s", "end_offset": "0s"},
        {"start_offset": 0, "end_offset": 10},
        {"start_offset": {"seconds": 1}, "end_offset": {"seconds": 5}},
        {"startOffset": "1s", "endOffset": "5s"},
        {},
        {"end_offset": "5s"},
        {"start_offset": "1s"},
    ],
)
def test_validate_video_metadata_accepts_valid_offsets(
    video_metadata: dict,
) -> None:
    _validate_video_metadata(video_metadata)


@pytest.mark.parametrize(
    ("video_metadata", "expected_substring"),
    [
        (
            {"start_offset": "-1s", "end_offset": "5s"},
            "start_offset must be non-negative",
        ),
        (
            {"start_offset": "0s", "end_offset": "-1s"},
            "end_offset must be non-negative",
        ),
        (
            {"start_offset": "10s", "end_offset": "5s"},
            "must not exceed",
        ),
        (
            {"startOffset": "5s", "endOffset": "1s"},
            "must not exceed",
        ),
        (
            {"start_offset": {"seconds": 30}, "end_offset": {"seconds": 5}},
            "must not exceed",
        ),
    ],
)
def test_validate_video_metadata_rejects_invalid_offsets(
    video_metadata: dict, expected_substring: str
) -> None:
    with pytest.raises(ValueError, match=expected_substring):
        _validate_video_metadata(video_metadata)


def test_validate_video_metadata_accepts_pydantic_instance() -> None:
    """`VideoMetadata` instances should validate via attribute access."""
    from google.genai.types import VideoMetadata

    valid = VideoMetadata(start_offset="1s", end_offset="5s")
    _validate_video_metadata(valid)


def test_validate_video_metadata_rejects_invalid_pydantic_instance() -> None:
    """Pydantic instances with bad offsets must raise the same clear ValueError."""
    from google.genai.types import VideoMetadata

    bad = VideoMetadata(start_offset="30s", end_offset="5s")
    with pytest.raises(ValueError, match="must not exceed"):
        _validate_video_metadata(bad)


def test_validate_video_metadata_rejects_negative_pydantic_instance() -> None:
    """Negative offsets reach the same guard via the attribute-access path."""
    from google.genai.types import VideoMetadata

    bad = VideoMetadata(start_offset="-1s", end_offset="5s")
    with pytest.raises(ValueError, match="start_offset must be non-negative"):
        _validate_video_metadata(bad)


@pytest.mark.parametrize(
    "video_metadata",
    [
        # `True` would be silently treated as 1 second without the bool
        # guard, since `isinstance(True, int) is True`.
        {"start_offset": True, "end_offset": "5s"},
        {"start_offset": "5s", "end_offset": False},
    ],
)
def test_validate_video_metadata_ignores_bool_offsets(
    video_metadata: dict,
) -> None:
    """Booleans must not be coerced into integer durations."""
    _validate_video_metadata(video_metadata)


@pytest.mark.parametrize(
    "video_metadata",
    [
        "not a mapping",
        12345,
        ["seq", "of", "things"],
        object(),
    ],
)
def test_validate_video_metadata_rejects_non_mapping_input(
    video_metadata: object,
) -> None:
    """Non-mapping, non-model input must surface a clear ValueError instead
    of an opaque `AttributeError` from a missing `.get` method."""
    with pytest.raises(ValueError, match="must be a mapping"):
        _validate_video_metadata(video_metadata)


@pytest.mark.parametrize(
    "video_metadata",
    [
        # `float(None)` would TypeError without the guard.
        {"start_offset": {"seconds": None, "nanos": None}},
        # `float('abc')` would ValueError without the guard.
        {"start_offset": {"seconds": "abc"}},
        # Garbage string with the `s` suffix.
        {"start_offset": "abcs"},
    ],
)
def test_validate_video_metadata_tolerates_unparseable_values(
    video_metadata: dict,
) -> None:
    """Permissive `_to_seconds` returns `None` for unparseable shapes so
    only true validation failures (negative offsets, start > end) raise."""
    # Should not raise -- unparseable values are treated as "not present"
    # and `model_validate` will surface a clearer error if needed.
    _validate_video_metadata(video_metadata)


def test_convert_to_parts_video_metadata_offset_validation() -> None:
    """Invalid video offsets should raise ValueError before reaching the API."""
    content = [
        {
            "type": "media",
            "mime_type": "video/mp4",
            "file_uri": "gs://bucket/video.mp4",
            "video_metadata": {"start_offset": "30s", "end_offset": "5s"},
        }
    ]
    with pytest.raises(ValueError, match="must not exceed"):
        _convert_to_parts(content)


def test_convert_to_parts_executable_code() -> None:
    """Test `_convert_to_parts` with executable code."""
    content = [
        {
            "type": "executable_code",
            "language": "python",
            "executable_code": "print('Hello, World!')",
        }
    ]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].executable_code is not None
    assert result[0].executable_code.language == Language.PYTHON
    assert result[0].executable_code.code == "print('Hello, World!')"


def test_convert_to_parts_code_execution_result() -> None:
    """Test `_convert_to_parts` with code execution result."""
    content = [
        {
            "type": "code_execution_result",
            "code_execution_result": "Hello, World!",
            "outcome": CodeExecutionResultOutcome.OUTCOME_OK,
        }
    ]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].code_execution_result is not None
    assert result[0].code_execution_result.output == "Hello, World!"
    assert (
        result[0].code_execution_result.outcome == CodeExecutionResultOutcome.OUTCOME_OK
    )


def test_convert_to_parts_code_execution_result_backward_compatibility() -> None:
    """Test `_convert_to_parts` with code execution result without outcome (compat)."""
    content = [
        {
            "type": "code_execution_result",
            "code_execution_result": "Hello, World!",
        }
    ]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].code_execution_result is not None
    assert result[0].code_execution_result.output == "Hello, World!"
    assert (
        result[0].code_execution_result.outcome == CodeExecutionResultOutcome.OUTCOME_OK
    )


def test_convert_to_parts_thinking() -> None:
    """Test `_convert_to_parts` with thinking content."""
    content = [{"type": "thinking", "thinking": "I need to think about this..."}]
    result = _convert_to_parts(content)
    assert len(result) == 1
    assert result[0].text == "I need to think about this..."
    assert result[0].thought is True


def test_convert_to_parts_mixed_content() -> None:
    """Test `_convert_to_parts` with mixed content types."""
    content: list[dict[str, Any]] = [
        {"type": "text", "text": "Hello"},
        {"type": "text", "text": "World"},
        {"type": "image_url", "image_url": {"url": SMALL_VIEWABLE_BASE64_IMAGE}},
    ]
    result = _convert_to_parts(content)
    assert len(result) == 3
    assert result[0].text == "Hello"
    assert result[1].text == "World"
    assert result[2].inline_data is not None


def test_convert_to_parts_invalid_type() -> None:
    """Test `_convert_to_parts` with invalid source_type."""
    content = [
        {
            "type": "file",
            "source_type": "invalid",
            "data": "some_data",
        }
    ]
    with pytest.raises(ValueError, match="Unrecognized message part type: file"):
        _convert_to_parts(content)


def test_convert_to_parts_invalid_source_type() -> None:
    """Test `_convert_to_parts` with invalid source_type."""
    content = [
        {
            "type": "media",
            "source_type": "invalid",
            "data": "some_data",
            "mime_type": "text/plain",
        }
    ]
    with pytest.raises(ValueError, match="Data should be valid base64"):
        _convert_to_parts(content)


def test_convert_to_parts_invalid_image_url_format() -> None:
    """Test `_convert_to_parts` with invalid `image_url` format."""
    content = [{"type": "image_url", "image_url": {"invalid_key": "value"}}]
    with pytest.raises(ValueError, match="Unrecognized message image format"):
        _convert_to_parts(content)


def test_convert_to_parts_missing_mime_type_in_media() -> None:
    """A media `file_uri` without `mime_type` is sent as-is for the API to infer."""
    content = [
        {
            "type": "media",
            "file_uri": "gs://bucket/file.pdf",
            # Missing mime_type
        }
    ]

    parts = _convert_to_parts(content)

    assert len(parts) == 1
    assert parts[0].file_data is not None
    assert parts[0].file_data.file_uri == "gs://bucket/file.pdf"
    assert parts[0].file_data.mime_type is None


def test_convert_to_parts_media_missing_data_and_file_uri() -> None:
    """Test `_convert_to_parts` with media missing both data and `file_uri`."""
    content = [
        {
            "type": "media",
            "mime_type": "application/pdf",
            # Missing both data and file_uri
        }
    ]
    with pytest.raises(
        ValueError, match="Media part must have either data or file_uri"
    ):
        _convert_to_parts(content)


def test_convert_to_parts_missing_executable_code_keys() -> None:
    """Test `_convert_to_parts` with missing keys in `executable_code`."""
    content = [
        {
            "type": "executable_code",
            "language": "python",
            # Missing executable_code key
        }
    ]
    with pytest.raises(
        ValueError, match="Executable code part must have 'code' and 'language'"
    ):
        _convert_to_parts(content)


def test_convert_to_parts_missing_code_execution_result_key() -> None:
    """Test `_convert_to_parts` with missing `code_execution_result` key."""
    content = [
        {
            "type": "code_execution_result"
            # Missing code_execution_result key
        }
    ]
    with pytest.raises(
        ValueError, match="Code execution result part must have 'code_execution_result'"
    ):
        _convert_to_parts(content)


def test_convert_to_parts_unrecognized_type() -> None:
    """Test `_convert_to_parts` with unrecognized type."""
    content = [{"type": "unrecognized_type", "data": "some_data"}]
    with pytest.raises(ValueError, match="Unrecognized message part type"):
        _convert_to_parts(content)


def test_convert_to_parts_non_dict_mapping() -> None:
    """Test `_convert_to_parts` with non-dict mapping."""
    content = [123]  # Not a string or dict
    with pytest.raises(
        ChatGoogleGenerativeAIError,
        match="Unknown error occurred while converting LC message content to parts",
    ):
        _convert_to_parts(content)  # type: ignore[arg-type]


@pytest.mark.parametrize("wrapped", [False, True])
def test_convert_to_parts_drops_bedrock_cache_point(wrapped: bool) -> None:
    block: dict[str, Any] = {"cachePoint": {"type": "default"}}
    if wrapped:
        block = {"type": "non_standard", "value": block}
    with patch("langchain_google_genai.chat_models.logger.warning") as mock_warning:
        parts = _convert_to_parts([{"type": "text", "text": "Hello"}, block])
    assert [part.text for part in parts] == ["Hello"]
    if wrapped:
        mock_warning.assert_called_once()
        assert "cannot be represented as a Gemini part" in mock_warning.call_args[0][0]
    else:
        mock_warning.assert_not_called()


def test_convert_to_parts_preserves_cache_point_with_other_keys() -> None:
    block = {"cachePoint": {"type": "default"}, "other": "value"}
    with patch("langchain_google_genai.chat_models.logger.warning"):
        parts = _convert_to_parts([block])
    assert [part.text for part in parts] == [str(block)]


def test_convert_to_parts_unrecognized_format_warning() -> None:
    """Test `_convert_to_parts` with unrecognized format triggers warning."""
    content = [{"some_key": "some_value"}]  # Not a recognized format
    with patch("langchain_google_genai.chat_models.logger.warning") as mock_warning:
        result = _convert_to_parts(content)
        mock_warning.assert_called_once()
        assert "Unrecognized message part format" in mock_warning.call_args[0][0]
        assert len(result) == 1
        assert result[0].text == "{'some_key': 'some_value'}"


def test_convert_tool_message_to_parts_string_content() -> None:
    """Test `_convert_tool_message_to_parts` with string content."""
    message = ToolMessage(name="test_tool", content="test_result", tool_call_id="123")
    result = _convert_tool_message_to_parts(message)
    assert len(result) == 1
    assert result[0].function_response is not None
    assert result[0].function_response.name == "test_tool"
    assert result[0].function_response.response == {"output": "test_result"}


def test_convert_tool_message_to_parts_json_content() -> None:
    """Test `_convert_tool_message_to_parts` with JSON string content."""
    message = ToolMessage(
        name="test_tool",
        content='{"result": "success", "data": [1, 2, 3]}',
        tool_call_id="123",
    )
    result = _convert_tool_message_to_parts(message)
    assert len(result) == 1
    assert result[0].function_response is not None
    assert result[0].function_response.name == "test_tool"
    assert result[0].function_response.response == {
        "result": "success",
        "data": [1, 2, 3],
    }


def test_convert_tool_message_to_parts_json_ref_content_kept_as_text() -> None:
    """Gemini rejects `$ref` keys in a function response, so JSON with one stays
    text."""
    schema = {
        "$defs": {"Kind": {"enum": ["a", "b"], "type": "string"}},
        "properties": {"kind": {"$ref": "#/$defs/Kind"}},
    }
    string_message = ToolMessage(
        name="test_tool", content=json.dumps([schema]), tool_call_id="123"
    )
    list_message = ToolMessage(
        name="test_tool", content=[{"type": "schema", **schema}], tool_call_id="456"
    )

    string_result = _convert_tool_message_to_parts(string_message)
    list_result = _convert_tool_message_to_parts(list_message)

    assert string_result[0].function_response is not None
    assert string_result[0].function_response.response == {
        "output": json.dumps([schema])
    }
    assert list_result[0].function_response is not None
    assert list_result[0].function_response.response == {
        "output": json.dumps([{"type": "schema", **schema}])
    }


def test_convert_tool_message_to_parts_dict_content() -> None:
    """Test `_convert_tool_message_to_parts` with `dict` content."""
    message = ToolMessage(  # type: ignore[call-overload]
        name="test_tool",
        content={"result": "success", "data": [1, 2, 3]},
        tool_call_id="123",
    )
    result = _convert_tool_message_to_parts(message)
    assert len(result) == 1
    assert result[0].function_response is not None
    assert result[0].function_response.name == "test_tool"
    assert result[0].function_response.response == {
        "output": str({"result": "success", "data": [1, 2, 3]})
    }


def test_convert_tool_message_to_parts_list_content_with_media() -> None:
    """Test `_convert_tool_message_to_parts` with `list` content containing media."""
    message = ToolMessage(
        name="test_tool",
        content=[
            "Text response",
            {"type": "image_url", "image_url": {"url": SMALL_VIEWABLE_BASE64_IMAGE}},
        ],
        tool_call_id="123",
    )
    result = _convert_tool_message_to_parts(message)
    assert len(result) == 2
    # First part should be the media (image)
    assert result[0].inline_data is not None
    # Second part should be the function response
    assert result[1].function_response is not None
    assert result[1].function_response.name == "test_tool"
    assert result[1].function_response.response == {"output": ["Text response"]}


def test_convert_tool_message_to_parts_with_name_parameter() -> None:
    """Test `_convert_tool_message_to_parts` with explicit name parameter."""
    message = ToolMessage(
        content="test_result",
        tool_call_id="123",
        # No name in message
    )
    result = _convert_tool_message_to_parts(message, name="explicit_tool_name")
    assert len(result) == 1
    assert result[0].function_response is not None
    assert result[0].function_response.name == "explicit_tool_name"


def test_convert_tool_message_to_parts_legacy_name_in_kwargs() -> None:
    """Test `_convert_tool_message_to_parts` with legacy name in `additional_kwargs`."""
    message = ToolMessage(
        content="test_result",
        tool_call_id="123",
        additional_kwargs={"name": "legacy_tool_name"},
    )
    result = _convert_tool_message_to_parts(message)
    assert len(result) == 1
    assert result[0].function_response is not None
    assert result[0].function_response.name == "legacy_tool_name"


def test_convert_tool_message_to_parts_function_message() -> None:
    """Test `_convert_tool_message_to_parts` with `FunctionMessage`."""
    message = FunctionMessage(name="test_function", content="function_result")
    result = _convert_tool_message_to_parts(message)
    assert len(result) == 1
    assert result[0].function_response is not None
    assert result[0].function_response.name == "test_function"
    assert result[0].function_response.response == {"output": "function_result"}


def test_convert_tool_message_to_parts_invalid_json_fallback() -> None:
    """Test `_convert_tool_message_to_parts` with invalid JSON falls back to string."""
    message = ToolMessage(
        name="test_tool",
        content='{"invalid": json}',  # Invalid JSON
        tool_call_id="123",
    )
    result = _convert_tool_message_to_parts(message)
    assert len(result) == 1
    assert result[0].function_response is not None
    assert result[0].function_response.response == {"output": '{"invalid": json}'}


def test_get_ai_message_tool_messages_parts_basic() -> None:
    """Test `_get_ai_message_tool_messages_parts` with basic tool messages."""
    ai_message = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_1", "name": "tool_1", "args": {"arg1": "value1"}},
            {"id": "call_2", "name": "tool_2", "args": {"arg2": "value2"}},
        ],
    )
    tool_messages = [
        ToolMessage(name="tool_1", content="result_1", tool_call_id="call_1"),
        ToolMessage(name="tool_2", content="result_2", tool_call_id="call_2"),
    ]
    result = _get_ai_message_tool_messages_parts(tool_messages, ai_message)
    assert len(result) == 2
    # Check first tool response
    assert result[0].function_response is not None
    assert result[0].function_response.name == "tool_1"
    assert result[0].function_response.response == {"output": "result_1"}
    # Check second tool response
    assert result[1].function_response is not None
    assert result[1].function_response.name == "tool_2"
    assert result[1].function_response.response == {"output": "result_2"}


def test_get_ai_message_tool_messages_parts_partial_matches() -> None:
    """Test `_get_ai_message_tool_messages_parts` with partial tool message matches."""
    ai_message = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_1", "name": "tool_1", "args": {"arg1": "value1"}},
            {"id": "call_2", "name": "tool_2", "args": {"arg2": "value2"}},
        ],
    )
    tool_messages = [
        ToolMessage(name="tool_1", content="result_1", tool_call_id="call_1"),
        # Missing tool_2 response
    ]
    result = _get_ai_message_tool_messages_parts(tool_messages, ai_message)
    assert len(result) == 1
    # Only tool_1 response should be included
    assert result[0].function_response is not None
    assert result[0].function_response.name == "tool_1"
    assert result[0].function_response.response == {"output": "result_1"}


def test_get_ai_message_tool_messages_parts_no_matches() -> None:
    """Test `_get_ai_message_tool_messages_parts` with no matching tool messages."""
    ai_message = AIMessage(
        content="",
        tool_calls=[{"id": "call_1", "name": "tool_1", "args": {"arg1": "value1"}}],
    )
    tool_messages = [
        ToolMessage(name="tool_2", content="result_2", tool_call_id="call_2"),
        ToolMessage(name="tool_3", content="result_3", tool_call_id="call_3"),
    ]
    result = _get_ai_message_tool_messages_parts(tool_messages, ai_message)
    assert len(result) == 0


def test_get_ai_message_tool_messages_parts_empty_tool_calls() -> None:
    """Test `_get_ai_message_tool_messages_parts` with empty tool calls."""
    ai_message = AIMessage(content="No tool calls")
    tool_messages = [
        ToolMessage(name="tool_1", content="result_1", tool_call_id="call_1")
    ]
    result = _get_ai_message_tool_messages_parts(tool_messages, ai_message)
    assert len(result) == 0


def test_get_ai_message_tool_messages_parts_empty_tool_messages() -> None:
    """Test `_get_ai_message_tool_messages_parts` with empty tool messages."""
    ai_message = AIMessage(
        content="",
        tool_calls=[{"id": "call_1", "name": "tool_1", "args": {"arg1": "value1"}}],
    )
    result = _get_ai_message_tool_messages_parts([], ai_message)
    assert len(result) == 0


def test_get_ai_message_tool_messages_parts_duplicate_tool_calls() -> None:
    """Test `_get_ai_message_tool_messages_parts` handles duplicate tool call IDs."""
    ai_message = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_1", "name": "tool_1", "args": {"arg1": "value1"}},
            {
                "id": "call_1",
                "name": "tool_1",
                "args": {"arg1": "value1"},
            },  # Duplicate ID
        ],
    )
    tool_messages = [
        ToolMessage(name="tool_1", content="result_1", tool_call_id="call_1")
    ]
    result = _get_ai_message_tool_messages_parts(tool_messages, ai_message)
    assert len(result) == 1  # Should only process the first match
    assert result[0].function_response is not None
    assert result[0].function_response.name == "tool_1"


def test_get_ai_message_tool_messages_parts_order_preserved() -> None:
    """Test `_get_ai_message_tool_messages_parts` preserves order of tool messages."""
    ai_message = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_1", "name": "tool_1", "args": {"arg1": "value1"}},
            {"id": "call_2", "name": "tool_2", "args": {"arg2": "value2"}},
        ],
    )
    tool_messages = [
        ToolMessage(name="tool_2", content="result_2", tool_call_id="call_2"),
        ToolMessage(name="tool_1", content="result_1", tool_call_id="call_1"),
    ]
    result = _get_ai_message_tool_messages_parts(tool_messages, ai_message)
    assert len(result) == 2
    # Order should be preserved based on tool_messages order, not tool_calls order
    assert result[0].function_response is not None
    assert result[0].function_response.name == "tool_2"
    assert result[1].function_response is not None
    assert result[1].function_response.name == "tool_1"


def test_get_ai_message_tool_messages_parts_with_name_from_tool_call() -> None:
    """Test `_get_ai_message_tool_messages_parts` uses name from tool call"""
    ai_message = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_1", "name": "tool_from_call", "args": {"arg1": "value1"}}
        ],
    )
    tool_messages = [
        ToolMessage(content="result_1", tool_call_id="call_1")  # No name in message
    ]
    result = _get_ai_message_tool_messages_parts(tool_messages, ai_message)
    assert len(result) == 1
    assert result[0].function_response is not None
    assert (
        result[0].function_response.name == "tool_from_call"
    )  # Should use name from tool call


def test_with_structured_output_json_schema_alias() -> None:
    """Test that `json_schema` (preferred) method works as alias for `json_mode`
    (old)."""
    from pydantic import BaseModel

    class TestModel(BaseModel):
        name: str
        age: int

    llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key="fake-key")

    structured_llm = llm.with_structured_output(TestModel, method="json_schema")
    assert structured_llm is not None

    schema_dict = {"type": "object", "properties": {"name": {"type": "string"}}}
    structured_llm_dict = llm.with_structured_output(schema_dict, method="json_schema")
    assert structured_llm_dict is not None


def test_response_json_schema_parameter() -> None:
    """Test that `response_json_schema` is properly set via `bind`."""

    class TestModel(BaseModel):
        name: str
        age: int

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )

    schema_dict = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }

    llm_with_json_schema = llm.bind(
        response_mime_type="application/json", response_json_schema=schema_dict
    )
    bound_kwargs = cast("Any", llm_with_json_schema).kwargs
    assert bound_kwargs["response_mime_type"] == "application/json"
    assert bound_kwargs["response_json_schema"] == schema_dict


def test_response_json_schema_param_mapping() -> None:
    """Test both `response_schema` and `response_json_schema` map correctly to
    `response_json_schema` in `GenerationConfig`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )

    schema_dict = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    # Test response_schema parameter maps to response_json_schema in gen_config
    gen_config_1 = llm._prepare_params(
        stop=None, response_mime_type="application/json", response_schema=schema_dict
    )
    assert gen_config_1.response_json_schema == schema_dict

    # Test response_json_schema parameter maps directly to response_json_schema in
    # gen_config
    gen_config_2 = llm._prepare_params(
        stop=None,
        response_mime_type="application/json",
        response_json_schema=schema_dict,
    )
    assert gen_config_2.response_json_schema == schema_dict

    # Test that response_json_schema takes precedence over response_schema
    different_schema = {
        "type": "object",
        "properties": {"age": {"type": "integer"}},
        "required": ["age"],
    }

    gen_config_3 = llm._prepare_params(
        stop=None,
        response_mime_type="application/json",
        response_schema=schema_dict,
        response_json_schema=different_schema,
    )
    assert (
        gen_config_3.response_json_schema == different_schema
    )  # response_json_schema takes precedence


def test_with_struct_out() -> None:
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    }

    structured_llm = llm.with_structured_output(schema, method="json_schema")
    assert structured_llm is not None

    structured_llm_mode = llm.with_structured_output(schema, method="json_mode")  # Old
    assert structured_llm_mode is not None


def test_json_schema_dict_support() -> None:
    """Test `json_schema` with dictionary schemas."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )

    dict_schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    structured_llm_dict = llm.with_structured_output(dict_schema, method="json_schema")
    assert structured_llm_dict is not None


def test_ref_preservation() -> None:
    class RecursiveModel(BaseModel):
        name: str
        children: list["RecursiveModel"] | None = None

    RecursiveModel.model_rebuild()

    # Get the raw schema with $defs
    raw_schema = RecursiveModel.model_json_schema()

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )

    structured = llm.with_structured_output(RecursiveModel, method="json_schema")
    llm = cast("Any", structured).first

    schema = llm.kwargs["response_json_schema"]

    assert "$defs" in schema, "json_schema should preserve $defs definitions"
    assert schema == raw_schema, "json_schema should preserve raw schema exactly"


def test_recursive_schema_support() -> None:
    """Test support for recursive schemas using `$ref`."""

    class TreeNode(BaseModel):
        value: str
        children: list["TreeNode"] | None = None

    TreeNode.model_rebuild()  # Rebuild to resolve forward references

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )

    structured_llm = llm.with_structured_output(TreeNode, method="json_schema")
    assert structured_llm is not None

    recursive_schema = {
        "type": "object",
        "properties": {
            "value": {"type": "string"},
            "children": {
                "type": "array",
                "items": {"$ref": "#"},  # Reference to root schema
            },
        },
    }

    # json_schema should handle $ref properly
    structured_llm_dict = llm.with_structured_output(
        recursive_schema, method="json_schema"
    )
    assert structured_llm_dict is not None


def test_union_schema_with_anyof() -> None:
    """Test that `anyOf` schemas are properly handled."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )

    # Schema with anyOf for union support
    union_schema = {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "type": {"const": "text"},
                    "content": {"type": "string"},
                },
                "required": ["type", "content"],
            },
            {
                "type": "object",
                "properties": {
                    "type": {"const": "number"},
                    "value": {"type": "number"},
                },
                "required": ["type", "value"],
            },
        ]
    }
    structured_llm = llm.with_structured_output(union_schema, method="json_schema")
    assert structured_llm is not None

    # Verify anyOf schemas work with previous (json_schema) method too
    structured_llm_legacy = llm.with_structured_output(
        union_schema, method="json_schema"
    )
    assert structured_llm_legacy is not None


def test_union_schema_support() -> None:
    """Test that `Union` types work correctly with both `json_schema` methods.

    This addresses a bug where `json_schema` method would fail with `KeyError`
    when processing `Union` types that generate `anyOf` arrays with `$ref` entries.
    """

    class SpamDetails(BaseModel):
        """Details for content classified as spam."""

        reason: str = Field(
            description="The reason why the content is considered spam."
        )
        spam_type: Literal["phishing", "scam", "unsolicited promotion", "other"] = (
            Field(description="The type of spam.")
        )

    class NotSpamDetails(BaseModel):
        """Details for content classified as not spam."""

        summary: str = Field(description="A brief summary of the content.")
        is_safe: bool = Field(
            description="Whether the content is safe for all audiences."
        )

    class ModerationResult(BaseModel):
        """The result of content moderation."""

        decision: SpamDetails | NotSpamDetails

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )

    structured = llm.with_structured_output(ModerationResult, method="json_schema")

    llm = cast("Any", structured).first

    assert "response_json_schema" in llm.kwargs


def test_response_schema_mime_type_validation() -> None:
    """Test that `response_schema` requires correct MIME type."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )

    schema = {"type": "object", "properties": {"field": {"type": "string"}}}

    # Test response_schema validation - error happens during _prepare_params
    with pytest.raises(
        ValueError, match=r"JSON schema structured output is only supported when"
    ):
        llm._prepare_params(
            stop=None, response_schema=schema, response_mime_type="text/plain"
        )

    # Test that binding succeeds (validation happens later during generation)
    llm_with_schema = llm.bind(
        response_schema=schema, response_mime_type="application/json"
    )
    assert llm_with_schema is not None

    llm_with_json_schema = llm.bind(
        response_json_schema=schema, response_mime_type="application/json"
    )
    assert llm_with_json_schema is not None


def test_thinking_budget_preserved_with_structured_output() -> None:
    """Test that `thinking_budget` is preserved when using `with_structured_output`."""

    class TestSchema(BaseModel):
        name: str
        value: int

    mock_response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(parts=[Part(text='{"name": "test", "value": 42}')]),
                finish_reason=FinishReason.STOP,
            )
        ],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=20,
            total_token_count=30,
        ),
    )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_budget=0,
    )
    assert llm.client is not None

    structured_llm = llm.with_structured_output(TestSchema, method="json_schema")

    with patch.object(
        llm.client.models, "generate_content", return_value=mock_response
    ) as mock_client_method:
        structured_llm.invoke("test input")

        mock_client_method.assert_called_once()

        call_args = mock_client_method.call_args
        config = call_args.kwargs.get("config")

        if config is None and len(call_args.args) > 0:
            for arg in call_args.args:
                if hasattr(arg, "thinking_config"):
                    config = arg
                    break

        assert config is not None, "Config should be present in API call"
        assert hasattr(config, "thinking_config"), "thinking_config should be present"
        assert config.thinking_config is not None, "thinking_config should not be None"
        assert config.thinking_config.thinking_budget == 0, (
            f"thinking_budget should be 0, got {config.thinking_config.thinking_budget}"
        )


def test_thinking_level_preserved_with_structured_output() -> None:
    """Test that `thinking_level` is preserved when using `with_structured_output`."""

    class TestSchema(BaseModel):
        name: str
        value: int

    mock_response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(parts=[Part(text='{"name": "test", "value": 42}')]),
                finish_reason=FinishReason.STOP,
            )
        ],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=20,
            total_token_count=30,
        ),
    )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_level="low",
    )
    assert llm.client is not None

    structured_llm = llm.with_structured_output(TestSchema, method="json_schema")

    with patch.object(
        llm.client.models, "generate_content", return_value=mock_response
    ) as mock_client_method:
        structured_llm.invoke("test input")

        mock_client_method.assert_called_once()
        call_args = mock_client_method.call_args

        config = call_args.kwargs.get("config")
        if config is None and len(call_args.args) > 0:
            for arg in call_args.args:
                if hasattr(arg, "thinking_config"):
                    config = arg
                    break

        # Verify thinking_level is in the config
        assert config is not None, "Config should be present in API call"
        assert hasattr(config, "thinking_config"), "thinking_config should be present"
        assert config.thinking_config is not None, "thinking_config should not be None"
        assert config.thinking_config.thinking_level == ThinkingLevel.LOW, (
            f"thinking_level should be LOW, got {config.thinking_config.thinking_level}"
        )


def test_include_thoughts_preserved_with_structured_output() -> None:
    """Test that `include_thoughts` is preserved when using `with_structured_output`."""

    class TestSchema(BaseModel):
        name: str
        value: int

    mock_response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(
                    parts=[
                        Part(text="Let me think...", thought=True),
                        Part(text='{"name": "test", "value": 42}'),
                    ]
                ),
                finish_reason=FinishReason.STOP,
            )
        ],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=20,
            total_token_count=30,
        ),
    )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        include_thoughts=True,
    )
    assert llm.client is not None

    structured_llm = llm.with_structured_output(TestSchema, method="json_schema")

    with patch.object(
        llm.client.models, "generate_content", return_value=mock_response
    ) as mock_client_method:
        structured_llm.invoke("test input")

        mock_client_method.assert_called_once()
        call_args = mock_client_method.call_args

        config = call_args.kwargs.get("config")
        if config is None and len(call_args.args) > 0:
            for arg in call_args.args:
                if hasattr(arg, "thinking_config"):
                    config = arg
                    break

        assert config is not None, "Config should be present in API call"
        assert hasattr(config, "thinking_config"), "thinking_config should be present"
        assert config.thinking_config is not None, "thinking_config should not be None"
        msg = (
            f"include_thoughts should be True, "
            f"got {config.thinking_config.include_thoughts}"
        )
        assert config.thinking_config.include_thoughts is True, msg


def test_thinking_budget_and_include_thoughts_with_structured_output() -> None:
    """Test that both `thinking_budget` and `include_thoughts` are preserved."""

    class TestSchema(BaseModel):
        name: str
        value: int

    mock_response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(parts=[Part(text='{"name": "test", "value": 42}')]),
                finish_reason=FinishReason.STOP,
            )
        ],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=20,
            total_token_count=30,
        ),
    )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_budget=0,
        include_thoughts=False,
    )
    assert llm.client is not None

    structured_llm = llm.with_structured_output(TestSchema, method="json_schema")

    with patch.object(
        llm.client.models, "generate_content", return_value=mock_response
    ) as mock_client_method:
        structured_llm.invoke("test input")

        mock_client_method.assert_called_once()
        call_args = mock_client_method.call_args

        config = call_args.kwargs.get("config")
        if config is None and len(call_args.args) > 0:
            for arg in call_args.args:
                if hasattr(arg, "thinking_config"):
                    config = arg
                    break

        assert config is not None, "Config should be present in API call"
        assert hasattr(config, "thinking_config"), "thinking_config should be present"
        assert config.thinking_config is not None, "thinking_config should not be None"
        assert config.thinking_config.thinking_budget == 0, (
            f"thinking_budget should be 0, got {config.thinking_config.thinking_budget}"
        )
        msg = (
            f"include_thoughts should be False, "
            f"got {config.thinking_config.include_thoughts}"
        )
        assert config.thinking_config.include_thoughts is False, msg


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini-3.5-flash-lite", True),
        ("gemini-3.6-flash", True),
        ("models/gemini-3.6-flash", True),
        ("publishers/google/models/gemini-3.5-flash-lite-001", True),
        ("GEMINI-3.6-FLASH", True),
        ("gemini-3.7-flash", True),
        ("gemini-3.8-flash", True),
        ("gemini-4-carbon", True),
        ("gemini-4-hydrogen", True),
        ("gemini-4-neon", True),
        ("gemini-helium", True),
        ("models/gemini-helium", True),
        ("gemini-3.5-flash", False),
        ("gemini-3.1-flash-lite", False),
        ("gemini-3.6-flash-preview", False),
        ("", False),
    ],
)
def test_uses_fixed_sampling_and_disallows_prefill(
    model: str, *, expected: bool
) -> None:
    assert _uses_fixed_sampling_and_disallows_prefill(model) is expected


def test_is_new_gemini_model() -> None:
    assert _is_gemini_3_or_later("gemini-3.0-pro") is True
    assert _is_gemini_3_or_later("gemini-4-pro") is True
    assert _is_gemini_3_or_later("models/gemini-4.1-flash-preview") is True
    assert _is_gemini_3_or_later("GEMINI-10-PRO") is True
    assert _is_gemini_3_or_later("gemini-2.5-pro") is False
    assert _is_gemini_3_or_later("gemini-2.5-flash") is False
    assert _is_gemini_3_or_later("gemini-1.5-pro") is False
    assert _is_gemini_3_or_later("gemini-1.0-pro") is False
    assert _is_gemini_3_or_later("") is False
    assert _is_gemini_3_or_later(None) is False  # type: ignore


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # Google names new models without a version number.
        ("gemini-helium", True),
        ("models/gemini-helium", True),
        ("GEMINI-HELIUM", True),
        ("gemini-helium-001", True),
        ("gemini-example", True),
        # Unversioned names that are not new models keep their old result.
        ("gemini-pro", False),
        ("gemini-pro-vision", False),
        ("gemini-ultra", False),
        ("gemini-flash-latest", False),
        ("gemini-flash-lite-latest", False),
        ("gemini-pro-latest", False),
        ("gemini-exp-1206", False),
        ("gemini-embedding-001", False),
        ("gemini-live-2.5-flash-preview", False),
        ("gemma-3-27b-it", False),
        ("gemini", False),
        ("gemini-", False),
    ],
)
def test_is_gemini_3_or_later_unversioned_names(model: str, *, expected: bool) -> None:
    assert _is_gemini_3_or_later(model) is expected


def test_is_gemini_25_model() -> None:
    """Test the _is_gemini_25_model function."""
    assert _is_gemini_25_model("gemini-2.5-pro") is True
    assert _is_gemini_25_model("gemini-2.5-flash") is True
    assert _is_gemini_25_model("gemini-2.5-flash-lite") is True
    assert _is_gemini_25_model("models/gemini-2.5-pro") is True
    assert _is_gemini_25_model("GEMINI-2.5-FLASH") is True
    assert _is_gemini_25_model("gemini-3.0-pro") is False
    assert _is_gemini_25_model("gemini-1.5-pro") is False
    assert _is_gemini_25_model("gemini-pro-latest") is False
    assert _is_gemini_25_model("") is False
    assert _is_gemini_25_model(None) is False  # type: ignore


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini-2.5-flash", True),
        ("gemini-2.5-pro", True),
        ("models/gemini-2.5-pro", True),
        ("GEMINI-2.5-FLASH", True),
        ("gemini-2.5-flash-lite", False),
        ("gemini-2.5-flash-image", False),
        ("gemini-2.5-flash-preview-tts", False),
        ("gemini-3.5-flash-lite", False),
        ("gemini-2.0-flash", False),
        ("", False),
        (None, False),
    ],
)
def test_is_rerouted_gemini_25_model(model: str | None, expected: bool) -> None:
    assert _is_rerouted_gemini_25_model(model) is expected


def _unsigned_tool_call_history() -> list[BaseMessage]:
    return [
        HumanMessage(content="What's the weather in SF?"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_weather",
                    "args": {"city": "SF"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(content="sunny, 70F", tool_call_id="call_1"),
    ]


@pytest.mark.parametrize(
    ("model", "expects_signature"),
    [
        ("gemini-2.5-flash", True),
        ("gemini-2.5-pro", True),
        ("models/gemini-2.5-flash", True),
        ("gemini-3.5-flash-lite", True),
        ("gemini-helium", True),
        ("gemini-example", True),
        ("gemini-2.5-flash-lite", False),
        ("gemini-flash-latest", False),
        ("gemini-2.0-flash", False),
    ],
)
def test_parse_chat_history_injects_signature_for_rerouted_models(
    model: str, expects_signature: bool
) -> None:
    _, formatted_messages = _parse_chat_history(
        _unsigned_tool_call_history(), model=model
    )
    function_call_parts = [
        part
        for content in formatted_messages
        for part in (content.parts or [])
        if part.function_call is not None
    ]
    assert len(function_call_parts) == 1
    assert bool(function_call_parts[0].thought_signature) is expects_signature


def test_thinking_budget_zero_omitted_for_gemini_25_flash() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_budget=0,
    )
    with pytest.warns(UserWarning, match="thinking_budget=0 will be ignored"):
        assert llm._build_thinking_config() is None


def test_thinking_budget_zero_omitted_keeps_include_thoughts() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_budget=0,
        include_thoughts=True,
    )
    with pytest.warns(UserWarning, match="thinking_budget=0 will be ignored"):
        config = llm._build_thinking_config()
    assert config is not None
    assert config.thinking_budget is None
    assert config.include_thoughts is True


@pytest.mark.parametrize(
    ("model", "budget"),
    [
        ("gemini-2.5-flash-lite", 0),
        ("gemini-2.5-pro", 0),
        ("gemini-2.5-flash", 1024),
    ],
)
def test_thinking_budget_kept_for_other_models(model: str, budget: int) -> None:
    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_budget=budget,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = llm._build_thinking_config()
    assert config is not None
    assert config.thinking_budget == budget


def test_parse_chat_history_skips_rerouted_signature_on_vertex() -> None:
    _, formatted_messages = _parse_chat_history(
        _unsigned_tool_call_history(), model="gemini-2.5-flash", use_vertexai=True
    )
    function_call_parts = [
        part
        for content in formatted_messages
        for part in (content.parts or [])
        if part.function_call is not None
    ]
    assert not function_call_parts[0].thought_signature


def test_parse_chat_history_keeps_gemini_3_signature_on_vertex() -> None:
    _, formatted_messages = _parse_chat_history(
        _unsigned_tool_call_history(), model="gemini-3.8-flash", use_vertexai=True
    )
    function_call_parts = [
        part
        for content in formatted_messages
        for part in (content.parts or [])
        if part.function_call is not None
    ]
    assert function_call_parts[0].thought_signature


def test_thinking_budget_zero_kept_on_vertex() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=SecretStr(FAKE_API_KEY),
        vertexai=True,
        project="test-project",
        thinking_budget=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = llm._build_thinking_config()
    assert config is not None
    assert config.thinking_budget == 0


def test_thinking_budget_zero_omitted_from_thinking_config_dict() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_config={"thinking_budget": 0, "include_thoughts": False},
    )
    with pytest.warns(UserWarning, match="thinking_budget=0 will be ignored"):
        config = llm._build_thinking_config()
    assert config is not None
    assert config.thinking_budget is None
    assert config.include_thoughts is False


def test_thinking_budget_zero_with_call_time_thinking_level() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_budget=0,
    )
    with pytest.warns(UserWarning):
        config = llm._build_thinking_config(thinking_level="low")
    assert config is not None
    assert config.thinking_level == ThinkingLevel.LOW
    assert config.thinking_budget is None


def test_thinking_budget_zero_omitted_from_call_kwargs() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", google_api_key=SecretStr(FAKE_API_KEY)
    )
    with pytest.warns(UserWarning, match="thinking_budget=0 will be ignored"):
        assert llm._build_thinking_config(thinking_budget=0) is None


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-2.5-pro"])
def test_rerouted_gemini_25_defaults_temperature_to_none(model: str) -> None:
    llm = ChatGoogleGenerativeAI(model=model, google_api_key=SecretStr(FAKE_API_KEY))
    assert llm.temperature is None


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-2.5-pro"])
def test_rerouted_gemini_25_on_vertex_keeps_prefill_and_sampling(model: str) -> None:
    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=SecretStr(FAKE_API_KEY),
        vertexai=True,
        project="test-project",
        top_k=10,
    )
    assert llm.temperature == 0.7

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        request = llm._prepare_request(
            [HumanMessage(content="Complete this"), AIMessage(content="Once upon")]
        )
    request_config = request["config"].model_dump(exclude_unset=True)
    assert request_config["temperature"] == 0.7
    assert request_config["top_k"] == 10


def test_gemini_25_flash_lite_keeps_prefill_and_sampling() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite", google_api_key=SecretStr(FAKE_API_KEY)
    )
    assert llm.temperature == 0.7
    request = llm._prepare_request(
        [HumanMessage(content="Complete this"), AIMessage(content="Once upon")]
    )
    assert request["config"].model_dump(exclude_unset=True)["temperature"] == 0.7


def test_per_part_media_resolution_warning_gemini_25() -> None:
    """Test that per-part `media_resolution` warns for Gemini 2.5 models."""
    content_with_media_resolution = [
        {
            "type": "media",
            "mime_type": "image/jpeg",
            "data": base64.b64encode(b"fake_image_data").decode(),
            "media_resolution": "MEDIA_RESOLUTION_LOW",
        },
        {"type": "text", "text": "Describe this image"},
    ]

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _convert_to_parts(content_with_media_resolution, model="gemini-2.5-flash")

        assert len(w) == 1
        assert issubclass(w[0].category, UserWarning)
        expected_msg = (
            "Setting per-part media resolution requests to Gemini 2.5 models "
            "and older is not supported"
        )
        assert expected_msg in str(w[0].message)


def test_per_part_media_resolution_no_warning_new_models() -> None:
    """Test that per-part `media_resolution` does not warn for new models."""
    content_with_media_resolution = [
        {
            "type": "media",
            "mime_type": "image/jpeg",
            "data": base64.b64encode(b"fake_image_data").decode(),
            "media_resolution": "MEDIA_RESOLUTION_LOW",
        },
        {"type": "text", "text": "Describe this image"},
    ]

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _convert_to_parts(content_with_media_resolution, model="gemini-3.0-pro")

        assert len(w) == 0


def test_per_part_media_resolution_no_warning_old_models() -> None:
    """Test that per-part `media_resolution` does not warn for old models."""
    content_with_media_resolution = [
        {
            "type": "media",
            "mime_type": "image/jpeg",
            "data": base64.b64encode(b"fake_image_data").decode(),
            "media_resolution": "MEDIA_RESOLUTION_LOW",
        },
        {"type": "text", "text": "Describe this image"},
    ]

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _convert_to_parts(content_with_media_resolution, model="gemini-1.5-pro")

        assert len(w) == 0


def test_per_part_media_resolution_warning_gemini_25_data_block() -> None:
    """Test that per-part media_resolution warns for Gemini 2.5 models with data content
    blocks."""
    content_with_media_resolution = [
        {
            "type": "image",
            "base64": base64.b64encode(b"fake_image_data").decode(),
            "mime_type": "image/jpeg",
            "media_resolution": "MEDIA_RESOLUTION_LOW",
        },
        {"type": "text", "text": "Describe this image"},
    ]

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _convert_to_parts(content_with_media_resolution, model="gemini-2.5-pro")

        assert len(w) == 1
        assert issubclass(w[0].category, UserWarning)
        assert (
            "Setting per-part media resolution requests to Gemini 2.5 models and older "
            "is not supported" in str(w[0].message)
        )


def test_thinking_level_parameter() -> None:
    """Test that `thinking_level` is properly handled."""
    # Test with thinking_level only
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_level="low",
    )

    # Ensure thinking config is propagated to request
    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == ThinkingLevel.LOW
    # Pydantic models define all fields; check value is None rather than hasattr
    assert config.thinking_config.thinking_budget is None

    # Test with thinking_level="high"
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_level="high",
    )

    # Ensure thinking config is propagated to request
    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == ThinkingLevel.HIGH


def test_thinking_level_takes_precedence_over_thinking_budget() -> None:
    """Test that `thinking_level` takes precedence when both are provided."""
    with warnings.catch_warnings(record=True) as warning_list:
        warnings.simplefilter("always")

        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            thinking_level="low",
            thinking_budget=128,
        )

        # Ensure thinking config is propagated to request
        msg = HumanMessage(content="test")
        request = llm._prepare_request([msg])
        config = request["config"]

        # Check that warning was issued
        assert len(warning_list) == 1
        assert issubclass(warning_list[0].category, UserWarning)
        assert "thinking_level' takes precedence" in str(warning_list[0].message)

        # Check that thinking_level is used and thinking_budget is ignored
        assert config.thinking_config is not None
        assert config.thinking_config.thinking_level == ThinkingLevel.LOW
        # Pydantic models define all fields; check value is None rather than hasattr
        assert config.thinking_config.thinking_budget is None


def test_thinking_budget_alone_still_works() -> None:
    """Test that `thinking_budget` still works when `thinking_level` is not provided."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_budget=64,
    )

    # Ensure thinking config is propagated to request
    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_budget == 64
    # Pydantic models define all fields; check value is None rather than hasattr
    assert config.thinking_config.thinking_level is None


def test_thinking_config_flat_args_take_precedence() -> None:
    """Test flat thinking args override matching raw `thinking_config` keys."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_config={"thinking_budget": 2048, "include_thoughts": False},
        thinking_budget=64,
        include_thoughts=True,
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_budget == 64
    assert config.thinking_config.include_thoughts is True


def test_thinking_config_cross_source_level_budget_warning() -> None:
    """Test merged `thinking_level` and `thinking_budget` emit a warning."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_config={"thinkingLevel": "low"},
        thinking_budget=128,
    )

    with warnings.catch_warnings(record=True) as warning_list:
        warnings.simplefilter("always")
        request = llm._prepare_request([HumanMessage(content="test")])

    assert len(warning_list) == 1
    assert issubclass(warning_list[0].category, UserWarning)
    assert "thinking_level' takes precedence" in str(warning_list[0].message)
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == ThinkingLevel.LOW
    assert config.thinking_config.thinking_budget is None


def test_thinking_config_single_source_level_budget_warning() -> None:
    """Test raw `thinking_config` warns when it includes level and budget."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_config={"thinkingLevel": "high", "thinkingBudget": 128},
    )

    with warnings.catch_warnings(record=True) as warning_list:
        warnings.simplefilter("always")
        request = llm._prepare_request([HumanMessage(content="test")])

    assert len(warning_list) == 1
    assert issubclass(warning_list[0].category, UserWarning)
    assert "thinking_level' takes precedence" in str(warning_list[0].message)
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == ThinkingLevel.HIGH
    assert config.thinking_config.thinking_budget is None


def test_thinking_config_object_is_propagated() -> None:
    """Test `ThinkingConfig` constructor input is propagated to request config."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_config=ThinkingConfig(include_thoughts=True, thinking_budget=512),
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.include_thoughts is True
    assert config.thinking_config.thinking_budget == 512


@pytest.mark.parametrize(
    ("reasoning_effort", "expected_level"),
    [
        ("minimal", ThinkingLevel.MINIMAL),
        ("low", ThinkingLevel.LOW),
        ("medium", ThinkingLevel.MEDIUM),
        ("high", ThinkingLevel.HIGH),
    ],
)
def test_reasoning_effort_is_alias_for_thinking_level(
    reasoning_effort: str, expected_level: ThinkingLevel
) -> None:
    """Test `reasoning_effort` sets the same underlying `thinking_level` value."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        reasoning_effort=reasoning_effort,
    )
    assert llm.thinking_level == reasoning_effort

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == expected_level
    assert config.thinking_config.thinking_budget is None


def test_thinking_level_wins_when_both_constructor_kwargs_given() -> None:
    """Test `thinking_level` takes precedence when both are passed.

    `reasoning_effort` is now the canonical field (`Field(alias="thinking_level")`),
    but `thinking_level` -- Gemini's native name -- is the alias, and Pydantic's
    alias-resolution precedence has the alias win over the field's own name when
    both are supplied.
    """
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_level="low",
        reasoning_effort="high",
    )
    assert llm.thinking_level == "low"


def test_reasoning_effort_composes_with_include_thoughts() -> None:
    """Test `include_thoughts` composes with `reasoning_effort`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        reasoning_effort="high",
        include_thoughts=True,
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == ThinkingLevel.HIGH
    assert config.thinking_config.include_thoughts is True


def test_reasoning_effort_call_time_kwarg_override() -> None:
    """Test a call-time `reasoning_effort` kwarg overrides the constructor value."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        reasoning_effort="low",
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg], reasoning_effort="high")
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == ThinkingLevel.HIGH


def test_reasoning_effort_call_time_kwarg_yields_to_thinking_level_kwarg() -> None:
    """Test a call-time `thinking_level` kwarg wins over `reasoning_effort`.

    Mirrors the construction-time alias-resolution precedence.
    """
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg], thinking_level="low", reasoning_effort="high")
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == ThinkingLevel.LOW


def test_reasoning_effort_not_leaked_as_unrecognized_kwarg() -> None:
    """Test `reasoning_effort` doesn't leak through as a stray request kwarg."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg], reasoning_effort="high")
    assert "reasoning_effort" not in request


def test_reasoning_effort_constructor_kwarg_does_not_warn() -> None:
    """Test `reasoning_effort` doesn't log an unexpected-argument warning."""
    with patch("langchain_google_genai.chat_models.logger.warning") as mock_warning:
        ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            reasoning_effort="high",
        )
    mock_warning.assert_not_called()


_ALL_REASONING_EFFORT_LEVELS = ["minimal", "low", "medium", "high"]


def test_hydrogen_profile() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm.profile is not None
    expected = {
        "max_input_tokens": 1048576,
        "max_output_tokens": 65536,
        "text_inputs": True,
        "image_inputs": True,
        "audio_inputs": True,
        "pdf_inputs": True,
        "video_inputs": True,
        "text_outputs": True,
        "image_outputs": False,
        "audio_outputs": False,
        "video_outputs": False,
        "reasoning_output": True,
        "tool_calling": True,
        "structured_output": True,
        "temperature": False,
        "image_url_inputs": True,
        "image_tool_message": True,
        "tool_choice": True,
    }
    assert {key: llm.profile.get(key) for key in expected} == expected


@pytest.mark.parametrize("reasoning_effort", ["low", "medium", "high", "xhigh"])
def test_hydrogen_request(
    reasoning_effort: Literal["low", "medium", "high", "xhigh"],
) -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen",
        google_api_key=SecretStr(FAKE_API_KEY),
        reasoning_effort=reasoning_effort,
    )
    request = llm._prepare_request([HumanMessage(content="Solve this problem")])
    config = request["config"]
    assert request["model"] == "gemini-4-hydrogen"
    assert config.temperature is None
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == reasoning_effort.upper()


def test_neon_profile() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-4-neon",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm.profile is not None
    expected = {
        "max_input_tokens": 1048576,
        "max_output_tokens": 65536,
        "text_inputs": True,
        "image_inputs": True,
        "audio_inputs": True,
        "pdf_inputs": True,
        "video_inputs": True,
        "text_outputs": True,
        "image_outputs": False,
        "audio_outputs": False,
        "video_outputs": False,
        "reasoning_output": True,
        "tool_calling": True,
        "structured_output": True,
        "temperature": False,
        "image_url_inputs": True,
        "image_tool_message": True,
        "tool_choice": True,
    }
    assert {key: llm.profile.get(key) for key in expected} == expected


@pytest.mark.parametrize("reasoning_effort", ["low", "medium", "high", "xhigh"])
def test_neon_request(
    reasoning_effort: Literal["low", "medium", "high", "xhigh"],
) -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-4-neon",
        google_api_key=SecretStr(FAKE_API_KEY),
        reasoning_effort=reasoning_effort,
    )
    request = llm._prepare_request([HumanMessage(content="Solve this problem")])
    config = request["config"]
    assert request["model"] == "gemini-4-neon"
    assert config.temperature is None
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == reasoning_effort.upper()


@pytest.mark.parametrize("model", ["gemini-helium"])
@pytest.mark.parametrize(
    "reasoning_effort", ["minimal", "low", "medium", "high", "xhigh"]
)
def test_helium_request(
    model: str,
    reasoning_effort: Literal["minimal", "low", "medium", "high", "xhigh"],
) -> None:
    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=SecretStr(FAKE_API_KEY),
        reasoning_effort=reasoning_effort,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        request = llm._prepare_request([HumanMessage(content="Solve this problem")])
    config = request["config"]
    assert request["model"] == model
    assert config.temperature is None
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == reasoning_effort.upper()


def test_helium_profile() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-helium",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm.profile is not None
    expected = {
        "max_input_tokens": 1048576,
        "max_output_tokens": 65536,
        "text_inputs": True,
        "image_inputs": True,
        "audio_inputs": True,
        "pdf_inputs": True,
        "video_inputs": True,
        "text_outputs": True,
        "image_outputs": False,
        "audio_outputs": False,
        "video_outputs": False,
        "reasoning_output": True,
        "tool_calling": True,
        "structured_output": True,
        "temperature": False,
        "reasoning_effort_default": "high",
    }
    assert {key: llm.profile.get(key) for key in expected} == expected


@pytest.mark.parametrize(
    "model_name",
    ["gemini-4-carbon", "gemini-3.5-flash", "models/gemini-4-carbon", "gemini-x"],
)
def test_xhigh_thinking_level_falls_back_to_high(model_name: str) -> None:
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_level="xhigh",
    )
    with pytest.warns(UserWarning, match="using 'high' instead"):
        request = llm._prepare_request([HumanMessage(content="test")])
    assert request["config"].thinking_config is not None
    assert request["config"].thinking_config.thinking_level == ThinkingLevel.HIGH


@pytest.mark.parametrize("level", ["XHIGH", "xHigh", ThinkingLevel.XHIGH])
def test_xhigh_thinking_level_fallback_is_case_insensitive(level: Any) -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-4-carbon",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    with pytest.warns(UserWarning, match="using 'high' instead"):
        request = llm._prepare_request(
            [HumanMessage(content="test")], thinking_level=level
        )
    assert request["config"].thinking_config is not None
    assert request["config"].thinking_config.thinking_level == ThinkingLevel.HIGH


def test_xhigh_thinking_level_supported_model_does_not_warn() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen",
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_level="xhigh",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        request = llm._prepare_request([HumanMessage(content="test")])
    assert request["config"].thinking_config is not None
    assert request["config"].thinking_config.thinking_level == ThinkingLevel.XHIGH


def test_xhigh_thinking_level_call_time_kwarg() -> None:
    hydrogen = ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    carbon = ChatGoogleGenerativeAI(
        model="gemini-4-carbon",
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    messages: list[BaseMessage] = [HumanMessage(content="test")]

    hydrogen_config = hydrogen._prepare_request(messages, reasoning_effort="xhigh")[
        "config"
    ]
    with pytest.warns(UserWarning, match="using 'high' instead"):
        carbon_config = carbon._prepare_request(messages, reasoning_effort="xhigh")[
            "config"
        ]

    assert hydrogen_config.thinking_config is not None
    assert hydrogen_config.thinking_config.thinking_level == ThinkingLevel.XHIGH
    assert carbon_config.thinking_config is not None
    assert carbon_config.thinking_config.thinking_level == ThinkingLevel.HIGH


def test_xhigh_thinking_level_uses_profile_override() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-x",
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_level="xhigh",
        profile={"reasoning_effort_levels": ["low", "high", "xhigh"]},
    )
    request = llm._prepare_request([HumanMessage(content="test")])
    assert request["config"].thinking_config is not None
    assert request["config"].thinking_config.thinking_level == ThinkingLevel.XHIGH


@pytest.mark.parametrize(
    ("model_name", "expected_levels", "expected_default"),
    [
        ("gemini-3-flash-preview", _ALL_REASONING_EFFORT_LEVELS, "high"),
        ("gemini-3-pro-image-preview", None, None),
        ("gemini-3-pro-preview", ["low", "high"], "high"),
        ("gemini-3.1-flash-image-preview", ["minimal", "high"], "minimal"),
        ("gemini-3.1-flash-lite", _ALL_REASONING_EFFORT_LEVELS, "minimal"),
        (
            "gemini-3.1-flash-lite-preview",
            _ALL_REASONING_EFFORT_LEVELS,
            "minimal",
        ),
        ("gemini-3.1-pro-preview", ["low", "medium", "high"], "high"),
        (
            "gemini-3.1-pro-preview-customtools",
            ["low", "medium", "high"],
            "high",
        ),
        ("gemini-3.5-flash", _ALL_REASONING_EFFORT_LEVELS, "medium"),
        ("gemini-3.5-flash-lite", _ALL_REASONING_EFFORT_LEVELS, "minimal"),
        ("gemini-3.6-flash", _ALL_REASONING_EFFORT_LEVELS, "medium"),
        ("gemini-4-carbon", ["low", "medium", "high"], "medium"),
        ("gemini-4-hydrogen", ["low", "medium", "high", "xhigh"], "high"),
        ("gemini-4-neon", ["low", "medium", "high", "xhigh"], "high"),
        (
            "gemini-helium",
            ["minimal", "low", "medium", "high", "xhigh"],
            "high",
        ),
        ("gemini-2.5-pro", None, None),
    ],
)
def test_reasoning_effort_profile_fields(
    model_name: str,
    expected_levels: list[str] | None,
    expected_default: str | None,
) -> None:
    """Test reasoning effort profile fields match the supported model settings."""
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    assert llm.profile is not None
    assert llm.profile.get("reasoning_effort_levels") == expected_levels
    assert llm.profile.get("reasoning_effort_default") == expected_default


def test_kwargs_override_max_output_tokens() -> None:
    """Test that max_output_tokens can be overridden via kwargs."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        max_output_tokens=100,
    )

    # Ensure thinking config is propagated to request
    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg], max_output_tokens=500)
    config = request["config"]
    assert config.max_output_tokens == 500


def test_kwargs_override_max_tokens_alias() -> None:
    """Test a call-time `max_tokens` kwarg is taken as `max_output_tokens`.

    `max_tokens` is the constructor alias and the name other providers take per
    call, so a caller that switches models mid-run (e.g. a fallback) sends it.
    """
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        max_tokens=100,
    )
    msg = HumanMessage(content="test")

    config = llm._prepare_request([msg], max_tokens=500)["config"]
    assert config.max_output_tokens == 500
    assert llm._get_ls_params(max_tokens=500)["ls_max_tokens"] == 500

    # `max_output_tokens` wins if both are set
    config = llm._prepare_request([msg], max_tokens=500, max_output_tokens=200)[
        "config"
    ]
    assert config.max_output_tokens == 200
    assert (
        llm._get_ls_params(max_tokens=500, max_output_tokens=200)["ls_max_tokens"]
        == 200
    )


def test_kwargs_override_stop() -> None:
    """Test that `stop` can be overridden via kwargs."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY), stop=["you"]
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg], stop=["me"])
    config = request["config"]
    assert config.stop_sequences == ["me"]


def test_kwargs_stop_sequences_overrides_constructor_stop() -> None:
    """Test that per-call `stop_sequences` overrides constructor `stop`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        stop=["you"],
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg], stop_sequences=["me"])
    config = request["config"]
    assert config.stop_sequences == ["me"]


def test_generation_config_constructor_fields_are_propagated() -> None:
    """Test Google generation config field aliases are propagated."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        presence_penalty=0.1,
        frequency_penalty=0.2,
        candidate_count=2,
        stop_sequences=["stop"],
    )

    assert llm.model_kwargs == {}
    assert llm.n == 2
    assert llm.stop == ["stop"]

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.presence_penalty == 0.1
    assert config.frequency_penalty == 0.2
    assert config.candidate_count == 2
    assert config.stop_sequences == ["stop"]


def test_generation_config_constructor_defaults_are_preserved() -> None:
    """Test unset generation config fields keep default request semantics."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.presence_penalty is None
    assert config.frequency_penalty is None


@pytest.mark.parametrize(
    "model",
    [
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-4-carbon",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "gemini-helium",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
    ],
)
@pytest.mark.parametrize(
    ("constructor_kwargs", "request_kwargs"),
    [
        ({"temperature": 0.2, "top_k": 10, "top_p": 0.8}, {}),
        ({}, {"temperature": 0.2, "top_k": 10, "top_p": 0.8}),
        (
            {},
            {
                "generation_config": {
                    "temperature": 0.2,
                    "top_k": 10,
                    "top_p": 0.8,
                }
            },
        ),
    ],
)
def test_fixed_sampling_models_omit_custom_sampling_parameters(
    model: str,
    constructor_kwargs: dict[str, Any],
    request_kwargs: dict[str, Any],
) -> None:
    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=SecretStr(FAKE_API_KEY),
        max_output_tokens=100,
        **constructor_kwargs,
    )

    # The warning firing for every source also proves the parameters actually
    # reached the request before being stripped (a per-source positive control).
    with pytest.warns(UserWarning, match="will be ignored"):
        request = llm._prepare_request(
            [HumanMessage(content="test")],
            **request_kwargs,
        )
    request_config = request["config"].model_dump(exclude_unset=True)

    assert {"temperature", "top_k", "top_p"}.isdisjoint(request_config)
    assert request_config["max_output_tokens"] == 100


def test_fixed_sampling_model_without_sampling_parameters_does_not_warn() -> None:
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        google_api_key=SecretStr(FAKE_API_KEY),
        max_output_tokens=100,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        llm._prepare_request([HumanMessage(content="test")])

    assert not [w for w in caught if "will be ignored" in str(w.message)]


def test_other_models_preserve_custom_sampling_parameters() -> None:
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        temperature=0.2,
        top_k=10,
        top_p=0.8,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        request = llm._prepare_request([HumanMessage(content="test")])
    request_config = request["config"].model_dump(exclude_unset=True)

    assert not [w for w in caught if "will be ignored" in str(w.message)]
    assert request_config["temperature"] == 0.2
    assert request_config["top_k"] == 10
    assert request_config["top_p"] == 0.8


def test_n_constructor_field_sets_candidate_count() -> None:
    """Test LangChain `n` field still sets Google `candidate_count`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        n=2,
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.candidate_count == 2


def test_kwargs_override_generation_config_constructor_fields() -> None:
    """Test per-call kwargs override model-level generation config fields."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        presence_penalty=0.1,
        frequency_penalty=0.2,
        candidate_count=2,
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request(
        [msg],
        candidate_count=3,
        presence_penalty=0.0,
        frequency_penalty=0.5,
    )
    config = request["config"]
    assert config.presence_penalty == 0.0
    assert config.frequency_penalty == 0.5
    assert config.candidate_count == 3


def test_constructor_stop_is_propagated() -> None:
    """Test model-level `stop` is propagated when no per-call stop is passed."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        stop=["stop"],
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])
    config = request["config"]
    assert config.stop_sequences == ["stop"]


def test_per_call_empty_stop_overrides_constructor_stop() -> None:
    """Test a per-call empty `stop` list clears the model-level `stop`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        stop=["stop"],
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg], stop=[])
    config = request["config"]
    # An empty list is a valid "clear the stops" signal and must not fall back
    # to the model-level `stop`.
    assert config.stop_sequences == []


def test_n_and_candidate_count_alias_resolves_to_alias() -> None:
    """Test passing both `n` and its `candidate_count` alias: alias wins.

    Pins the standard Pydantic `populate_by_name=True` resolution order so a
    future change to alias handling is caught.
    """
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        n=2,
        candidate_count=5,
    )

    assert llm.n == 5


@pytest.mark.parametrize("field", ["frequency_penalty", "presence_penalty"])
@pytest.mark.parametrize("value", [-2.5, 2.1, 5.0])
def test_penalty_out_of_range_raises(field: str, value: float) -> None:
    """Test penalties outside `[-2.0, 2.0]` are rejected at construction."""
    with pytest.raises(ValueError, match=f"{field} must be in the range"):
        ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            **{field: value},
        )


@pytest.mark.parametrize("field", ["frequency_penalty", "presence_penalty"])
@pytest.mark.parametrize("value", [-2.0, 2.0])
def test_penalty_range_bounds_are_allowed(field: str, value: float) -> None:
    """Test penalties at the documented bounds are accepted."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        **{field: value},
    )

    assert getattr(llm, field) == value


def test_penalties_in_identifying_params() -> None:
    """Test penalties are included in identifying parameters for tracing."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        frequency_penalty=0.2,
        presence_penalty=0.1,
    )
    params = llm._identifying_params
    assert params["frequency_penalty"] == 0.2
    assert params["presence_penalty"] == 0.1


def test_serialize_round_trips_generation_config_aliases() -> None:
    """Test alias-set generation config fields survive serialization."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key="test-key",
        candidate_count=2,
        stop_sequences=["stop"],
        frequency_penalty=0.2,
        presence_penalty=0.1,
    )
    serialized = dumps(llm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LangChainBetaWarning)
        llm_loaded = loads(
            serialized,
            secrets_map={"GOOGLE_API_KEY": "test-key"},
            valid_namespaces=["langchain_google_genai"],
            allowed_objects="all",
        )
    llm.client = None
    llm_loaded.client = None
    assert llm == llm_loaded
    assert llm_loaded.n == 2
    assert llm_loaded.stop == ["stop"]


def test_kwargs_override_thinking_budget() -> None:
    """Test that thinking_budget can be overridden via kwargs."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_budget=64,
    )

    # Ensure thinking config is propagated to request
    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg], thinking_budget=128)
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_budget == 128


def test_kwargs_override_thinking_level() -> None:
    """Test that thinking_level can be overridden via kwargs."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        thinking_level="low",
    )

    # Ensure thinking config is propagated to request
    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg], thinking_level="high")
    config = request["config"]
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == ThinkingLevel.HIGH


def test_client_error_raises_descriptive_error() -> None:
    """Test `ClientError` from the API is properly converted to a descriptive error."""
    invalid_model_name = "gemini-invalid-model-name"
    mock_client = Mock()
    mock_models = Mock()
    mock_generate_content = Mock()

    # Simulate a NOT_FOUND error from the API (what happens with invalid model names)
    mock_generate_content.side_effect = ClientError(
        code=404,
        response_json={
            "error": {
                "message": f"models/{invalid_model_name} is not found",
                "status": "NOT_FOUND",
            }
        },
        response=None,
    )
    mock_models.generate_content = mock_generate_content
    mock_client.return_value.models = mock_models

    with patch("langchain_google_genai.chat_models.Client", mock_client):
        chat = ChatGoogleGenerativeAI(
            model=invalid_model_name,
            google_api_key=SecretStr(FAKE_API_KEY),
            max_retries=0,  # Disable retries for faster test
        )

        with pytest.raises(
            ChatGoogleGenerativeAIError,
            match=rf"Error calling model '{invalid_model_name}' \(NOT_FOUND\)",
        ):
            chat.invoke("test")


def test_kwargs_override_response_modalities() -> None:
    """Test that `response_modalities` can be overridden via kwargs."""
    from langchain_core.messages import HumanMessage

    from langchain_google_genai import Modality

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    # Test passing response_modalities as kwarg to _prepare_request
    msg = HumanMessage(content="test")
    request = llm._prepare_request(
        [msg],
        response_modalities=[Modality.TEXT, Modality.IMAGE],
    )

    # Verify response_modalities is set correctly in the config
    assert request["config"].response_modalities == ["TEXT", "IMAGE"]


def test_response_modalities_set_on_instance() -> None:
    """Test that `response_modalities` can be set on the instance."""
    from langchain_core.messages import HumanMessage

    from langchain_google_genai import Modality

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        response_modalities=[Modality.TEXT],
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request([msg])

    assert request["config"].response_modalities == ["TEXT"]


def test_kwargs_response_modalities_overrides_instance() -> None:
    """Test that kwarg `response_modalities` overrides instance value."""
    from langchain_core.messages import HumanMessage

    from langchain_google_genai import Modality

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        response_modalities=[Modality.TEXT],
    )

    msg = HumanMessage(content="test")
    request = llm._prepare_request(
        [msg],
        response_modalities=[Modality.TEXT, Modality.IMAGE],
    )

    # Kwarg should override instance value
    assert request["config"].response_modalities == ["TEXT", "IMAGE"]


# Test for protobuf integer/float conversion fix in chat models.


def test_parse_response_candidate_corrects_integer_like_floats() -> None:
    """Test that `_parse_response_candidate` correctly handles integer-like floats.

    Handling in tool call arguments from the Gemini API response.

    This test addresses a bug where `proto.Message.to_dict()` converts integers
    to floats, causing downstream type casting errors.
    """
    # Create a mock Protobuf Struct for the arguments with problematic float values
    args_struct = Struct()
    args_struct.update(
        {
            "entity_type": "table",
            "upstream_depth": 3.0,  # The problematic float value that should be int
            "downstream_depth": 5.0,  # Another problematic float value
            "fqn": "test.table.name",
            "valid_float": 3.14,  # This should remain as float
            "string_param": "test_string",  # This should remain as string
            "bool_param": True,  # This should remain as boolean
        }
    )

    # Create the mock API response candidate
    candidate = Candidate(
        content=Content(
            parts=[
                Part(
                    function_call=FunctionCall(
                        name="get_entity_lineage",
                        args=args_struct,
                    )
                )
            ]
        )
    )

    # Call the function we are testing
    result_message = _parse_response_candidate(candidate)

    # Assert that the parsed tool_calls have the correct integer types
    assert len(result_message.tool_calls) == 1
    tool_call = result_message.tool_calls[0]
    assert tool_call["name"] == "get_entity_lineage"
    assert tool_call["args"]["upstream_depth"] == 3
    assert tool_call["args"]["downstream_depth"] == 5
    assert isinstance(tool_call["args"]["upstream_depth"], int)
    assert isinstance(tool_call["args"]["downstream_depth"], int)

    # Assert that non-integer values are preserved correctly
    assert tool_call["args"]["valid_float"] == 3.14
    assert isinstance(tool_call["args"]["valid_float"], float)
    assert tool_call["args"]["string_param"] == "test_string"
    assert isinstance(tool_call["args"]["string_param"], str)
    assert tool_call["args"]["bool_param"] is True
    assert isinstance(tool_call["args"]["bool_param"], bool)

    # Assert that the additional_kwargs also contains corrected JSON
    function_call_args = json.loads(
        result_message.additional_kwargs["function_call"]["arguments"]
    )
    assert function_call_args["upstream_depth"] == 3
    assert function_call_args["downstream_depth"] == 5
    assert isinstance(function_call_args["upstream_depth"], int)
    assert isinstance(function_call_args["downstream_depth"], int)

    # Assert that non-integer values are preserved in additional_kwargs too
    assert function_call_args["valid_float"] == 3.14
    assert isinstance(function_call_args["valid_float"], float)


def test_parse_response_candidate_handles_no_function_call() -> None:
    """Test that the function works correctly when there's no function call."""
    candidate = Candidate(
        content=Content(
            parts=[Part(text="This is a regular text response without function calls")]
        )
    )

    result_message = _parse_response_candidate(candidate)

    assert (
        result_message.content
        == "This is a regular text response without function calls"
    )
    assert len(result_message.tool_calls) == 0
    assert "function_call" not in result_message.additional_kwargs


def test_parse_response_candidate_handles_empty_args() -> None:
    """Test that the function works correctly with empty function call arguments."""
    args_struct = Struct()
    # Empty struct - no arguments

    candidate = Candidate(
        content=Content(
            parts=[
                Part(
                    function_call=FunctionCall(
                        name="no_args_function",
                        args=args_struct,
                    )
                )
            ]
        )
    )

    result_message = _parse_response_candidate(candidate)

    assert len(result_message.tool_calls) == 1
    tool_call = result_message.tool_calls[0]
    assert tool_call["name"] == "no_args_function"
    assert tool_call["args"] == {}

    function_call_args = json.loads(
        result_message.additional_kwargs["function_call"]["arguments"]
    )
    assert function_call_args == {}


def test_backend_detection_default() -> None:
    """Test default backend detection (Gemini Developer API)."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=FAKE_API_KEY,
    )
    assert llm._use_vertexai is False  # type: ignore[attr-defined]


def test_backend_detection_explicit_vertexai_true() -> None:
    """Test explicit `vertexai=True` forces Vertex AI backend."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=FAKE_API_KEY,
        project="test-project",
        vertexai=True,
    )
    assert llm._use_vertexai is True  # type: ignore[attr-defined]


def test_backend_detection_explicit_vertexai_false() -> None:
    """Test explicit `vertexai=False` forces Gemini Developer API."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=FAKE_API_KEY,
        project="test-project",
        vertexai=False,
    )
    assert llm._use_vertexai is False  # type: ignore[attr-defined]


def test_backend_detection_project_auto_detects_vertexai() -> None:
    """Test that providing project parameter auto-detects Vertex AI."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=FAKE_API_KEY,
        project="test-project",
    )
    assert llm._use_vertexai is True  # type: ignore[attr-defined]


def test_backend_detection_credentials_auto_detects_vertexai() -> None:
    """Test that providing credentials parameter auto-detects Vertex AI."""
    from unittest.mock import Mock

    fake_credentials = Mock()
    fake_credentials.project_id = "test-project"

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        credentials=fake_credentials,
        project="test-project",
    )
    assert llm._use_vertexai is True  # type: ignore[attr-defined]


def test_backend_detection_env_var_vertexai_true() -> None:
    """Test `GOOGLE_GENAI_USE_VERTEXAI=true` forces Vertex AI."""
    original_env = os.environ.copy()
    try:
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
        os.environ["GOOGLE_CLOUD_PROJECT"] = "test-project"

        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            api_key=FAKE_API_KEY,
        )
        assert llm._use_vertexai is True  # type: ignore[attr-defined]
    finally:
        os.environ.clear()
        os.environ.update(original_env)


def test_backend_detection_env_var_vertexai_false() -> None:
    """Test `GOOGLE_GENAI_USE_VERTEXAI=false` forces Gemini Developer API."""
    original_env = os.environ.copy()
    try:
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "false"

        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            api_key=FAKE_API_KEY,
            project="test-project",  # Would normally trigger Vertex AI
        )
        assert llm._use_vertexai is False  # type: ignore[attr-defined]
    finally:
        os.environ.clear()
        os.environ.update(original_env)


def test_backend_detection_env_var_variations() -> None:
    """Test various values for `GOOGLE_GENAI_USE_VERTEXAI` env var."""
    original_env = os.environ.copy()

    # Test "1" as true
    try:
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "1"
        os.environ["GOOGLE_CLOUD_PROJECT"] = "test-project"

        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            api_key=FAKE_API_KEY,
        )
        assert llm._use_vertexai is True  # type: ignore[attr-defined]
    finally:
        os.environ.clear()
        os.environ.update(original_env)

    # Test "yes" as true
    try:
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "yes"
        os.environ["GOOGLE_CLOUD_PROJECT"] = "test-project"

        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            api_key=FAKE_API_KEY,
        )
        assert llm._use_vertexai is True  # type: ignore[attr-defined]
    finally:
        os.environ.clear()
        os.environ.update(original_env)

    # Test "0" as false
    try:
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "0"

        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            api_key=FAKE_API_KEY,
            project="test-project",
        )
        assert llm._use_vertexai is False  # type: ignore[attr-defined]
    finally:
        os.environ.clear()
        os.environ.update(original_env)


def test_backend_detection_priority_explicit_over_env() -> None:
    """Test that explicit vertexai parameter overrides env var."""

    original_env = os.environ.copy()
    try:
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
        os.environ["GOOGLE_CLOUD_PROJECT"] = "test-project"

        # Explicit False should override env var True
        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            api_key=FAKE_API_KEY,
            vertexai=False,
        )
        assert llm._use_vertexai is False  # type: ignore[attr-defined]

        # Explicit True should also work
        llm2 = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            api_key=FAKE_API_KEY,
            vertexai=True,
        )
        assert llm2._use_vertexai is True  # type: ignore[attr-defined]
    finally:
        os.environ.clear()
        os.environ.update(original_env)


def test_model_name_normalization_for_vertexai() -> None:
    """Test that model names with `'models/'` prefix are normalized for Vertex AI."""
    original_env = os.environ.copy()
    try:
        os.environ["GOOGLE_CLOUD_PROJECT"] = "test-project"

        # Test with models/ prefix for Vertex AI - should be stripped
        llm_vertex = ChatGoogleGenerativeAI(
            model=f"models/{MODEL_NAME}",
            api_key=FAKE_API_KEY,
            vertexai=True,
        )
        assert llm_vertex.model == MODEL_NAME
        assert llm_vertex._use_vertexai is True  # type: ignore[attr-defined]

        # Test with models/ prefix for Google AI - should remain unchanged
        llm_google_ai = ChatGoogleGenerativeAI(
            model=f"models/{MODEL_NAME}",
            api_key=FAKE_API_KEY,
            vertexai=False,
        )
        assert llm_google_ai.model == f"models/{MODEL_NAME}"
        assert llm_google_ai._use_vertexai is False  # type: ignore[attr-defined]

        # Test without models/ prefix for Vertex AI - should remain unchanged
        llm_vertex_no_prefix = ChatGoogleGenerativeAI(
            model=f"models/{MODEL_NAME}",
            api_key=FAKE_API_KEY,
            vertexai=True,
        )
        assert llm_vertex_no_prefix.model == MODEL_NAME
        assert llm_vertex_no_prefix._use_vertexai is True  # type: ignore[attr-defined]
    finally:
        os.environ.clear()
        os.environ.update(original_env)


def test_max_retries_configuration_for_500_errors() -> None:
    """Test that `max_retries` is properly configured for handling 500 errors.

    This test verifies `max_retries` parameter is properly passed to the SDK's
    `HttpRetryOptions`.

    The actual retry logic for transient errors (including 500 INTERNAL errors) is
    handled by the `google-genai` SDK at the HTTP transport level via
    `HttpRetryOptions`.
    """

    chat = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        max_retries=5,  # Configure retries for transient errors
    )

    # Prepare a request to inspect the configuration
    messages: list[BaseMessage] = [HumanMessage(content="test")]
    request = chat._prepare_request(messages)

    # Verify HttpRetryOptions is configured with correct attempts
    config = request["config"]
    assert config.http_options is not None, "HttpOptions should be configured"
    assert config.http_options.retry_options is not None, (
        "HttpRetryOptions should be configured"
    )
    assert config.http_options.retry_options.attempts == 5, (
        "Retry attempts should match max_retries"
    )


def test_max_retries_can_be_overridden_per_call() -> None:
    """Test that `max_retries` can be overridden on a per-call basis.

    Ensures users can adjust retry behavior for specific calls, which is useful
    for handling different scenarios (e.g., interactive vs batch processing).
    """
    chat = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        max_retries=3,  # Default
    )

    messages: list[BaseMessage] = [HumanMessage(content="test")]

    # Test with call-level override
    request = chat._prepare_request(messages, max_retries=10)
    config = request["config"]

    assert config.http_options is not None
    assert config.http_options.retry_options is not None
    assert config.http_options.retry_options.attempts == 10, (
        "Call-level max_retries should override instance default"
    )


def test_default_max_retries_value() -> None:
    """Test that `max_retries` has a sensible default value."""
    chat = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        # Don't specify max_retries - use default
    )

    messages: list[BaseMessage] = [HumanMessage(content="test")]
    request = chat._prepare_request(messages)
    config = request["config"]

    # Verify a reasonable default is set (should be >= 2 for transient errors)
    assert config.http_options is not None
    assert config.http_options.retry_options is not None
    assert config.http_options.retry_options.attempts >= 2, (
        "Default max_retries should handle transient failures"
    )


def test_client_error_with_500_raises_descriptive_error() -> None:
    """Test that 500 INTERNAL errors are properly reported when retries are exhausted.

    This ensures that after the SDK exhausts all retry attempts, the error message
    is clear and informative for debugging.
    """
    mock_client = Mock()
    mock_models = Mock()
    mock_generate_content = Mock()

    # Simulate persistent 500 error (all retries exhausted)
    mock_generate_content.side_effect = ClientError(
        code=500,
        response_json={
            "error": {
                "message": (
                    "Unable to submit request because the service is temporarily "
                    "unavailable."
                ),
                "status": "INTERNAL",
            }
        },
        response=None,
    )

    mock_models.generate_content = mock_generate_content
    mock_client.return_value.models = mock_models

    with patch("langchain_google_genai.chat_models.Client", mock_client):
        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            max_retries=1,  # Minimize test time
        )

        # Should raise descriptive error after retries exhausted
        with pytest.raises(
            ChatGoogleGenerativeAIError,
            match=r"Error calling model .* \(INTERNAL\).*temporarily unavailable",
        ):
            chat.invoke("test message")


def test_finish_reason_as_integer() -> None:
    """Test that finish_reason as an integer doesn't crash.

    Reproduces issue #1232 where the API returns finish_reason as a raw integer
    (e.g., 15 for unknown enum values) instead of an enum object with .name attribute.

    This can happen when the server returns a new/unknown finish reason value that
    isn't in the local enum definition yet.
    """
    # Create a mock candidate where finish_reason is a raw integer
    mock_candidate = Mock(spec=Candidate)
    mock_candidate.finish_reason = 15  # Raw integer, not an enum
    mock_candidate.safety_ratings = []
    mock_candidate.content = Content(
        parts=[Part.from_text(text="Test response")],
        role="model",
    )

    # Create a mock response with the candidate
    mock_response = Mock(spec=GenerateContentResponse)
    mock_response.candidates = [mock_candidate]
    mock_response.model_version = "gemini-2.5-flash-image"
    mock_response.usage_metadata = None
    mock_response.prompt_feedback = None

    # This should not raise an error, and should convert the integer to a string
    result = _response_to_result(
        mock_response,
        stream=False,
    )
    assert result.generations[0].generation_info["finish_reason"] == "UNKNOWN_15"  # type: ignore[index]


def test_image_config_in_init() -> None:
    """Test that `image_config` is properly initialized."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        image_config={"aspect_ratio": "16:9", "image_size": "2K"},
    )
    assert llm.image_config == {"aspect_ratio": "16:9", "image_size": "2K"}


def test_image_config_in_identifying_params() -> None:
    """Test that `image_config` is included in identifying parameters."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        image_config={"aspect_ratio": "16:9", "image_size": "2K"},
    )
    params = llm._identifying_params
    assert "image_config" in params
    assert params["image_config"] == {"aspect_ratio": "16:9", "image_size": "2K"}


def test_image_config_passed_to_generate_content_config() -> None:
    """Test that `image_config` is properly passed to `GenerateContentConfig`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        image_config={"aspect_ratio": "16:9", "image_size": "2K"},
    )
    messages: list[BaseMessage] = [HumanMessage(content="Generate an image of a cat")]
    request = llm._prepare_request(messages)
    config = request["config"]

    assert config.image_config is not None
    assert config.image_config.aspect_ratio == "16:9"
    assert config.image_config.image_size == "2K"


def test_image_config_none_by_default() -> None:
    """Test that `image_config` is `None` by default."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm.image_config is None

    messages: list[BaseMessage] = [HumanMessage(content="Hello")]
    request = llm._prepare_request(messages)
    config = request["config"]

    assert config.image_config is None


def test_image_config_override_in_invoke() -> None:
    """Test that `image_config` can be overridden in `invoke()`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        image_config={"aspect_ratio": "1:1"},
    )

    # Override with different config
    messages: list[BaseMessage] = [HumanMessage(content="Generate an image")]
    request = llm._prepare_request(
        messages, image_config={"aspect_ratio": "16:9", "image_size": "2K"}
    )
    config = request["config"]

    assert config.image_config is not None
    assert config.image_config.aspect_ratio == "16:9"
    assert config.image_config.image_size == "2K"


def test_image_config_override_with_none() -> None:
    """Test that `image_config` defaults to instance config when `None` is passed."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        image_config={"aspect_ratio": "1:1"},
    )

    # Don't pass image_config parameter (defaults to None)
    messages: list[BaseMessage] = [HumanMessage(content="Generate an image")]
    request = llm._prepare_request(messages)
    config = request["config"]

    # Should use instance-level config
    assert config.image_config is not None
    assert config.image_config.aspect_ratio == "1:1"


def test_image_config_override_with_empty_dict() -> None:
    """Test that passing empty `dict` creates empty `ImageConfig`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        image_config={"aspect_ratio": "1:1"},
    )

    # Pass empty dict - should create ImageConfig with no fields set
    messages: list[BaseMessage] = [HumanMessage(content="Generate an image")]
    request = llm._prepare_request(messages, image_config={})
    config = request["config"]

    # Empty dict creates an ImageConfig with all fields None
    assert config.image_config is not None
    assert config.image_config.aspect_ratio is None
    assert config.image_config.image_size is None


def test_image_config_no_instance_config_with_override() -> None:
    """Test that `image_config` works when not set at instance level."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    # No instance config, but override in invoke
    messages: list[BaseMessage] = [HumanMessage(content="Generate an image")]
    request = llm._prepare_request(messages, image_config={"aspect_ratio": "16:9"})
    config = request["config"]

    assert config.image_config is not None
    assert config.image_config.aspect_ratio == "16:9"


# ============================================================================
# OpenAI-style response_format and strict kwarg handling
# Compatibility with langchain.agents.create_agent
# ============================================================================


def test_openai_style_response_format_json_object() -> None:
    """Test OpenAI-style `response_format={'type': 'json_object'}` is converted."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    messages: list[BaseMessage] = [HumanMessage(content="Hello")]
    request = llm._prepare_request(messages, response_format={"type": "json_object"})
    config = request["config"]

    # Should convert to response_mime_type="application/json"
    # (default is "text/plain")
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema is None


def test_openai_style_response_format_json_schema() -> None:
    """Test OpenAI-style `response_format={'type': 'json_schema', ...}` is converted."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }

    messages: list[BaseMessage] = [HumanMessage(content="Hello")]
    request = llm._prepare_request(
        messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "PersonSchema",
                "schema": schema,
                "strict": True,  # (This nested strict should be ignored)
            },
        },
    )
    config = request["config"]

    # Should convert to response_mime_type + response_json_schema
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == schema


def test_openai_style_response_format_with_strict() -> None:
    """Test combined `response_format` and `strict` kwargs (like `create_agent`)."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    schema = {
        "type": "object",
        "properties": {"result": {"type": "string"}},
    }

    messages: list[BaseMessage] = [HumanMessage(content="Hello")]

    # This combination is what langchain.agents.create_agent uses with ProviderStrategy
    request = llm._prepare_request(
        messages,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "Result", "schema": schema},
        },
        strict=True,
    )
    config = request["config"]

    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == schema


def test_openai_style_response_format_explicit_params_take_precedence() -> None:
    """Test explicit `response_mime_type`/`response_json_schema` takes precedence."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    explicit_schema = {"type": "object", "properties": {"explicit": {"type": "string"}}}
    response_format_schema = {
        "type": "object",
        "properties": {"from_response_format": {"type": "string"}},
    }

    messages: list[BaseMessage] = [HumanMessage(content="Hello")]
    request = llm._prepare_request(
        messages,
        response_mime_type="application/json",
        response_json_schema=explicit_schema,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "Test", "schema": response_format_schema},
        },
    )
    config = request["config"]

    # Explicit params should take precedence over response_format
    assert config.response_json_schema == explicit_schema


def test_openai_style_bind_with_response_format() -> None:
    """Test that `bind()` works with OpenAI-style `response_format`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )

    # These should not raise ValidationError
    bound1 = llm.bind(response_format={"type": "json_object"})
    assert bound1 is not None

    bound2 = llm.bind(
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "Test",
                "schema": {"type": "object"},
            },
        }
    )
    assert bound2 is not None

    bound3 = llm.bind(strict=True)
    assert bound3 is not None

    bound4 = llm.bind(
        response_format={"type": "json_object"},
        strict=True,
    )
    assert bound4 is not None


def test_labels_passed_to_generate_content_config() -> None:
    """Test that `labels` is properly passed to `GenerateContentConfig`."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        labels={"env": "production", "team": "ml"},
    )
    messages: list[BaseMessage] = [HumanMessage(content="Hello")]
    request = llm._prepare_request(messages)
    config = request["config"]

    assert config.labels is not None
    assert config.labels == {"env": "production", "team": "ml"}


def test_labels_none_by_default() -> None:
    """Test that `labels` is `None` by default."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    assert llm.labels is None

    messages: list[BaseMessage] = [HumanMessage(content="Hello")]
    request = llm._prepare_request(messages)
    config = request["config"]

    assert config.labels is None


def test_labels_override_in_invoke() -> None:
    """Test that labels can be overridden at invocation time via kwargs."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
        labels={"env": "production", "team": "ml"},
    )
    messages: list[BaseMessage] = [HumanMessage(content="Hello")]

    # Override labels via kwargs
    request = llm._prepare_request(
        messages, labels={"env": "staging", "request_id": "123"}
    )
    config = request["config"]

    assert config.labels == {"env": "staging", "request_id": "123"}


@pytest.mark.parametrize(
    ("status_code", "status", "model_error_type", "is_retryable"),
    [
        (400, "INVALID_ARGUMENT", ModelInvalidRequestError, False),
        (401, "UNAUTHENTICATED", ModelAuthenticationError, False),
        (403, "PERMISSION_DENIED", ModelPermissionDeniedError, False),
        (404, "NOT_FOUND", ModelNotFoundError, False),
        (429, "RESOURCE_EXHAUSTED", ModelRateLimitError, True),
    ],
)
def test_client_error_classification(
    status_code: int,
    status: str,
    model_error_type: type[ModelError],
    *,
    is_retryable: bool,
) -> None:
    """Client errors are classified and stay `ChatGoogleGenerativeAIError`."""
    error = ClientError(
        code=status_code,
        response_json={"error": {"message": "boom", "status": status}},
        response=None,
    )

    with pytest.raises(ChatGoogleGenerativeAIError) as exc_info:
        _handle_client_error(error, {"model": MODEL_NAME})

    assert isinstance(exc_info.value, model_error_type)
    assert exc_info.value.is_retryable is is_retryable
    # The model name the request used stays in the message.
    assert MODEL_NAME in str(exc_info.value)


def test_unclassified_client_error_stays_unclassified() -> None:
    """Status codes outside the taxonomy keep the previous behavior."""
    error = ClientError(
        code=409,
        response_json={"error": {"message": "boom", "status": "ABORTED"}},
        response=None,
    )

    with pytest.raises(ChatGoogleGenerativeAIError) as exc_info:
        _handle_client_error(error, {"model": MODEL_NAME})

    assert not isinstance(exc_info.value, ModelError)


def test_server_error_classification() -> None:
    """Server errors are raised as both `ServerError` and the LangChain type."""
    error = ServerError(
        code=503,
        response_json={"error": {"message": "overloaded", "status": "UNAVAILABLE"}},
        response=None,
    )

    with pytest.raises(ServerError) as exc_info:
        _handle_server_error(error)

    assert isinstance(exc_info.value, ModelAPIError)
    assert exc_info.value.is_retryable is True
    assert str(exc_info.value) == str(error)


def test_context_overflow_error_invoke_sync() -> None:
    """Test `ClientError` with token overflow is converted to `ContextOverflowError`."""
    mock_client = Mock()
    mock_models = Mock()
    mock_generate_content = Mock()

    # Simulate an INVALID_ARGUMENT error from the API (token limit exceeded)
    mock_generate_content.side_effect = ClientError(
        code=400,
        response_json={
            "error": {
                "message": (
                    "The input token count (1632254) exceeds the maximum "
                    "number of tokens allowed (1048576)."
                ),
                "status": "INVALID_ARGUMENT",
            }
        },
        response=None,
    )
    mock_models.generate_content = mock_generate_content
    mock_client.return_value.models = mock_models

    with patch("langchain_google_genai.chat_models.Client", mock_client):
        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            max_retries=0,  # Disable retries for faster test
        )

        with pytest.raises(
            ContextOverflowError,
            match="exceeds the maximum number of tokens allowed",
        ):
            chat.invoke("test")


async def test_context_overflow_error_invoke_async() -> None:
    """Test token overflow is converted to `ContextOverflowError` (async)."""
    with patch("langchain_google_genai.chat_models.Client") as mock_client_class:
        mock_client_instance = Mock()
        mock_client_class.return_value = mock_client_instance

        context_overflow_error = ClientError(
            code=400,
            response_json={
                "error": {
                    "message": (
                        "The input token count (1632254) exceeds the maximum "
                        "number of tokens allowed (1048576)."
                    ),
                    "status": "INVALID_ARGUMENT",
                }
            },
            response=None,
        )

        # Mock the aio.models.generate_content method for async calls
        mock_aio = Mock()
        mock_client_instance.aio = mock_aio
        mock_aio_models = Mock()
        mock_aio.models = mock_aio_models
        mock_aio_models.generate_content = AsyncMock(side_effect=context_overflow_error)

        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            max_retries=0,  # Disable retries for faster test
        )

        with pytest.raises(
            ContextOverflowError,
            match="exceeds the maximum number of tokens allowed",
        ):
            await chat.ainvoke("test")


def _raising_stream(error: Exception) -> Callable[..., Iterator[Any]]:
    """Build a stand-in for the SDK's streaming call.

    `generate_content_stream` is a generator function, so the request runs -- and
    the error is raised -- when the returned iterator is advanced, not when it is
    called. A `Mock(side_effect=...)` raises on the call instead, which would let
    a regression through.
    """

    def _stream(**_kwargs: Any) -> Iterator[Any]:
        yield from ()
        raise error

    return _stream


def _araising_stream(error: Exception) -> Callable[..., Any]:
    """Async counterpart to `_raising_stream`.

    The async SDK method is a coroutine that returns an async generator, so the
    request runs once that generator is iterated.
    """

    async def _stream(**_kwargs: Any) -> AsyncIterator[Any]:
        async def _gen() -> AsyncIterator[Any]:
            no_chunks: tuple[Any, ...] = ()
            for chunk in no_chunks:
                yield chunk
            raise error

        return _gen()

    return _stream


_CONTEXT_OVERFLOW_CLIENT_ERROR = ClientError(
    code=400,
    response_json={
        "error": {
            "message": (
                "The input token count (1632254) exceeds the maximum "
                "number of tokens allowed (1048576)."
            ),
            "status": "INVALID_ARGUMENT",
        }
    },
    response=None,
)


def _streaming_model(stream: Callable[..., Any], *, is_async: bool = False) -> Any:
    """Patch `Client` so the chat model streams through `stream`."""
    mock_client = Mock()
    if is_async:
        mock_client.return_value.aio.models.generate_content_stream = stream
    else:
        mock_client.return_value.models.generate_content_stream = stream
    return mock_client


def test_context_overflow_error_stream_sync() -> None:
    """Test token overflow is converted to `ContextOverflowError` (stream)."""
    mock_client = _streaming_model(_raising_stream(_CONTEXT_OVERFLOW_CLIENT_ERROR))

    with patch("langchain_google_genai.chat_models.Client", mock_client):
        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            max_retries=0,  # Disable retries for faster test
        )

        with pytest.raises(
            ContextOverflowError,
            match="exceeds the maximum number of tokens allowed",
        ):
            list(chat.stream("test"))


async def test_context_overflow_error_stream_async() -> None:
    """Test token overflow is converted to `ContextOverflowError` (astream)."""
    mock_client = _streaming_model(
        _araising_stream(_CONTEXT_OVERFLOW_CLIENT_ERROR), is_async=True
    )

    with patch("langchain_google_genai.chat_models.Client", mock_client):
        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            max_retries=0,  # Disable retries for faster test
        )

        with pytest.raises(
            ContextOverflowError,
            match="exceeds the maximum number of tokens allowed",
        ):
            [chunk async for chunk in chat.astream("test")]


@pytest.mark.parametrize(
    ("error", "model_error_type"),
    [
        (
            ClientError(
                code=401,
                response_json={"error": {"message": "bad key", "status": "UNAUTH"}},
                response=None,
            ),
            ModelAuthenticationError,
        ),
        (
            ServerError(
                code=503,
                response_json={"error": {"message": "busy", "status": "UNAVAILABLE"}},
                response=None,
            ),
            ModelAPIError,
        ),
    ],
)
def test_stream_error_classification(
    error: Exception, model_error_type: type[ModelError]
) -> None:
    """Streaming errors are classified the same as non-streaming ones.

    The SDK raises these while the stream is consumed, so classifying only at the
    call site would let them escape unclassified.
    """
    mock_client = _streaming_model(_raising_stream(error))

    with patch("langchain_google_genai.chat_models.Client", mock_client):
        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            max_retries=0,
        )

        with pytest.raises(model_error_type):
            list(chat.stream("test"))


async def test_astream_error_classification() -> None:
    """Streaming errors are classified on the async path too."""
    error = ClientError(
        code=429,
        response_json={"error": {"message": "slow down", "status": "EXHAUSTED"}},
        response=None,
    )
    mock_client = _streaming_model(_araising_stream(error), is_async=True)

    with patch("langchain_google_genai.chat_models.Client", mock_client):
        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            max_retries=0,
        )

        with pytest.raises(ModelRateLimitError) as exc_info:
            [chunk async for chunk in chat.astream("test")]

    assert exc_info.value.is_retryable is True


def test_context_overflow_error_backwards_compatibility() -> None:
    """Test that `GoogleContextOverflowError` can still be caught as `ClientError`.

    This ensures backwards compatibility: code that catches `ClientError` will
    continue to work, while new code can catch `ContextOverflowError`.
    """
    mock_client = Mock()
    mock_models = Mock()
    mock_generate_content = Mock()

    mock_generate_content.side_effect = ClientError(
        code=400,
        response_json={
            "error": {
                "message": (
                    "The input token count (1632254) exceeds the maximum "
                    "number of tokens allowed (1048576)."
                ),
                "status": "INVALID_ARGUMENT",
            }
        },
        response=None,
    )
    mock_models.generate_content = mock_generate_content
    mock_client.return_value.models = mock_models

    with patch("langchain_google_genai.chat_models.Client", mock_client):
        chat = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=SecretStr(FAKE_API_KEY),
            max_retries=0,  # Disable retries for faster test
        )

        with pytest.raises(ClientError) as exc_info:
            chat.invoke("test")

        # Verify it's both types (multiple inheritance)
        assert isinstance(exc_info.value, ClientError)
        assert isinstance(exc_info.value, ContextOverflowError)
        assert isinstance(exc_info.value, GoogleContextOverflowError)


def test_model_copy_does_not_close_shared_client() -> None:
    """Collecting a copy must not close the transport the original still uses.

    `model_copy` does not re-run the validator that builds the client, so a copy
    shares the original's `Client`. This test guards against a change that would
    make the copy close the transport when it is collected, which would break the
    original.
    """
    model = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )
    assert model.client is not None
    httpx_client = model.client._api_client._httpx_client
    assert httpx_client is not None
    assert not httpx_client.is_closed

    copy = model.model_copy(update={"callbacks": []})
    assert copy is not model
    assert copy.client is model.client

    copy_ref = weakref.ref(copy)
    del copy
    # Guard against a vacuous pass: the assertion below only means something if the
    # copy was really collected and so had its chance to run a finalizer.
    assert copy_ref() is None

    assert not httpx_client.is_closed


def test_client_closed_when_last_model_reference_dropped() -> None:
    """Dropping the last reference to a model closes its sync transport.

    The model owns no finalizer itself; closing rides on the `_ClientCleanup` token
    held as a private attribute, whose finalizer runs once no model shares the
    `Client` any more. That indirection is invisible from the model's public surface,
    so pin it here.
    """
    model = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )
    assert model.client is not None
    # Hold the transport only: a surviving reference to the `Client` would keep its
    # finalizer from running, so the assertion below would fail for the wrong reason.
    httpx_client = model.client._api_client._httpx_client
    assert httpx_client is not None
    assert not httpx_client.is_closed

    del model

    assert httpx_client.is_closed


async def test_dropping_model_closes_async_transports_inside_running_loop() -> None:
    """Dropping a model inside a running loop closes its async transports.

    `_ClientCleanup` schedules `aio.aclose()` on the running loop rather than awaiting
    it, so the close lands one loop cycle after the model is collected. The loop
    exception handler is captured because that scheduled close is fire-and-forget: a
    failure inside it would otherwise surface nowhere.
    """
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    handler_contexts: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, context: handler_contexts.append(context))

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            model = ChatGoogleGenerativeAI(
                model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
            )
            assert model.client is not None
            _ = model.async_client
            api_client = model.client._api_client
            # Materialize the cached aiohttp session; no request is sent.
            # Annotated `Any`: these are private SDK internals whose declared union
            # types do not narrow to the concrete transports being asserted on.
            aiohttp_session: Any = await api_client._get_aiohttp_session()
            async_httpx_client: Any = api_client._async_httpx_client
            assert not aiohttp_session.closed
            assert not async_httpx_client.is_closed

            # Hold the transports only: a surviving reference to the model, its
            # `Client`, or the `_ClientCleanup` token would keep the finalizer from
            # running, and the assertions below would fail for the wrong reason.
            del model, api_client
            await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)

    assert aiohttp_session.closed
    assert async_httpx_client.is_closed
    # Assert the whole list rather than filtering for "Unclosed": the SDK strips its
    # own unclosed-resource warnings, so a narrower filter would silently discard real
    # errors, such as a failure raised inside the scheduled `aclose()` task.
    assert handler_contexts == []
    assert [w for w in caught if issubclass(w.category, ResourceWarning)] == []


def test_cleanup_does_not_close_async_client_on_new_loop() -> None:
    """Finalization after the owning loop exits must not create a cleanup loop."""
    client = Mock()
    client.aio.aclose = AsyncMock()
    cleanup = _ClientCleanup(client)

    async def register_owning_loop(cleanup_token: _ClientCleanup) -> None:
        cleanup_token.register_async_loop()

    asyncio.run(register_owning_loop(cleanup))

    cleanup_ref = weakref.ref(cleanup)
    del cleanup

    assert cleanup_ref() is None
    client.close.assert_called_once_with()
    client.aio.aclose.assert_not_awaited()


def test_aclose_rejects_different_event_loop() -> None:
    """Explicit shutdown must not close async transports from another loop."""
    client = Mock()
    client.aio.aclose = AsyncMock()
    cleanup = _ClientCleanup(client)

    async def register_owning_loop(cleanup_token: _ClientCleanup) -> None:
        cleanup_token.register_async_loop()

    asyncio.run(register_owning_loop(cleanup))

    with pytest.raises(RuntimeError, match="event loop where it was used"):
        asyncio.run(cleanup.aclose())

    client.aio.aclose.assert_not_awaited()


async def test_aclose_closes_async_transports_on_owning_loop() -> None:
    """Explicit shutdown closes both async transports before their loop exits."""
    model = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )
    assert model.client is not None
    _ = model.async_client
    api_client = model.client._api_client
    sync_httpx_client = api_client._httpx_client
    assert sync_httpx_client is not None
    aiohttp_session: Any = await api_client._get_aiohttp_session()
    async_httpx_client: Any = api_client._async_httpx_client
    assert async_httpx_client is not None

    await model.aclose()

    assert sync_httpx_client.is_closed
    assert aiohttp_session.closed
    assert async_httpx_client.is_closed


def test_parse_chat_history_tool_calls_native_strips_tool_call_blocks() -> None:
    message = AIMessage(
        content=[
            {"type": "text", "text": "Looking it up."},
            {"type": "tool_call", "name": "search", "args": {}, "id": "call_1"},
            {"type": "invalid_tool_call", "name": "search", "args": "{bad"},
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={"model_provider": "google_genai"},
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].text == "Looking it up."
    assert parts[1].function_call is not None
    assert parts[1].function_call.name == "search"


def test_parse_chat_history_tool_calls_foreign_server_tool_filtered_silently() -> None:
    message = AIMessage(
        content=[
            {"type": "text", "text": "Searching."},
            {
                "type": "server_tool_call",
                "name": "web_search",
                "id": "srv_1",
                "args": {"query": "x"},
            },
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={"model_provider": "openai"},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 2
    assert parts[0].text == "Searching."
    assert parts[1].function_call is not None


def test_parse_chat_history_tool_calls_keeps_bare_string_content_blocks() -> None:
    message = AIMessage(
        content=["Hello.", "", {"type": "text", "text": "World."}],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
        response_metadata={"model_provider": "google_genai"},
    )

    _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert [part.text for part in parts[:2]] == ["Hello.", "World."]
    assert parts[2].function_call is not None


def test_dummy_thought_signature_survives_serialization_as_bypass_string() -> None:
    """The injected fallback signature must reach the API as a literal string.

    Reproduces https://github.com/langchain-ai/langchain-google/issues/1570:
    for Gemini 3+ models, `_parse_chat_history` injects a placeholder thought
    signature into function-call parts that lack one. The SDK's
    `encode_unserializable_types` base64-encodes `bytes` values, so unless the
    placeholder is restored after encoding, the API receives a base64 blob
    instead of the documented `skip_thought_signature_validator` bypass string
    and rejects the request.
    """
    from google.genai._common import convert_to_dict, encode_unserializable_types

    messages: list[BaseMessage] = [
        HumanMessage(content="What's the weather in SF?"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_weather",
                    "args": {"city": "SF"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(content="sunny, 70F", tool_call_id="call_1"),
    ]

    mock_client = Mock()
    mock_models = Mock()
    mock_generate_content = Mock()
    mock_generate_content.return_value = GenerateContentResponse(
        candidates=[Candidate(content=Content(parts=[Part(text="Done.")]))]
    )
    mock_models.generate_content = mock_generate_content
    mock_client.return_value.models = mock_models

    with patch("langchain_google_genai.chat_models.Client", mock_client):
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.1-pro-preview", google_api_key=SecretStr(FAKE_API_KEY)
        )
        llm.invoke(messages)

    contents = mock_generate_content.call_args.kwargs["contents"]
    function_call_parts = [
        part
        for content in contents
        for part in (content.parts or [])
        if part.function_call is not None
    ]
    assert len(function_call_parts) == 1
    # The fallback was injected by `_parse_chat_history`.
    assert function_call_parts[0].thought_signature

    # Run the same serialization the SDK applies before sending the request.
    encoded = encode_unserializable_types(convert_to_dict({"contents": contents}))
    encoded_contents = cast("list[dict[str, Any]]", encoded["contents"])
    encoded_parts = cast("list[dict[str, Any]]", encoded_contents[1]["parts"])
    encoded_signatures = [
        part.get("thought_signature") or part.get("thoughtSignature")
        for part in encoded_parts
    ]
    assert "skip_thought_signature_validator" in encoded_signatures


def test_lenient_conversion_logs_the_underlying_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    message = AIMessage(
        content=[
            {"type": "text", "text": "Here it is."},
            {"type": "image_url", "image_url": {"url": "./secrets/local.png"}},
        ],
        tool_calls=[{"name": "search", "args": {}, "id": "call_1"}],
    )

    with caplog.at_level(logging.WARNING):
        _, formatted_messages = _parse_chat_history([message])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert parts[0].text == "Here it is."
    assert "Dropping content block that cannot" in caplog.text
    assert "./secrets/local.png" in caplog.text
    assert "Media string must be one of" in caplog.text


def _stream_llm(parts_per_chunk: list[list[Part]]) -> AIMessageChunk:
    """Stream mocked candidate parts and return the aggregated chunk.

    Args:
        parts_per_chunk: Parts to emit, one inner list per streamed chunk.

    Returns:
        The result of merging every yielded chunk, as a caller of `.stream()`
        would accumulate it.
    """
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, google_api_key=SecretStr(FAKE_API_KEY)
    )
    assert llm.client is not None

    def mock_stream(**_kwargs: Any) -> Iterator[GenerateContentResponse]:
        for i, parts in enumerate(parts_per_chunk, start=1):
            # Gemini puts the finish reason on the last chunk.
            last = i == len(parts_per_chunk)
            yield GenerateContentResponse(
                candidates=[
                    Candidate(
                        content=Content(parts=parts),
                        finish_reason=FinishReason.STOP if last else None,
                    )
                ]
            )

    with patch.object(
        llm.client.models, "generate_content_stream", side_effect=mock_stream
    ):
        chunks = list(llm.stream([HumanMessage(content="hi")]))

    aggregated = chunks[0]
    for chunk in chunks[1:]:
        aggregated = aggregated + chunk
    return aggregated


def _image_part(data: bytes) -> Part:
    return Part(inline_data=Blob(data=data, mime_type="image/png"))


def _dict_blocks(message: AIMessageChunk) -> list[dict[str, Any]]:
    """Return the dict content blocks of `message`, narrowed for type checking."""
    assert isinstance(message.content, list)
    return [block for block in message.content if isinstance(block, dict)]


@pytest.mark.parametrize("same_chunk", [True, False])
def test_stream_multiple_images_stay_separate(same_chunk: bool) -> None:
    """Consecutive images must get distinct indices instead of merging.

    Sharing an index makes `merge_lists` concatenate the two data URLs into one
    unusable string, which breaks multi-image (Nanobanana) responses.
    """
    parts = [_image_part(b"AAAA"), _image_part(b"BBBB")]
    parts_per_chunk = [parts] if same_chunk else [[parts[0]], [parts[1]]]

    aggregated = _stream_llm(parts_per_chunk)

    blocks = _dict_blocks(aggregated)
    assert [block["index"] for block in blocks] == [0, 1]
    assert [block["image_url"]["url"] for block in blocks] == [
        "data:image/png;base64,QUFBQQ==",
        "data:image/png;base64,QkJCQg==",
    ]


def test_stream_parallel_tool_calls_get_distinct_indices() -> None:
    """Parallel function calls must get distinct indices.

    Gemini does not send an index, so without one assigned here consumers that
    key blocks by index (the `v3` event stream) collapse both calls into one and
    strand the thought signature of the dropped call.
    """
    aggregated = _stream_llm(
        [
            [
                Part(
                    function_call=FunctionCall(
                        name="get_weather", args={"location": "SF"}, id="call_1"
                    ),
                    thought_signature=b"sig-1",
                )
            ],
            [
                Part(
                    function_call=FunctionCall(
                        name="get_weather", args={"location": "Boston"}, id="call_2"
                    )
                )
            ],
        ]
    )

    assert [chunk["index"] for chunk in aggregated.tool_call_chunks] == [0, 1]
    assert [call["id"] for call in aggregated.tool_calls] == ["call_1", "call_2"]
    assert [call["args"] for call in aggregated.tool_calls] == [
        {"location": "SF"},
        {"location": "Boston"},
    ]
    # The retained signature must still resolve to a surviving tool call.
    signatures = aggregated.additional_kwargs[_FUNCTION_CALL_THOUGHT_SIGNATURES_MAP_KEY]
    assert set(signatures) <= {call["id"] for call in aggregated.tool_calls}


def test_stream_text_deltas_still_merge() -> None:
    """Text arrives as deltas, so it must keep sharing one index."""
    aggregated = _stream_llm([[Part(text="Hel")], [Part(text="lo")]])

    assert aggregated.text == "Hello"
    if isinstance(aggregated.content, list):
        assert len(aggregated.content) == 1


def test_stream_reasoning_and_tool_calls_share_one_index_space() -> None:
    """Content blocks and tool call chunks must draw from the same counter.

    `AIMessageChunk.content_blocks` flattens both into a single keyspace, so a
    separately numbered tool call would collide with the reasoning block.
    """
    aggregated = _stream_llm(
        [
            [Part(text="thinking...", thought=True)],
            [Part(function_call=FunctionCall(name="f1", args={"a": 1}, id="call_1"))],
            [Part(function_call=FunctionCall(name="f2", args={"b": 2}, id="call_2"))],
        ]
    )

    assert [block["index"] for block in _dict_blocks(aggregated)] == [0]
    assert [chunk["index"] for chunk in aggregated.tool_call_chunks] == [1, 2]


# --- Agentic video understanding (per-part `media_processing`) ---

_AGENTIC_MODEL = "gemini-3.7-flash"

_YOUTUBE_URL = "https://www.youtube.com/watch?v=9hE5-98ZeCg"


def test_tool_use_prompt_tokens_counted_as_input() -> None:
    """Server-side tool use tokens are input tokens, so the parts must sum."""
    response = GenerateContentResponse(
        candidates=[Candidate(content=Content(role="model", parts=[Part(text="ok")]))],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=58,
            candidates_token_count=61,
            thoughts_token_count=152,
            tool_use_prompt_token_count=131,
            total_token_count=402,
        ),
    )

    message = _response_to_result(response).generations[0].message
    assert isinstance(message, AIMessage)
    usage = message.usage_metadata

    assert usage is not None
    assert usage["input_tokens"] == 58 + 131
    assert usage["output_tokens"] == 61 + 152
    assert usage["input_tokens"] + usage["output_tokens"] == usage["total_tokens"]


def test_grounded_cache_read_within_prompt_kept() -> None:
    """A cached count within the prompt is kept on grounded calls."""
    response = GenerateContentResponse(
        candidates=[Candidate(content=Content(role="model", parts=[Part(text="ok")]))],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=58_700,
            tool_use_prompt_token_count=40_000,
            cached_content_token_count=50_000,
            candidates_token_count=3_800,
            total_token_count=102_500,
        ),
    )

    message = _response_to_result(response).generations[0].message
    assert isinstance(message, AIMessage)
    usage = message.usage_metadata

    assert usage is not None
    assert usage["input_tokens"] == 98_700
    assert usage["input_token_details"]["cache_read"] == 50_000
    assert usage["input_tokens"] + usage["output_tokens"] == usage["total_tokens"]


def test_cache_read_above_prompt_dropped() -> None:
    """A cached count above the prompt is dropped rather than clamped."""
    response = GenerateContentResponse(
        candidates=[Candidate(content=Content(role="model", parts=[Part(text="ok")]))],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=58_700,
            tool_use_prompt_token_count=40_000,
            cached_content_token_count=90_000,
            candidates_token_count=3_800,
            total_token_count=102_500,
        ),
    )

    message = _response_to_result(response).generations[0].message
    assert isinstance(message, AIMessage)
    usage = message.usage_metadata

    assert usage is not None
    assert usage["input_tokens"] == 98_700
    assert usage["input_token_details"]["cache_read"] == 0


def test_stream_cache_read_above_prompt_dropped() -> None:
    """Summed streaming chunks don't carry a cached count above the prompt."""
    chunks = [
        GenerateContentResponse(
            candidates=[
                Candidate(content=Content(role="model", parts=[Part(text=text)]))
            ],
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_token_count=58_700,
                cached_content_token_count=cached,
                candidates_token_count=out,
                total_token_count=58_700 + out,
            ),
        )
        for text, cached, out in [
            ("a", 1_000_000, 10),
            ("b", 2_900_000, 20),
        ]
    ]

    prev: UsageMetadata | None = None
    for chunk in chunks:
        msg = _response_to_result(chunk, stream=True, prev_usage=prev)
        message = msg.generations[0].message
        assert isinstance(message, AIMessage)
        usage = message.usage_metadata
        assert usage is not None
        prev = usage if prev is None else add_usage(prev, usage)

    assert prev is not None
    assert prev["input_tokens"] == 58_700
    assert prev["input_token_details"]["cache_read"] == 0


def _video_media_block(**overrides: Any) -> dict[str, Any]:
    """Build a `media` content block referencing an uploaded video."""
    block: dict[str, Any] = {
        "type": "media",
        "file_uri": "https://example.invalid/files/lecture",
        "mime_type": "video/mp4",
    }
    block.update(overrides)
    return block


@pytest.mark.parametrize(
    "block",
    [
        {
            "type": "media",
            "file_uri": "https://example.invalid/files/lecture",
            "mime_type": "video/mp4",
            "media_processing": "AGENTIC",
        },
        {
            "type": "file",
            "file_id": "https://example.invalid/files/lecture",
            "mime_type": "video/mp4",
            "media_processing": "AGENTIC",
        },
    ],
)
def test_media_processing_on_file_reference_blocks(block: dict[str, Any]) -> None:
    """`media_processing` reaches the part for each file-reference block shape."""
    parts = _convert_to_parts([block], model=_AGENTIC_MODEL)

    assert len(parts) == 1
    assert parts[0].media_processing == MediaProcessing.AGENTIC
    assert parts[0].file_data is not None
    assert parts[0].file_data.file_uri == "https://example.invalid/files/lecture"


@pytest.mark.parametrize(
    ("block", "expected_uri"),
    [
        ({"type": "video", "url": _YOUTUBE_URL}, _YOUTUBE_URL),
        ({"type": "video", "url": "https://youtu.be/9hE5"}, "https://youtu.be/9hE5"),
        ({"type": "video", "url": "gs://bucket/v.mp4"}, "gs://bucket/v.mp4"),
        ({"type": "video", "file_id": "files/abc123"}, "files/abc123"),
    ],
)
def test_provider_resolved_uris_are_not_downloaded(
    block: dict[str, Any], expected_uri: str
) -> None:
    """URIs Gemini resolves itself become `file_data` instead of inline bytes."""
    parts = _convert_to_parts([block], model=_AGENTIC_MODEL)

    assert parts[0].inline_data is None
    assert parts[0].file_data is not None
    assert parts[0].file_data.file_uri == expected_uri


def test_provider_resolved_uri_carries_media_processing() -> None:
    """The standard `video` block can request agentic processing."""
    block = {
        "type": "video",
        "url": _YOUTUBE_URL,
        "mime_type": "video/mp4",
        "media_processing": "AGENTIC",
    }

    parts = _convert_to_parts([block], model=_AGENTIC_MODEL)

    assert parts[0].file_data is not None
    assert parts[0].media_processing == MediaProcessing.AGENTIC


def test_other_urls_are_still_downloaded_inline() -> None:
    """Arbitrary URLs keep the existing download-and-inline behavior."""
    block = {"type": "image", "url": "https://example.invalid/cat.jpg"}

    with patch(
        "langchain_google_genai._image_utils.ImageBytesLoader._bytes_from_url",
        return_value=b"raw-bytes",
    ):
        parts = _convert_to_parts([block], model=_AGENTIC_MODEL)

    assert parts[0].file_data is None
    assert parts[0].inline_data is not None
    assert parts[0].inline_data.data == b"raw-bytes"


def test_media_file_uri_without_mime_type() -> None:
    """A `file_uri` needs no MIME type; the API infers it (e.g. YouTube URLs)."""
    block = {"type": "media", "file_uri": "https://www.youtube.com/watch?v=abc123"}

    parts = _convert_to_parts([block], model=_AGENTIC_MODEL)

    assert len(parts) == 1
    assert parts[0].file_data is not None
    assert parts[0].file_data.file_uri == "https://www.youtube.com/watch?v=abc123"
    assert parts[0].file_data.mime_type is None


def test_media_inline_data_still_requires_mime_type() -> None:
    """Inline bytes carry no type information, so a MIME type stays required."""
    block = {"type": "media", "data": base64.b64encode(b"video").decode()}

    with pytest.raises(ValueError, match="Missing mime_type in media part"):
        _convert_to_parts([block], model=_AGENTIC_MODEL)


def test_media_processing_on_inline_data_block() -> None:
    """`media_processing` reaches the part for inline (base64) video data."""
    block = {
        "type": "video",
        "base64": base64.b64encode(b"fake_video_data").decode(),
        "mime_type": "video/mp4",
        "media_processing": "AGENTIC",
    }

    parts = _convert_to_parts([block], model=_AGENTIC_MODEL)

    assert len(parts) == 1
    assert parts[0].media_processing == MediaProcessing.AGENTIC
    assert parts[0].inline_data is not None


def test_media_processing_mixed_modes_across_videos() -> None:
    """Different videos in one message can use different processing modes."""
    content = [
        _video_media_block(file_uri="lecture", media_processing="AGENTIC"),
        _video_media_block(file_uri="experiment", media_processing="STATIC"),
        {"type": "text", "text": "Compare them."},
    ]

    parts = _convert_to_parts(content, model=_AGENTIC_MODEL)

    assert [part.media_processing for part in parts] == [
        MediaProcessing.AGENTIC,
        MediaProcessing.STATIC,
        None,
    ]


def test_media_processing_omitted_leaves_field_unset() -> None:
    """Blocks without `media_processing` are unchanged."""
    parts = _convert_to_parts([_video_media_block()], model=_AGENTIC_MODEL)

    assert parts[0].media_processing is None


def _agentic_candidate() -> Candidate:
    """Build a response candidate shaped like an agentic video response."""
    return Candidate(
        content=Content(
            role="model",
            parts=[
                Part(tool_call=ToolCall(id="call_1"), thought_signature=b"\x01"),
                Part(
                    tool_response=ToolResponse(id="call_1"),
                    thought_signature=b"\x02",
                ),
                Part(text="VX9", thought_signature=b"\x03"),
            ],
        )
    )


def test_parse_agentic_media_processing_steps() -> None:
    """Media processing steps surface as standard server tool blocks."""
    message = _parse_response_candidate(_agentic_candidate(), model_name=_AGENTIC_MODEL)

    assert isinstance(message.content, list)
    call, result, text = message.content

    assert call == {
        "type": "server_tool_call",
        "name": "media_processing",
        "id": "call_1",
        "args": {},
        "extras": {"signature": base64.b64encode(b"\x01").decode()},
    }
    assert result == {
        "type": "server_tool_result",
        "tool_call_id": "call_1",
        "status": "success",
        "output": {},
        "extras": {
            "block_type": "media_processing",
            "signature": base64.b64encode(b"\x02").decode(),
        },
    }
    assert text["type"] == "text"  # type: ignore[index]


def test_agentic_media_processing_steps_excluded_from_history() -> None:
    """Media processing steps must not be replayed.

    The API rejects echoed steps with "Tool type of tool_call part does not match
    with tool call context", so a follow-up turn would fail outright if these
    blocks were converted back into parts. Video context is preserved by the
    original media part instead.
    """
    ai_message = _parse_response_candidate(
        _agentic_candidate(), model_name=_AGENTIC_MODEL
    )
    history = [
        HumanMessage(content=[_video_media_block(media_processing="AGENTIC")]),
        ai_message,
        HumanMessage("And at the 20 second mark?"),
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, contents = _parse_chat_history(history, model=_AGENTIC_MODEL)

    # Dropping these is expected, so it must not look like an unsupported tool.
    assert [str(warning.message) for warning in caught] == []

    user_turn, model_turn, follow_up = contents
    # The video part still carries the mode, so the model can re-navigate it.
    assert user_turn.parts is not None
    assert user_turn.parts[0].media_processing == MediaProcessing.AGENTIC
    # Only the text survives from the model turn.
    assert model_turn.parts is not None
    assert [part.text for part in model_turn.parts] == ["VX9"]
    assert all(part.tool_call is None for part in model_turn.parts)
    assert all(part.tool_response is None for part in model_turn.parts)
    assert follow_up.parts is not None


_MEDIA_PROCESSING_CALL_BLOCK = {
    "type": "server_tool_call",
    "name": "media_processing",
    "id": "call_1",
    "args": {},
}

_MEDIA_PROCESSING_RESULT_BLOCK = {
    "type": "server_tool_result",
    "tool_call_id": "call_1",
    "status": "success",
    "output": {},
    "extras": {"block_type": "media_processing"},
}


@pytest.mark.parametrize(
    "block", [_MEDIA_PROCESSING_CALL_BLOCK, _MEDIA_PROCESSING_RESULT_BLOCK]
)
def test_media_processing_blocks_are_never_replayed(block: dict[str, Any]) -> None:
    """Media processing steps produce no parts when replayed.

    The result shape in particular must not be misread as a code execution result.
    """
    assert _convert_to_parts([block], model=_AGENTIC_MODEL) == []


def test_media_processing_blocks_dropped_from_v1_content() -> None:
    """The v1 replay path drops the steps too, not just the native one."""
    v1_message = AIMessage(
        content=[
            _MEDIA_PROCESSING_CALL_BLOCK,
            _MEDIA_PROCESSING_RESULT_BLOCK,
            {"type": "text", "text": "VX9"},
        ],
        response_metadata={"model_provider": "google_genai", "output_version": "v1"},
    )

    _, contents = _parse_chat_history(
        [
            HumanMessage(content=[_video_media_block(media_processing="AGENTIC")]),
            v1_message,
        ],
        model=_AGENTIC_MODEL,
    )

    model_turn = contents[1]
    assert model_turn.parts is not None
    assert [part.text for part in model_turn.parts] == ["VX9"]


def test_normalize_regional_and_resource_model_names() -> None:
    """Verify regional and resource-path prefixes normalize properly."""
    msg = HumanMessage(content="Hello")

    regional_pro = ChatGoogleGenerativeAI(
        model="publishers/google/models/au.gemini-3.1-pro-preview",
        api_key=SecretStr(FAKE_API_KEY),
    )
    assert regional_pro.temperature is None
    assert regional_pro.profile
    assert regional_pro.profile == _get_default_model_profile("gemini-3.1-pro-preview")

    regional_fixed = ChatGoogleGenerativeAI(
        model="au.gemini-3.5-flash-lite",
        temperature=0.3,
        api_key=SecretStr(FAKE_API_KEY),
    )
    with pytest.warns(UserWarning, match="will be ignored"):
        req = regional_fixed._prepare_request([msg])
    assert "temperature" not in req["config"].model_dump(exclude_unset=True)


def test_stream_empty_candidates_preserves_usage_metadata() -> None:
    """Streaming chunk with empty candidates still attaches usage_metadata."""
    response = GenerateContentResponse(
        candidates=[],
        usage_metadata=GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=5,
            total_token_count=15,
        ),
    )
    result = _response_to_result(response, stream=True)
    chunk_msg = result.generations[0].message
    assert isinstance(chunk_msg, AIMessageChunk)
    assert chunk_msg.usage_metadata is not None
    assert chunk_msg.usage_metadata["input_tokens"] == 10
    assert chunk_msg.usage_metadata["output_tokens"] == 5
    assert chunk_msg.usage_metadata["total_tokens"] == 15


@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [
        (FinishReason.STOP, "stop"),
        (FinishReason.MAX_TOKENS, "length"),
        (FinishReason.SAFETY, "refusal"),
        (FinishReason.PROHIBITED_CONTENT, "refusal"),
        (FinishReason.BLOCKLIST, "refusal"),
        (FinishReason.RECITATION, "content_filter"),
        (FinishReason.SPII, "content_filter"),
        (FinishReason.LANGUAGE, "content_filter"),
        (FinishReason.IMAGE_SAFETY, "content_filter"),
        (FinishReason.IMAGE_PROHIBITED_CONTENT, "content_filter"),
        (FinishReason.IMAGE_RECITATION, "content_filter"),
        (FinishReason.MALFORMED_FUNCTION_CALL, "error"),
        (FinishReason.OTHER, "other"),
        (FinishReason.FINISH_REASON_UNSPECIFIED, "other"),
    ],
)
def test_normalized_finish_reason(finish_reason: FinishReason, expected: str) -> None:
    response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(role="model", parts=[Part(text="ok")]),
                finish_reason=finish_reason,
            )
        ]
    )

    info = _response_to_result(response).generations[0].generation_info

    assert info is not None
    assert info["finish_reason"] == finish_reason.name
    assert info["normalized_finish_reason"] == expected
    assert "finish_state" not in info


def test_normalized_finish_reason_lowercase_raw_value() -> None:
    assert _finish_reason_fields("max_tokens", has_tool_calls=False) == {
        "normalized_finish_reason": "length"
    }


def test_normalized_finish_reason_unknown_value() -> None:
    mock_candidate = Mock(spec=Candidate)
    mock_candidate.finish_reason = 999
    mock_candidate.safety_ratings = []
    mock_candidate.content = Content(role="model", parts=[Part(text="ok")])
    mock_response = Mock(spec=GenerateContentResponse)
    mock_response.candidates = [mock_candidate]
    mock_response.model_version = MODEL_NAME
    mock_response.usage_metadata = None
    mock_response.prompt_feedback = None

    info = _response_to_result(mock_response).generations[0].generation_info

    assert info is not None
    assert info["finish_reason"] == "UNKNOWN_999"
    assert info["normalized_finish_reason"] == "other"


def test_normalized_finish_reason_absent() -> None:
    response = GenerateContentResponse(
        candidates=[Candidate(content=Content(role="model", parts=[Part(text="ok")]))]
    )

    info = _response_to_result(response).generations[0].generation_info

    assert info is not None
    assert "finish_reason" not in info
    assert "normalized_finish_reason" not in info


@pytest.mark.parametrize("stream", [False, True])
def test_normalized_finish_reason_tool_call(stream: bool) -> None:
    response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(
                    role="model",
                    parts=[
                        Part(
                            function_call=FunctionCall(
                                name="get_weather", args={"city": "Paris"}
                            )
                        )
                    ],
                ),
                finish_reason=FinishReason.STOP,
            )
        ]
    )

    info = _response_to_result(response, stream=stream).generations[0].generation_info

    assert info is not None
    assert info["finish_reason"] == "STOP"
    assert info["normalized_finish_reason"] == "tool_call"


def test_normalized_finish_reason_invoke() -> None:
    llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=FAKE_API_KEY)
    assert llm.client is not None
    response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(role="model", parts=[Part(text="ok")]),
                finish_reason=FinishReason.MAX_TOKENS,
            )
        ]
    )

    with patch.object(llm.client.models, "generate_content", return_value=response):
        message = llm.invoke("hi")

    assert message.response_metadata["finish_reason"] == "MAX_TOKENS"
    assert message.response_metadata["normalized_finish_reason"] == "length"


def test_normalized_finish_reason_stream() -> None:
    llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=FAKE_API_KEY)
    assert llm.client is not None
    responses = [
        GenerateContentResponse(
            candidates=[
                Candidate(content=Content(role="model", parts=[Part(text="Hel")]))
            ]
        ),
        GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(role="model", parts=[Part(text="lo")]),
                    finish_reason=FinishReason.STOP,
                )
            ]
        ),
    ]

    with patch.object(
        llm.client.models, "generate_content_stream", return_value=iter(responses)
    ):
        chunks = list(llm.stream("hi"))

    assert "normalized_finish_reason" not in chunks[0].response_metadata
    assert chunks[1].response_metadata["normalized_finish_reason"] == "stop"
    full = chunks[0]
    for chunk in chunks[1:]:
        full += chunk
    assert full.response_metadata["finish_reason"] == "STOP"
    assert full.response_metadata["normalized_finish_reason"] == "stop"


def _split_tool_call_responses() -> list[GenerateContentResponse]:
    return [
        GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(
                        role="model",
                        parts=[
                            Part(
                                function_call=FunctionCall(
                                    name="get_weather", args={"city": "Paris"}
                                )
                            )
                        ],
                    )
                )
            ]
        ),
        GenerateContentResponse(
            candidates=[
                Candidate(
                    content=Content(role="model", parts=[Part(text="")]),
                    finish_reason=FinishReason.STOP,
                )
            ]
        ),
    ]


def test_normalized_finish_reason_stream_split_tool_call() -> None:
    llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=FAKE_API_KEY)
    assert llm.client is not None

    with patch.object(
        llm.client.models,
        "generate_content_stream",
        return_value=iter(_split_tool_call_responses()),
    ):
        chunks = list(llm.stream("hi"))

    full = chunks[0]
    for chunk in chunks[1:]:
        full += chunk
    assert isinstance(full, AIMessageChunk)
    assert full.tool_calls
    assert full.response_metadata["finish_reason"] == "STOP"
    assert full.response_metadata["normalized_finish_reason"] == "tool_call"


async def test_normalized_finish_reason_astream_split_tool_call() -> None:
    llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=FAKE_API_KEY)
    assert llm.async_client is not None

    async def _responses() -> AsyncIterator[GenerateContentResponse]:
        for response in _split_tool_call_responses():
            yield response

    with patch.object(
        llm.async_client.models,
        "generate_content_stream",
        AsyncMock(return_value=_responses()),
    ):
        chunks = [chunk async for chunk in llm.astream("hi")]

    full = chunks[0]
    for chunk in chunks[1:]:
        full += chunk
    assert full.response_metadata["normalized_finish_reason"] == "tool_call"


# --- Issue #1618: cached_content must strip tools, tool_config, system_instruction ---


@tool
def _dummy_tool_for_cached_content_test(x: str) -> str:
    """A dummy tool for testing cached_content stripping."""
    return x


def test_cached_content_strips_tools_tool_config_system_instruction() -> None:
    """With cached_content set, config must omit tools, tool_config, system_instruction.

    See: https://github.com/langchain-ai/langchain-google/issues/1618
    """
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    messages: list[BaseMessage] = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="Hello"),
    ]
    with pytest.warns(UserWarning, match="tools, system_instruction"):
        request = llm._prepare_request(
            messages,
            tools=cast("Sequence[Any]", [_dummy_tool_for_cached_content_test]),
            cached_content="cachedContents/test-cache-123",
        )
    config = request["config"]

    assert config.cached_content == "cachedContents/test-cache-123"
    assert config.tools is None
    assert config.tool_config is None
    assert config.system_instruction is None


def test_cached_content_not_set_preserves_tools_and_system_instruction() -> None:
    """When cached_content is not set, tools and system_instruction remain in config."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    messages: list[BaseMessage] = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="Hello"),
    ]
    request = llm._prepare_request(
        messages,
        tools=cast("Sequence[Any]", [_dummy_tool_for_cached_content_test]),
        cached_content=None,
    )
    config = request["config"]

    assert config.cached_content is None
    assert config.tools is not None
    assert len(config.tools) >= 1
    assert config.system_instruction is not None


def test_cached_content_without_dropped_fields_does_not_warn() -> None:
    """No warning when `cached_content` is set but nothing has to be dropped."""
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=SecretStr(FAKE_API_KEY),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        request = llm._prepare_request(
            [HumanMessage(content="Hello")],
            cached_content="cachedContents/test-cache-123",
        )

    assert request["config"].cached_content == "cachedContents/test-cache-123"


def test_cached_content_with_bound_tools_invoke() -> None:
    """Model-level `cached_content` plus `bind_tools`, as `create_agent` uses it.

    Agents always bind tools and usually send a system message, so the request
    reaching the API must still omit them when a cache is configured.
    """
    chat, mock_generate_content = _mock_chat(
        cached_content="cachedContents/test-cache-123"
    )
    bound = chat.bind_tools([_dummy_tool_for_cached_content_test])

    with pytest.warns(UserWarning, match="cached_content"):
        bound.invoke(
            [
                SystemMessage(content="You are a helpful assistant."),
                HumanMessage(content="Hello"),
            ]
        )

    config = mock_generate_content.call_args.kwargs["config"]
    assert config.cached_content == "cachedContents/test-cache-123"
    assert config.tools is None
    assert config.tool_config is None
    assert config.system_instruction is None


class _CachedJoke(BaseModel):
    """A joke."""

    setup: str


def test_cached_content_function_calling_raises_without_tool_call() -> None:
    """Structured output raises, not returns `None`, when a cached call skips the tool.

    The schema tool and forced `tool_choice` are not sent with `cached_content`,
    so a text reply must surface as an error rather than a silent `None`.
    """
    chat, _ = _mock_chat(cached_content="cachedContents/test-cache-123")

    with pytest.warns(UserWarning, match="function_calling") as record:
        structured = chat.with_structured_output(_CachedJoke, method="function_calling")
    assert record[0].filename == __file__

    with (
        pytest.warns(UserWarning, match="cached_content"),
        pytest.raises(OutputParserException, match="cached_content"),
    ):
        structured.invoke("Tell me a joke")


def test_cached_content_function_calling_parses_tool_call() -> None:
    """A tool call from a cache that holds the schema tool still parses."""
    chat, mock_generate_content = _mock_chat(
        cached_content="cachedContents/test-cache-123"
    )
    mock_generate_content.return_value = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(
                    parts=[
                        Part(
                            function_call=FunctionCall(
                                name="_CachedJoke", args={"setup": "Why?"}
                            )
                        )
                    ]
                )
            )
        ],
    )

    with pytest.warns(UserWarning, match="cached_content"):
        structured = chat.with_structured_output(_CachedJoke, method="function_calling")
        result = structured.invoke("Tell me a joke")

    assert result == _CachedJoke(setup="Why?")


def test_cached_content_function_calling_include_raw_reports_parsing_error() -> None:
    """With `include_raw=True`, a missing tool call lands in `parsing_error`.

    The `include_raw` contract reports parsing failures without raising, so the
    raw message must still be returned.
    """
    chat, _ = _mock_chat(cached_content="cachedContents/test-cache-123")

    with pytest.warns(UserWarning, match="cached_content"):
        structured = chat.with_structured_output(
            _CachedJoke, method="function_calling", include_raw=True
        )
        result = structured.invoke("Tell me a joke")

    assert isinstance(result, dict)
    assert isinstance(result["raw"], AIMessage)
    assert result["raw"].content == "test response"
    assert result["parsed"] is None
    assert isinstance(result["parsing_error"], OutputParserException)
