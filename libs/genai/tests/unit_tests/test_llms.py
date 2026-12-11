from collections.abc import Iterator
from typing import Any
from unittest.mock import ANY, Mock, patch

import pytest
from google.genai.types import (
    Candidate,
    Content,
    GenerateContentResponse,
    Part,
)
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from pydantic import SecretStr

from langchain_google_genai import ChatGoogleGenerativeAI, __version__
from langchain_google_genai.llms import GoogleGenerativeAI

MODEL_NAME = "gemini-3.5-flash"


def test_tracing_params() -> None:
    # Test standard tracing params
    llm = GoogleGenerativeAI(model=MODEL_NAME, google_api_key="foo")
    ls_params = llm._get_ls_params()
    assert ls_params == {
        "ls_provider": "google_genai",
        "ls_model_type": "llm",
        "ls_model_name": MODEL_NAME,
    }
    assert llm.client.temperature is None

    llm_25 = GoogleGenerativeAI(model="gemini-2.5-flash", google_api_key="foo")
    assert llm_25.client.temperature == 0.7
    assert llm.metadata is not None
    assert llm.metadata["lc_versions"]["langchain-google-genai"] == __version__

    llm = GoogleGenerativeAI(
        model=MODEL_NAME,
        temperature=0.1,
        max_output_tokens=10,
        google_api_key="foo",
    )
    ls_params = llm._get_ls_params()
    assert ls_params == {
        "ls_provider": "google_genai",
        "ls_model_type": "llm",
        "ls_model_name": MODEL_NAME,
        "ls_temperature": 0.1,
        "ls_max_tokens": 10,
    }

    # Test initialization with an invalid argument to check warning
    with patch("langchain_google_genai.llms.logger.warning") as mock_warning:
        llm = GoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key="foo",
            safety_setting={
                "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_LOW_AND_ABOVE"
            },  # Invalid arg
        )
        assert llm.model == f"models/{MODEL_NAME}"
        ls_params = llm._get_ls_params()
        assert ls_params.get("ls_model_name") == MODEL_NAME
        mock_warning.assert_called_once()
        call_args = mock_warning.call_args[0][0]
        assert "Unexpected argument 'safety_setting'" in call_args
        assert "Did you mean: 'safety_settings'?" in call_args


def test_generation_config_fields_are_passed_to_internal_chat_model() -> None:
    """Test generation config fields propagate to the internal chat model client."""
    llm = GoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key="foo",
        frequency_penalty=0.2,
        presence_penalty=0.1,
        candidate_count=2,
    )

    assert llm.n == 2
    assert llm.client.frequency_penalty == 0.2
    assert llm.client.presence_penalty == 0.1
    assert llm.client.n == 2

    request = llm.client._prepare_request([])
    config = request["config"]
    assert config.frequency_penalty == 0.2
    assert config.presence_penalty == 0.1
    assert config.candidate_count == 2


def test_fixed_sampling_model_omits_sampling_parameters() -> None:
    llm = GoogleGenerativeAI(
        model="gemini-3.6-flash",
        google_api_key="foo",
        temperature=0.2,
        top_k=10,
        top_p=0.8,
    )

    with pytest.warns(UserWarning, match="will be ignored"):
        request = llm.client._prepare_request([HumanMessage(content="test")])
    request_config = request["config"].model_dump(exclude_unset=True)

    assert {"temperature", "top_k", "top_p"}.isdisjoint(request_config)


def test_base_url_support() -> None:
    """Test that `base_url` is properly passed through to `ChatGoogleGenerativeAI`."""
    mock_client_instance = Mock()
    mock_models = Mock()
    mock_generate_content = Mock()

    # Create a proper mock response with the required attributes
    mock_response = GenerateContentResponse(
        candidates=[Candidate(content=Content(parts=[Part(text="test response")]))],
        prompt_feedback=None,  # This is optional and can be None
    )
    mock_generate_content.return_value = mock_response
    mock_models.generate_content = mock_generate_content
    mock_client_instance.models = mock_models

    mock_client_class = Mock()
    mock_client_class.return_value = mock_client_instance

    base_url = "https://example.com"
    param_api_key = "[secret]"
    param_secret_api_key = SecretStr(param_api_key)
    param_transport = "rest"

    with patch(
        "langchain_google_genai.chat_models.Client",
        mock_client_class,
    ):
        llm = GoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=param_secret_api_key,
            base_url=base_url,
            transport=param_transport,
        )

        response = llm.invoke("test")
        assert response == "test response"

    mock_client_class.assert_called_once_with(
        api_key=param_api_key,
        http_options=ANY,
    )
    call_http_options = mock_client_class.call_args_list[0].kwargs["http_options"]
    assert call_http_options.base_url == base_url


def _fake_chat_stream(*_args: Any, **_kwargs: Any) -> Iterator[ChatGenerationChunk]:
    yield ChatGenerationChunk(
        message=AIMessageChunk(content="hello"), generation_info={}
    )
    # Usage-only chunk (no candidates)
    yield ChatGenerationChunk(
        message=AIMessageChunk(
            content="",
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        ),
        generation_info={"finish_reason": "STOP"},
    )


def test_stream_preserves_usage_only_chunk() -> None:
    llm = GoogleGenerativeAI(model=MODEL_NAME, google_api_key="foo")
    with patch.object(ChatGoogleGenerativeAI, "_stream", _fake_chat_stream):
        chunks = list(llm._stream("hi"))

    assert [c.text for c in chunks] == ["hello", ""]
    assert chunks[1].generation_info == {
        "finish_reason": "STOP",
        "usage_metadata": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }


async def test_astream_preserves_usage_only_chunk() -> None:
    llm = GoogleGenerativeAI(model=MODEL_NAME, google_api_key="foo")
    with patch.object(ChatGoogleGenerativeAI, "_stream", _fake_chat_stream):
        chunks = [c async for c in llm._astream("hi")]

    assert [c.text for c in chunks] == ["hello", ""]
    assert chunks[1].generation_info is not None
    assert chunks[1].generation_info["usage_metadata"] == {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
    }
