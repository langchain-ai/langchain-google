"""Resolve whether a model should reach Vertex AI through the LangSmith gateway."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from langchain_core.utils._gateway import (
    _resolve_gateway_base_url,
    _resolve_gateway_config,
    _same_origin,
    _with_gateway_headers,
)

_GATEWAY_PROVIDER_PATH = "vertex"
_GATEWAY_API_KEY_ENV = "GOOGLE_API_KEY"


class _GatewayRoute(NamedTuple):
    """Where and how to reach the LangSmith gateway."""

    base_url: str
    api_key: str


def _resolve_langsmith_gateway(values: Mapping[str, Any]) -> _GatewayRoute | None:
    """Return the gateway route for a model's raw input, or None to use Google auth.

    Explicit `credentials` keep Google auth. Otherwise the shared LangSmith gateway
    precedence applies: an explicit `base_url`/`api_endpoint` wins over
    `LANGSMITH_GATEWAY`, and the gateway key is only sent to the gateway's origin.

    Args:
        values: The raw input passed to the model.

    Returns:
        The gateway base URL and API key, or None when the gateway is not used.

    Raises:
        ValueError: If the gateway is enabled but no API key can be resolved.
    """
    if values.get("credentials") is not None:
        return None
    gateway_url = _resolve_gateway_base_url(_GATEWAY_PROVIDER_PATH)
    if gateway_url is None:
        return None
    config = _resolve_gateway_config(
        base_url=values.get("api_endpoint") or values.get("base_url"),
        api_key=None,
        provider_path=_GATEWAY_PROVIDER_PATH,
        api_key_env=_GATEWAY_API_KEY_ENV,
    )
    if config.base_url is None:
        return None
    if config.api_key is None:
        if config.base_url_from_gateway:
            msg = (
                "LANGSMITH_GATEWAY is set but no gateway API key was found. Set "
                "LANGSMITH_GATEWAY_API_KEY, LANGSMITH_API_KEY, or "
                f"{_GATEWAY_API_KEY_ENV}."
            )
            raise ValueError(msg)
        return None
    if not config.base_url_from_gateway and not _same_origin(
        gateway_url, config.base_url
    ):
        return None
    if values.get("client") is not None or values.get("async_client") is not None:
        msg = (
            "The LangSmith gateway cannot be used with a custom client or async_client."
        )
        raise ValueError(msg)
    return _GatewayRoute(config.base_url, config.api_key.get_secret_value())


def _merge_gateway_metadata(
    metadata: Sequence[tuple[str, str]], gateway_headers: Mapping[str, str]
) -> Sequence[tuple[str, str]]:
    """Apply gateway headers to request metadata; gateway headers win."""
    if not gateway_headers:
        return metadata
    merged = _with_gateway_headers(dict(metadata), gateway_headers) or {}
    return tuple(merged.items())
