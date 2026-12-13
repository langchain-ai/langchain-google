"""Route `ChatGoogleGenerativeAI` Interactions calls to in-test fakes."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest

from langchain_google_genai import chat_models

_SCOPED_CLIENT_CONSUMERS = (
    "langchain_google_genai._interactions_response",
    "langchain_google_genai._interactions_stream",
)

# Keyed by `id()` of the sync/async SDK client so bound runnables and copies that
# share the client resolve to the same fake. Cleared after every test.
_FAKES_BY_CLIENT_ID: dict[int, Any] = {}


def _route_scoped_interactions_client(
    model_instance: Any, *, is_async: bool = False, **kwargs: Any
) -> tuple[Any, Any]:
    target_client = model_instance.async_client if is_async else model_instance.client
    fake = _FAKES_BY_CLIENT_ID.get(id(target_client))
    if fake is not None:
        return fake, None
    return chat_models._get_scoped_interactions_client(
        model_instance, is_async=is_async, **kwargs
    )


@pytest.fixture(autouse=True)
def _route_fake_interactions() -> Iterator[None]:
    """Send Interactions calls for registered clients to their fakes."""
    with contextlib.ExitStack() as stack:
        for module in _SCOPED_CLIENT_CONSUMERS:
            stack.enter_context(
                patch(
                    f"{module}._get_scoped_interactions_client",
                    _route_scoped_interactions_client,
                )
            )
        try:
            yield
        finally:
            _FAKES_BY_CLIENT_ID.clear()


def _inject_interactions(
    llm: Any, *, sync_ia: Any = None, async_ia: Any = None
) -> None:
    """Use `sync_ia` / `async_ia` for `llm`'s Interactions calls for the whole test.

    Args:
        llm: Model whose `client` / `async_client` should resolve to the fakes.
        sync_ia: Fake used for sync calls; `None` leaves the sync path unchanged.
        async_ia: Fake used for async calls; `None` leaves the async path unchanged.
    """
    if sync_ia is not None:
        _FAKES_BY_CLIENT_ID[id(llm.client)] = sync_ia
    if async_ia is not None:
        _FAKES_BY_CLIENT_ID[id(llm.async_client)] = async_ia


@contextlib.contextmanager
def _use_fake_interactions(
    llm: Any, *, sync_ia: Any = None, async_ia: Any = None
) -> Iterator[None]:
    """Like `_inject_interactions`, restoring the previous routing on exit.

    Args:
        llm: Model whose `client` / `async_client` should resolve to the fakes.
        sync_ia: Fake used for sync calls; `None` leaves the sync path unchanged.
        async_ia: Fake used for async calls; `None` leaves the async path unchanged.

    Yields:
        Nothing; routing is active inside the block.
    """
    keys = [
        id(client)
        for client, fake in ((llm.client, sync_ia), (llm.async_client, async_ia))
        if fake is not None
    ]
    previous = {key: _FAKES_BY_CLIENT_ID.get(key) for key in keys}
    _inject_interactions(llm, sync_ia=sync_ia, async_ia=async_ia)
    try:
        yield
    finally:
        for key, prior in previous.items():
            if prior is None:
                _FAKES_BY_CLIENT_ID.pop(key, None)
            else:
                _FAKES_BY_CLIENT_ID[key] = prior
