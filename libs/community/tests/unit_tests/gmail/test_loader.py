"""Unit tests for the Gmail chat loader."""

import base64
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

from langchain_google_community.gmail.loader import _extract_email_content


def _encode(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii")


def test_extract_email_content_single_part_without_parts() -> None:
    """Single-part plain-text messages have no top-level `parts` field."""
    msg: dict[str, Any] = {
        "payload": {
            "mimeType": "text/plain",
            "headers": [{"name": "From", "value": "sender@example.invalid"}],
            "body": {"data": _encode("Hello")},
        }
    }

    result = _extract_email_content(msg)

    assert isinstance(result, HumanMessage)
    assert result.content == "Hello"
    assert result.additional_kwargs == {"sender": "sender@example.invalid"}


def test_extract_email_content_single_part_with_empty_parts() -> None:
    """Single-part plain-text messages may carry an explicit empty `parts` list."""
    msg: dict[str, Any] = {
        "payload": {
            "mimeType": "text/plain",
            "headers": [{"name": "From", "value": "sender@example.invalid"}],
            "body": {
                "data": _encode(
                    "Thanks!\r\n"
                    "On Mon, Dec 21, 2026 at 10:00 AM Alice "
                    "<alice@example.invalid> wrote:\r\nEarlier message"
                )
            },
            "parts": [],
        }
    }

    result = _extract_email_content(msg)

    assert result.content == "Thanks!"
    assert result.additional_kwargs == {"sender": "sender@example.invalid"}


def test_extract_email_content_multipart_unchanged() -> None:
    """Multipart payloads keep reading the plain-text part."""
    msg: dict[str, Any] = {
        "payload": {
            "mimeType": "multipart/alternative",
            "headers": [{"name": "From", "value": "sender@example.invalid"}],
            "parts": [
                {
                    "mimeType": "text/plain",
                    "body": {"data": _encode("Multipart hello")},
                },
                {
                    "mimeType": "text/html",
                    "body": {"data": _encode("<p>Multipart hello</p>")},
                },
            ],
        }
    }

    result = _extract_email_content(msg)

    assert result.content == "Multipart hello"
    assert result.additional_kwargs == {"sender": "sender@example.invalid"}


def test_extract_email_content_rejects_missing_sender() -> None:
    """A payload without a From header is still invalid."""
    msg: dict[str, Any] = {
        "payload": {
            "mimeType": "text/plain",
            "headers": [],
            "body": {"data": _encode("Hello")},
        }
    }

    with pytest.raises(ValueError):
        _extract_email_content(msg)
