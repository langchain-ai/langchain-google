"""Tests for the _image_utils module."""

import base64
from unittest.mock import Mock, call, patch

import pytest
from langchain_core._security._exceptions import SSRFBlockedError

from langchain_google_genai._image_utils import ImageBytesLoader, Route


def test_load_bytes_returns_remote_media() -> None:
    with patch("langchain_google_genai._image_utils.ssrf_safe_client") as factory:
        client = factory.return_value.__enter__.return_value
        redirect = Mock()
        response = Mock()
        client.send.side_effect = [redirect, response]
        response.next_request = None
        response.headers = {}
        response.iter_raw.return_value = [b"image ", b"bytes"]
        assert ImageBytesLoader().load_bytes("https://example.com/image.png") == (
            b"image bytes"
        )

    factory.assert_called_once_with(follow_redirects=False, timeout=5.0)
    assert client.send.call_args_list == [
        call(client.build_request.return_value, stream=True),
        call(redirect.next_request, stream=True),
    ]
    redirect.iter_raw.assert_not_called()
    redirect.close.assert_called_once()
    response.raise_for_status.assert_called_once()
    response.close.assert_called_once()


def test_load_bytes_stops_at_media_limit() -> None:
    with (
        patch("langchain_google_genai._image_utils._MAX_REMOTE_MEDIA_BYTES", 4),
        patch("langchain_google_genai._image_utils.ssrf_safe_client") as factory,
        pytest.raises(ValueError, match="4-byte limit"),
    ):
        response = factory.return_value.__enter__.return_value.send.return_value
        response.next_request = None
        response.headers = {}
        chunks = iter([b"ab", b"cde", b"unread"])
        response.iter_raw.return_value = chunks
        ImageBytesLoader().load_bytes("https://example.com/image.png")

    assert next(chunks) == b"unread"
    response.close.assert_called_once()


def test_load_bytes_enforces_destination_policy() -> None:
    with (
        patch(
            "langchain_core._security._transport.validate_url_sync",
            side_effect=SSRFBlockedError("destination rejected by test policy"),
        ) as validate,
        pytest.raises(SSRFBlockedError, match="destination rejected by test policy"),
    ):
        ImageBytesLoader().load_bytes("https://example.com/image.png")

    validate.assert_called_once()


class TestImageBytesLoader:
    """Tests for ImageBytesLoader class."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        self.loader = ImageBytesLoader()

    def test_route_gcs_uri(self) -> None:
        """Test that GCS URIs are routed correctly."""
        assert self.loader._route("gs://bucket/blob") == Route.GCS_URI
        assert self.loader._route("gs://my-bucket/path/to/image.png") == Route.GCS_URI
        gcs_uri_with_spaces = "gs://bucket/path/with spaces/file.jpg"
        assert self.loader._route(gcs_uri_with_spaces) == Route.GCS_URI

    def test_route_http_url(self) -> None:
        """Test that HTTP URLs are routed correctly."""
        assert self.loader._route("https://example.com/image.png") == Route.URL
        assert self.loader._route("http://example.com/image.png") == Route.URL

    def test_route_base64(self) -> None:
        """Test that base64 data URIs are routed correctly."""
        assert self.loader._route("data:image/png;base64,abc123") == Route.BASE64
        assert self.loader._route("data:application/pdf;base64,xyz") == Route.BASE64

    def test_load_part_gcs_uri(self) -> None:
        """Test that load_part returns Part with file_data for GCS URIs."""
        part = self.loader.load_part("gs://bucket/image.png")

        assert part.file_data is not None
        assert part.file_data.file_uri == "gs://bucket/image.png"
        assert part.file_data.mime_type == "image/png"
        assert part.inline_data is None

    def test_load_part_gcs_uri_with_jpeg(self) -> None:
        """Test MIME type detection for JPEG files."""
        part = self.loader.load_part("gs://bucket/photo.jpg")

        assert part.file_data is not None
        assert part.file_data.file_uri == "gs://bucket/photo.jpg"
        assert part.file_data.mime_type == "image/jpeg"

    def test_load_part_gcs_uri_with_pdf(self) -> None:
        """Test MIME type detection for PDF files."""
        part = self.loader.load_part("gs://bucket/document.pdf")

        assert part.file_data is not None
        assert part.file_data.file_uri == "gs://bucket/document.pdf"
        assert part.file_data.mime_type == "application/pdf"

    def test_load_part_gcs_uri_unknown_mime_type(self) -> None:
        """Test that unknown MIME types result in None."""
        part = self.loader.load_part("gs://bucket/file")

        assert part.file_data is not None
        assert part.file_data.file_uri == "gs://bucket/file"
        assert part.file_data.mime_type is None

    def test_load_bytes_gcs_uri_raises_error(self) -> None:
        """Test that load_bytes raises an error for GCS URIs."""
        with pytest.raises(ValueError) as exc_info:
            self.loader.load_bytes("gs://bucket/image.png")

        assert "Cannot load raw bytes from GCS URIs" in str(exc_info.value)
        assert "load_part()" in str(exc_info.value)

    def test_load_part_base64(self) -> None:
        """Test that load_part handles base64 data URIs."""
        # A minimal valid base64 PNG (1x1 transparent pixel)
        base64_png = (
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAf"
            "FcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        )
        part = self.loader.load_part(base64_png)

        assert part.inline_data is not None
        assert part.inline_data.mime_type == "image/png"
        assert part.file_data is None

    @pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
    def test_load_bytes_multiline_base64(self, newline: str) -> None:
        """Test that load_bytes decodes MIME-wrapped multiline base64 data URIs."""
        payload = b"0123456789abcdef" * 8  # 128 bytes (> 57-byte first line)
        encoded = base64.encodebytes(payload).decode().replace("\n", newline)
        data_uri = f"data:application/pdf;base64,{encoded}"

        assert self.loader.load_bytes(data_uri) == payload

    @pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
    def test_load_part_multiline_base64(self, newline: str) -> None:
        """Test that load_part preserves full bytes for multiline base64 data URIs."""
        payload = b"%PDF-1.4\n" + b"0123456789abcdef" * 8  # > 57-byte first line
        encoded = base64.encodebytes(payload).decode().replace("\n", newline)
        data_uri = f"data:application/pdf;base64,{encoded}"

        part = self.loader.load_part(data_uri)

        assert part.inline_data is not None
        assert part.inline_data.mime_type == "application/pdf"
        assert part.inline_data.data == payload
        assert part.file_data is None
