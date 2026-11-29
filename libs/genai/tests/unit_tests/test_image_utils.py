"""Tests for the _image_utils module."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest
from langchain_core._security._transport import SSRFBlockedError

from langchain_google_genai._image_utils import ImageBytesLoader, Route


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

    def test_load_bytes_blocks_ssrf_loopback(self) -> None:
        """Test that loopback URLs are blocked before any HTTP request is sent."""
        received_requests: list[str] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                received_requests.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"secret-metadata")

            def log_message(self, format: str, *args: object) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with pytest.raises(SSRFBlockedError):
                self.loader.load_bytes(f"http://127.0.0.1:{port}/secret")
            assert received_requests == []
        finally:
            server.shutdown()
            server.server_close()

    def test_load_bytes_blocks_ssrf_metadata_ip(self) -> None:
        """Test that cloud metadata link-local IP is blocked."""
        with pytest.raises(SSRFBlockedError):
            self.loader.load_bytes("http://169.254.169.254/latest/meta-data/")

    def test_load_bytes_custom_client_and_max_bytes(self) -> None:
        """Test custom http_client injection and max_bytes enforcement."""

        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/ok":
                return httpx.Response(200, content=b"hello")
            if request.url.path == "/too-large-header":
                return httpx.Response(
                    200,
                    headers={"content-length": "100"},
                    content=b"x" * 100,
                )
            if request.url.path == "/too-large-stream":
                return httpx.Response(200, content=b"x" * 20)
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(_handler))
        loader = ImageBytesLoader(http_client=client, max_bytes=10)

        assert loader.load_bytes("https://example.com/ok") == b"hello"

        with pytest.raises(ValueError, match="exceeds maximum allowed size"):
            loader.load_bytes("https://example.com/too-large-header")

        with pytest.raises(ValueError, match="exceeds maximum allowed size"):
            loader.load_bytes("https://example.com/too-large-stream")

        with pytest.raises(httpx.HTTPStatusError):
            loader.load_bytes("https://example.com/missing")
