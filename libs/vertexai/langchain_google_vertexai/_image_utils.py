from __future__ import annotations

import base64
import mimetypes
import os
import re
from enum import Enum
from functools import cached_property
from urllib.parse import urlparse

import httpx
from google.cloud import storage
from google.cloud.aiplatform_v1beta1.types.content import Part as GapicPart
from langchain_core._security._transport import ssrf_safe_client
from vertexai.generative_models import Image, Part

DEFAULT_REQUEST_TIMEOUT = 30.0
DEFAULT_MAX_MEDIA_BYTES = 50 * 1024 * 1024

# TODO: migrate to google-genai since vertexai.generative_models is deprecated


class Route(Enum):
    """Image Loading Route."""

    GOOGLE_CLOUD_STORAGE = 1
    BASE64 = 2
    LOCAL_FILE = 3
    URL = 4


class ImageBytesLoader:
    """Loads image bytes from multiple sources given a string.

    Currently supported:

    - Google cloud storage URI
    - B64 Encoded image string
    - Local file path
    - URL
    """

    def __init__(
        self,
        project: str | None = None,
        *,
        http_client: httpx.Client | None = None,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        max_bytes: int | None = DEFAULT_MAX_MEDIA_BYTES,
    ) -> None:
        """Constructor.

        Args:
            project: Google Cloud project id.
            http_client: Optional custom `httpx.Client` for remote URL fetches.
                When omitted, an SSRF-safe client from `langchain_core` is
                created per request.
            timeout: Request timeout in seconds when creating the default
                SSRF-safe client.
            max_bytes: Maximum response size in bytes. Set to `None` to
                disable the size limit.
        """
        self._project = project
        self._http_client = http_client
        self._timeout = timeout
        self._max_bytes = max_bytes

    @cached_property
    def _storage_client(self):
        return storage.Client(project=self._project)

    def load_bytes(self, image_string: str) -> bytes:
        """Routes to the correct loader based on the `image_string`.

        Args:
            image_string: Can be either:

                - Google cloud storage URI
                - B64 Encoded image string
                - URL

        Returns:
            Image bytes.
        """
        route = self._route(image_string)

        if route == Route.GOOGLE_CLOUD_STORAGE:
            blob = self._blob_from_gcs(image_string)
            return blob.download_as_bytes()

        if route == Route.BASE64:
            return self._bytes_from_b64(image_string)

        if route == Route.URL:
            return self._bytes_from_url(image_string)

        if route == Route.LOCAL_FILE:
            msg = (
                "Support for loading local files has been removed for security "
                "reasons. Please pass in images as one of: "
                "Google Cloud Storage URI, b64 encoded image string (data:image/...), "
                "or valid image url. "
            )
            raise ValueError(msg)

        msg = (  # type: ignore[unreachable, unused-ignore]
            "Image string must be one of: Google Cloud Storage URI, "
            "b64 encoded image string (data:image/...), valid image url. "
            f"Instead got '{image_string}'."
        )
        raise ValueError(msg)

    def load_part(self, image_string: str) -> Part:
        """Gets `Part` for loading from Gemini.

        Args:
            image_string: Can be either:

                - Google cloud storage URI
                - B64 Encoded image string
                - Local file path
                - URL
        """
        route = self._route(image_string)

        if route == Route.GOOGLE_CLOUD_STORAGE:
            blob = self._blob_from_gcs(image_string)
            return Part.from_uri(uri=image_string, mime_type=blob.content_type)

        if route == Route.BASE64:
            bytes_ = self._bytes_from_b64(image_string)

        if route == Route.URL:
            mime_type, _ = mimetypes.guess_type(image_string)
            if not mime_type:
                mime_type = "application/octet-stream"
            return Part.from_uri(uri=image_string, mime_type=mime_type)

        if route == Route.LOCAL_FILE:
            msg = (
                "Support for loading local files has been removed for security "
                "reasons. Please pass in images as one of: "
                "Google Cloud Storage URI, b64 encoded image string (data:image/...), "
                "or valid image url. "
            )
            raise ValueError(msg)

        mime_type = self._has_known_mimetype(image_string)
        if mime_type:
            return Part.from_data(bytes_, mime_type=mime_type)

        return Part.from_image(Image.from_bytes(bytes_))

    def load_gapic_part(self, image_string: str) -> GapicPart:
        part = self.load_part(image_string)
        return part._raw_part

    def _route(self, image_string: str) -> Route:
        if image_string.startswith("gs://"):
            return Route.GOOGLE_CLOUD_STORAGE

        if image_string.startswith("data:"):
            return Route.BASE64

        if self._is_url(image_string):
            return Route.URL

        if os.path.exists(image_string):
            return Route.LOCAL_FILE

        msg = (
            "Image string must be one of: Google Cloud Storage URI, "
            "b64 encoded image string (data:image/...), or valid image url. "
            f"Instead got '{image_string}'."
        )
        raise ValueError(msg)

    def _bytes_from_b64(self, base64_image: str) -> bytes:
        """Gets image bytes from a base64 encoded string.

        Args:
            base64_image: Encoded image in b64 format.

        Returns:
            Image `bytes`
        """
        pattern = r"data:\w+/\w{2,4};base64,(.*)"
        match = re.search(pattern, base64_image)

        if match is not None:
            encoded_string = match.group(1)
            return base64.b64decode(encoded_string)

        msg = f"Error in b64 encoded image. Must follow pattern: {pattern}"
        raise ValueError(msg)

    def _bytes_from_url(self, url: str) -> bytes:
        """Gets image `bytes` from a public URL.

        Args:
            url: Valid URL.

        Raises:
            SSRFBlockedError: If the URL or any redirect target resolves to a
                blocked network address.
            httpx.HTTPStatusError: If the request returns an error status.
            ValueError: If the response exceeds `max_bytes`.

        Returns:
            Image bytes
        """
        if self._http_client is not None:
            return self._fetch_bytes(self._http_client, url)

        with ssrf_safe_client(timeout=self._timeout) as client:
            return self._fetch_bytes(client, url)

    def _fetch_bytes(self, client: httpx.Client, url: str) -> bytes:
        """Stream response bytes from `url` while enforcing `max_bytes`."""
        with client.stream("GET", url) as response:
            response.raise_for_status()
            if self._max_bytes is not None:
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        declared_size = int(content_length)
                    except ValueError:
                        declared_size = None
                    if declared_size is not None and declared_size > self._max_bytes:
                        msg = (
                            f"Remote media response size ({declared_size} bytes) "
                            f"exceeds maximum allowed size of {self._max_bytes} bytes."
                        )
                        raise ValueError(msg)

            chunks = bytearray()
            for chunk in response.iter_bytes():
                chunks.extend(chunk)
                if self._max_bytes is not None and len(chunks) > self._max_bytes:
                    msg = (
                        f"Remote media response exceeds maximum allowed size of "
                        f"{self._max_bytes} bytes."
                    )
                    raise ValueError(msg)
            return bytes(chunks)

    def _blob_from_gcs(self, gcs_uri: str) -> storage.Blob:
        """Gets image `Blob` from a Google Cloud Storage URI.

        Args:
            gcs_uri: Valid GCS URI.

        Raises:
            ValueError: If there are more than one `Blob` matching the URI.
        """
        gcs_client = self._storage_client
        blob = storage.Blob.from_uri(gcs_uri, gcs_client)
        blob.reload(client=gcs_client)
        return blob

    def _is_url(self, url_string: str) -> bool:
        """Checks if a URL is valid.

        Args:
            url_string: URL to check.

        Returns:
            Whether the URL is valid.
        """
        try:
            result = urlparse(url_string)
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    def _has_known_mimetype(self, image_url: str) -> str | None:
        """Checks weather the image needs other MIME type.

        Currently only identifies PDFs, otherwise it will return `None` and it will be
        treated as an image.
        """
        # For local files or urls
        if image_url.endswith(".pdf"):
            return "application/pdf"

        # for b64 encoded data
        if image_url.startswith("data:application/pdf;base64"):
            return "application/pdf"

        return None


def image_bytes_to_b64_string(
    image_bytes: bytes, encoding: str = "ascii", image_format: str = "png"
) -> str:
    """Encodes image `bytes` into a b64 encoded string.

    Args:
        image_bytes: `bytes` of the image.
        encoding: Type of encoding in the string.
        image_format: Format of the image.

    Returns:
        B64 image encoded string.
    """
    image_type = "application" if image_format == "pdf" else "image"
    encoded_bytes = base64.b64encode(image_bytes).decode(encoding)
    return f"data:{image_type}/{image_format};base64,{encoded_bytes}"


def create_text_content_part(message_str: str) -> dict:
    """Create a dictionary that can be part of a message content list.

    Args:
        message_str: Message as an string.

    Returns:
        Dictionary that can be part of a message content list.
    """
    return {"type": "text", "text": message_str}


def create_image_content_part(image_str: str) -> dict:
    """Create a dictionary that can be part of a message content list.

    Args:
        image_str: Can be either:

            - b64 encoded image data
            - GCS uri
            - Url
            - Path to an image.

    Returns:
        Dictionary that can be part of a message content list.
    """
    return {"type": "image_url", "image_url": {"url": image_str}}


def get_image_str_from_content_part(content_part: str | dict) -> str | None:
    """Parses an image string from a dictionary with the correct format.

    Args:
        content_part: String or dictionary.

    Returns:
        Image string if the dictionary has the correct format otherwise `None`.
    """
    if isinstance(content_part, str):
        return None

    if content_part.get("type") != "image_url":
        return None

    image_str = content_part.get("image_url", {}).get("url")

    if isinstance(image_str, str):
        return image_str
    return None


def get_text_str_from_content_part(content_part: str | dict) -> str | None:
    """Parses an string from a dictionary or string with the correct format.

    Args:
        content_part:  String or dictionary.

    Returns:
        String if the dictionary has the correct format or the input is an string,
            otherwise `None`.
    """
    if isinstance(content_part, str):
        return content_part

    if content_part.get("type") != "text":
        return None

    text = content_part.get("text")

    if isinstance(text, str):
        return text
    return None
