"""Test `GoogleGenAIClassifier`."""

import base64
import io
import wave
from typing import Any

import pytest
from langchain_core.decisions import Choice, ClassifierResponse, Noul, Score
from langchain_core.messages import AIMessage, HumanMessage

from langchain_google_genai.classifier import GoogleGenAIClassifier

_MODELS = ("gemini-decision-1", "gemini-decision-2")


@pytest.fixture(params=_MODELS)
def model(request: pytest.FixtureRequest) -> str:
    return request.param


_QUESTIONS: dict[str, Noul | Choice | Score] = {
    "damaged": Noul(
        instructions="Did the item arrive damaged?",
        criteria={"true": "The item is broken, cracked, or dented."},
    ),
    "department": Choice(
        instructions="Which team should handle this request?",
        criteria={
            "billing": "Payment or refund questions.",
            "shipping": "Delivery problems or damaged items.",
            "other": None,
        },
    ),
    "frustration": Score(
        instructions="How frustrated does the customer appear?",
        criteria=["Calm.", "Concerned but civil.", "Very angry."],
    ),
}


def test_invoke(model: str) -> None:
    classifier = GoogleGenAIClassifier(model=model)

    response = classifier.invoke(
        {
            "state": "The blue mug I ordered arrived cracked. Fix this today!",
            "questions": _QUESTIONS,
        }
    )

    assert response.model == model
    assert response.nouls["damaged"].noul > 0.5
    assert response.choices["department"].choice == "shipping"
    assert set(response.choices["department"].probabilities) == {
        "billing",
        "shipping",
        "other",
    }
    assert set(response.scores["frustration"].legend) == {0, 1, 2}
    assert response.usage is not None
    assert response.usage["input_tokens"]
    assert response.usage["output_tokens"] is not None


async def test_ainvoke_with_conversation(model: str) -> None:
    classifier = GoogleGenAIClassifier(model=model)

    response = await classifier.ainvoke(
        {
            "state": {
                "conversation": [
                    HumanMessage("Where is my order?"),
                    AIMessage("It was delivered yesterday."),
                    HumanMessage("It arrived smashed to pieces."),
                ]
            },
            "questions": {"damaged": _QUESTIONS["damaged"]},
        }
    )

    assert response.nouls["damaged"].noul > 0.5


def test_invoke_with_image(model: str) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    buffer = io.BytesIO()
    pil_image.new("RGB", (64, 64), (255, 0, 0)).save(buffer, format="PNG")
    image_data = base64.b64encode(buffer.getvalue()).decode()
    classifier = GoogleGenAIClassifier(model=model)

    response = classifier.invoke(
        {
            "state": {
                "caption": "Product photo",
                "photo": {
                    "type": "image",
                    "base64": image_data,
                    "mime_type": "image/png",
                },
            },
            "questions": {
                "red": Noul(instructions="Is the photo a solid red image?"),
            },
        }
    )

    assert response.nouls["red"].noul > 0.5


def _red_media(file_format: str, pages: int = 1) -> str:
    pil_image = pytest.importorskip("PIL.Image")
    images = [pil_image.new("RGB", (1024, 1024), (255, 0, 0)) for _ in range(pages)]
    buffer = io.BytesIO()
    images[0].save(
        buffer, format=file_format, save_all=pages > 1, append_images=images[1:]
    )
    return base64.b64encode(buffer.getvalue()).decode()


def _invoke_red(model: str, block: dict[str, Any]) -> ClassifierResponse:
    classifier = GoogleGenAIClassifier(model=model)
    return classifier.invoke(
        {
            "state": {"media": block},
            "questions": {"red": Noul(instructions="Is the media solid red?")},
        }
    )


@pytest.mark.parametrize(
    ("block_type", "file_format", "mime_type"),
    [("image", "PNG", "image/png"), ("file", "PDF", "application/pdf")],
)
def test_invoke_with_resolution(
    model: str, block_type: str, file_format: str, mime_type: str
) -> None:
    block = {
        "type": block_type,
        "base64": _red_media(file_format),
        "mime_type": mime_type,
    }

    low = _invoke_red(model, {**block, "resolution": "low"})
    high = _invoke_red(model, {**block, "resolution": "high"})

    assert low.nouls["red"].noul > 0.5
    assert low.usage is not None
    assert high.usage is not None
    assert low.usage["input_tokens"] < high.usage["input_tokens"]


def test_invoke_with_document_processing(model: str) -> None:
    block = {
        "type": "file",
        "base64": _red_media("PDF", pages=2),
        "mime_type": "application/pdf",
        "resolution": "low",
    }

    def through_page(end_page: int) -> dict[str, Any]:
        return {
            "type": "static",
            "page_options": {"start_page": 1, "end_page": end_page},
        }

    first_page = _invoke_red(model, {**block, "processing": through_page(1)})
    both_pages = _invoke_red(model, {**block, "processing": through_page(2)})

    assert first_page.nouls["red"].noul > 0.5
    assert first_page.usage is not None
    assert both_pages.usage is not None
    assert first_page.usage["input_tokens"] < both_pages.usage["input_tokens"]


def test_invoke_with_chat_model_resolution(model: str) -> None:
    block = {"type": "image", "base64": _red_media("PNG"), "mime_type": "image/png"}

    low = _invoke_red(model, {**block, "media_resolution": "MEDIA_RESOLUTION_LOW"})
    high = _invoke_red(model, {**block, "resolution": "high"})

    assert low.usage is not None
    assert high.usage is not None
    assert low.usage["input_tokens"] < high.usage["input_tokens"]


def test_invoke_with_audio_resolution(model: str) -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16_000)
        audio.writeframes(b"\x00\x00" * 16_000)
    block = {
        "type": "audio",
        "base64": base64.b64encode(buffer.getvalue()).decode(),
        "mime_type": "audio/wav",
        "resolution": "low",
    }

    response = _invoke_red(model, block)

    assert response.usage is not None
    assert response.usage["input_tokens"]
