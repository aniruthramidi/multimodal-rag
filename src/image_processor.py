"""Image captioning.

With OPENAI_API_KEY set: GPT-4V (default gpt-4o-mini) captions each image.
Without a key: an honest placeholder caption built from the image's page,
size and the text surrounding it in the PDF (usually its printed caption),
so image search still works offline without pretending to see the pixels.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path

from .multimodal_parser import ExtractedImage


def _openai_caption(image: ExtractedImage, vision_model: str) -> str:
    from openai import OpenAI

    client = OpenAI()
    b64 = base64.b64encode(Path(image.path).read_bytes()).decode()
    resp = client.chat.completions.create(
        model=vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Describe this figure from a document in detail: type "
                            "(chart/diagram/photo/table screenshot), title, axes or "
                            "components, labels, values and the main takeaway."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            }
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def fallback_caption(image: ExtractedImage) -> str:
    parts = [
        f"Image figure on page {image.page} "
        f"({image.width:.0f}x{image.height:.0f} pt)."
    ]
    if image.surrounding_text:
        parts.append(f"Caption / surrounding text: {image.surrounding_text}")
    else:
        parts.append("No caption text found near this image in the PDF.")
    return " ".join(parts)


def caption_image(image: ExtractedImage, vision_model: str = "gpt-4o-mini") -> str:
    if os.environ.get("OPENAI_API_KEY"):
        try:
            caption = _openai_caption(image, vision_model)
            if caption:
                return caption
        except Exception:
            pass  # fall through to the offline caption
    return fallback_caption(image)
