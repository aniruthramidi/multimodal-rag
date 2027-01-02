"""Image captioning.

With OPENAI_API_KEY set: GPT-4V (default gpt-4o-mini) captions each image.
Without a key: an honest placeholder caption built from the image's page,
size and the text surrounding it in the PDF (usually its printed caption),
so image search still works offline without pretending to see the pixels.
"""
from __future__ import annotations

import base64
import hashlib
import json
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


DEFAULT_CACHE = Path("data/extracted/caption_cache.json")


def _cache_key(image: ExtractedImage, vision_model: str) -> str:
    digest = hashlib.sha256()
    digest.update(Path(image.path).read_bytes())
    digest.update(vision_model.encode())
    digest.update(image.surrounding_text.encode())
    if os.environ.get("OPENAI_API_KEY"):
        digest.update(b"openai")
    else:
        # The fallback caption names the page and size, so identical
        # image bytes reused on another page (a repeated logo/figure)
        # must not be served the first page's caption. A vision-model
        # caption depends only on the pixels, so it stays shareable.
        digest.update(
            f"fallback:{image.page}:{image.width}:{image.height}".encode()
        )
    return digest.hexdigest()


def _load_cache(cache_path: Path) -> dict[str, str]:
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def caption_image(
    image: ExtractedImage,
    vision_model: str = "gpt-4o-mini",
    cache_path: str | Path | None = DEFAULT_CACHE,
) -> str:
    """Caption an image, reusing a cached caption for identical inputs.

    The cache key covers the image bytes, vision model, surrounding text and
    whether a real vision model or the offline fallback produced the caption
    (plus page/size for fallback captions, which name them), so stale
    fallback captions are never served after a key is configured.
    """
    key = None
    cache: dict[str, str] = {}
    if cache_path is not None:
        try:
            key = _cache_key(image, vision_model)
            cache = _load_cache(Path(cache_path))
            if key in cache:
                return cache[key]
        except OSError:
            key = None
    caption = ""
    if os.environ.get("OPENAI_API_KEY"):
        try:
            caption = _openai_caption(image, vision_model)
        except Exception:
            caption = ""  # fall through to the offline caption
    if not caption:
        caption = fallback_caption(image)
    if cache_path is not None and key is not None:
        cache[key] = caption
        try:
            path = Path(cache_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        except OSError:
            pass
    return caption
