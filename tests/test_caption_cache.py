import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.pop("OPENAI_API_KEY", None)

from src.image_processor import caption_image
from src.multimodal_parser import ExtractedImage


def test_caption_is_cached_and_reused(tmp_path):
    img = tmp_path / "fig.png"
    img.write_bytes(b"fake-png-bytes")
    cache = tmp_path / "cache.json"
    image = ExtractedImage(str(img), page=1, width=100, height=80,
                           surrounding_text="Figure 1: gateway")
    first = caption_image(image, cache_path=cache)
    assert "gateway" in first
    data = json.loads(cache.read_text())
    assert len(data) == 1
    # A cached value is served without recomputing the caption.
    key = next(iter(data))
    data[key] = "cached sentinel caption"
    cache.write_text(json.dumps(data))
    assert caption_image(image, cache_path=cache) == "cached sentinel caption"


def test_corrupt_cache_is_ignored(tmp_path):
    img = tmp_path / "fig.png"
    img.write_bytes(b"fake-png-bytes")
    cache = tmp_path / "cache.json"
    cache.write_text("not json")
    image = ExtractedImage(str(img), page=2, width=50, height=50)
    assert "page 2" in caption_image(image, cache_path=cache)
