"""Bound image decoding and remove non-pixel metadata."""

from io import BytesIO
from PIL import Image, ImageOps

MAX_BYTES = 5 * 1024 * 1024


def decode_image(content):
    if not content or len(content) > MAX_BYTES:
        raise ValueError("Input must be at most 5 MiB")
    with Image.open(BytesIO(content), formats=("JPEG", "PNG")) as source:
        if source.width * source.height > 12_000_000 or min(source.size) < 32:
            raise ValueError("Unsupported dimensions")
        if getattr(source, "n_frames", 1) > 1:
            raise ValueError("Expected one frame")
        pixels = ImageOps.exif_transpose(source).convert("RGB")
    w, h = pixels.size
    scale = min(1.0, (500_000 / (w * h)) ** 0.5)
    size = tuple(max(32, int(n * scale) // 32 * 32) for n in (w, h))
    pixels = pixels.resize(size, Image.Resampling.BICUBIC)
    pixels.info.clear()
    return pixels
