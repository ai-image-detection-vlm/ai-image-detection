"""Canonical preprocessing applied to every image before any model sees it.

Why this exists: real and fake images in detection datasets often differ in
things unrelated to how they were generated, such as file format (real JPEG
photos vs. PNG generations), resolution, aspect ratio, EXIF rotation and
compression level. A model can reach high accuracy by learning those traces
(a "shortcut") instead of generation artifacts. Sending every image, real
or fake, from every dataset, through the same pipeline removes them and
keeps results comparable across datasets and students.

Pipeline (order matters):
    1. apply EXIF orientation      -> camera photos stand upright like generated ones
    2. convert to 8-bit RGB        -> drops alpha / palette / grayscale differences
    3. resize shorter side to SIZE -> removes resolution differences, keeps aspect ratio
    4. center crop SIZE x SIZE     -> removes aspect-ratio differences
    5. JPEG re-encode at QUALITY   -> every image ends with the same compression

Step 5 runs last so the final compression is identical for all images; an
earlier step would be undone by the resize.

Model-specific normalization (ImageNet or CLIP mean/std, the 384 px input of
BLIP) is NOT done here. It belongs to each model's own transform, applied to
the canonical image this module returns.
"""

import io
from dataclasses import dataclass

from PIL import Image, ImageOps


@dataclass(frozen=True)
class PreprocessConfig:
    size: int = 224
    jpeg_quality: int = 95


DEFAULT_CONFIG = PreprocessConfig()


def _resize_shorter_side(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    scale = size / min(w, h)
    new_size = (max(size, round(w * scale)), max(size, round(h * scale)))
    # Pillow's BICUBIC resize is antialiased, so large photos are downscaled without aliasing.
    return img.resize(new_size, Image.Resampling.BICUBIC)


def _center_crop(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def preprocess_to_jpeg_bytes(img: Image.Image, config: PreprocessConfig = DEFAULT_CONFIG) -> bytes:
    """Run the canonical pipeline and return the final JPEG file contents.

    Use this when saving preprocessed images to disk: writing these bytes
    directly avoids a second JPEG compression.
    """
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    img = _resize_shorter_side(img, config.size)
    img = _center_crop(img, config.size)

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=config.jpeg_quality, subsampling="4:2:0")
    return buffer.getvalue()


def preprocess(img: Image.Image, config: PreprocessConfig = DEFAULT_CONFIG) -> Image.Image:
    """Return the canonical RGB image (SIZE x SIZE, already JPEG re-encoded).

    Not idempotent: preprocessing an already preprocessed image compresses it
    a second time. Images saved with preprocess_to_jpeg_bytes must be loaded
    without calling this again (see apply_preprocess in data.py).
    """
    out = Image.open(io.BytesIO(preprocess_to_jpeg_bytes(img, config)))
    out.load()
    return out
