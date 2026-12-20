"""Core image validation, mask manipulation, effect rendering, and PNG export logic."""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_MB = 15
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_FORMATS = frozenset({"JPEG", "PNG"})
ALLOWED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})

EFFECT_COLOR_POP = "Keep in colour"
EFFECT_WHITE_BG = "White background"
EFFECT_TRANSPARENT_BG = "Transparent background"
EFFECTS = (EFFECT_COLOR_POP, EFFECT_WHITE_BG, EFFECT_TRANSPARENT_BG)

DEFAULT_MASK_THRESHOLD = 0.5


class InvalidImageError(ValueError):
    """Raised when an uploaded image fails validation or cannot be decoded safely."""


def _read_upload_bytes(uploaded_file: bytes | bytearray | BinaryIO | Any) -> tuple[bytes, str | None]:
    """Extract raw bytes and an optional filename from a file-like upload or bytes object."""
    if uploaded_file is None:
        raise InvalidImageError("No image file was provided.")

    filename = getattr(uploaded_file, "name", None)
    if filename is not None and not isinstance(filename, str):
        filename = str(filename)

    if isinstance(uploaded_file, (bytes, bytearray)):
        return bytes(uploaded_file), filename

    getvalue = getattr(uploaded_file, "getvalue", None)
    if callable(getvalue):
        data = getvalue()
        if not isinstance(data, (bytes, bytearray)):
            raise InvalidImageError("Uploaded file did not return byte content.")
        return bytes(data), filename

    read = getattr(uploaded_file, "read", None)
    if callable(read):
        seek = getattr(uploaded_file, "seek", None)
        if callable(seek):
            try:
                seek(0)
            except (OSError, ValueError):
                pass
        data = read()
        if not isinstance(data, (bytes, bytearray)):
            raise InvalidImageError("Uploaded file did not return byte content.")
        return bytes(data), filename

    raise InvalidImageError("Unsupported upload object.")


def load_uploaded_image(
    uploaded_file: bytes | bytearray | BinaryIO | Any,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> tuple[Image.Image, bytes]:
    """Validate an uploaded JPEG/PNG image and return an EXIF-oriented RGB image and its bytes."""
    data, filename = _read_upload_bytes(uploaded_file)

    if not data:
        raise InvalidImageError("The uploaded file is empty.")

    if len(data) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise InvalidImageError(f"Image exceeds the maximum upload size of {limit_mb:g} MB.")

    if filename:
        extension = Path(filename).suffix.lower()
        if extension and extension not in ALLOWED_EXTENSIONS:
            raise InvalidImageError(
                f"Unsupported file extension '{extension}'. Upload a JPEG or PNG image."
            )

    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = (image.format or "").upper()
            if image_format not in ALLOWED_FORMATS:
                raise InvalidImageError(
                    "Unsupported image format. Please upload a valid JPEG or PNG image."
                )

            width, height = image.size
            if width <= 0 or height <= 0:
                raise InvalidImageError("Image dimensions must be positive.")

            if width * height > max_pixels:
                limit_mp = max_pixels / 1_000_000
                raise InvalidImageError(
                    f"Image resolution exceeds the maximum limit of {limit_mp:g} megapixels."
                )

            image.load()
            oriented = ImageOps.exif_transpose(image)
            if oriented.width * oriented.height > max_pixels:
                limit_mp = max_pixels / 1_000_000
                raise InvalidImageError(
                    f"Image resolution exceeds the maximum limit of {limit_mp:g} megapixels."
                )
            rgb_image = oriented.convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Could not decode image: {exc}") from exc

    return rgb_image, data


def compute_image_key(data: bytes) -> str:
    """Return a stable SHA-256 hex digest for raw image bytes."""
    return hashlib.sha256(data).hexdigest()


def extract_class_names(summary_items: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return sorted unique class names present in detection summary items."""
    names = {
        str(item["name"]).strip()
        for item in summary_items
        if isinstance(item, Mapping) and item.get("name")
    }
    return sorted(names)


def count_class_instances(summary_items: Sequence[Mapping[str, Any]], class_name: str) -> int:
    """Count how many detection summary items match the selected class name."""
    return sum(
        1
        for item in summary_items
        if isinstance(item, Mapping) and item.get("name") == class_name
    )


def _to_numpy_2d(mask: Any) -> np.ndarray:
    """Convert a 2D mask array or tensor-like object to a NumPy array."""
    if hasattr(mask, "detach") and callable(mask.detach):
        mask = mask.detach()
    if hasattr(mask, "cpu") and callable(mask.cpu):
        mask = mask.cpu()
    if hasattr(mask, "numpy") and callable(mask.numpy):
        array = mask.numpy()
    else:
        array = np.asarray(mask)

    if array.ndim != 2:
        raise ValueError(f"Expected a 2D mask array, got shape {array.shape}.")
    return array


def combine_class_mask(
    image_shape: tuple[int, int],
    summary_items: Sequence[Mapping[str, Any]],
    masks_data: Sequence[Any] | np.ndarray | None,
    class_name: str,
    threshold: float = DEFAULT_MASK_THRESHOLD,
) -> np.ndarray:
    """Combine all instance masks matching ``class_name`` into a single boolean (H, W) mask."""
    if len(image_shape) != 2:
        raise ValueError(f"Expected image_shape of length 2 (height, width), got {image_shape}.")

    height, width = int(image_shape[0]), int(image_shape[1])
    if height < 0 or width < 0:
        raise ValueError(f"Image dimensions must be non-negative, got {image_shape}.")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Mask threshold must be between 0.0 and 1.0, got {threshold}.")

    combined = np.zeros((height, width), dtype=bool)
    if masks_data is None or not summary_items or height == 0 or width == 0:
        return combined

    num_masks = len(masks_data)
    for index, item in enumerate(summary_items):
        if index >= num_masks:
            break
        if not isinstance(item, Mapping) or item.get("name") != class_name:
            continue

        raw_mask = _to_numpy_2d(masks_data[index])
        if raw_mask.dtype == np.bool_:
            mask_bool = raw_mask
        else:
            mask_bool = raw_mask > threshold

        if mask_bool.shape != (height, width):
            if mask_bool.size == 0:
                continue
            resized = Image.fromarray(mask_bool.astype(np.uint8) * 255).resize(
                (width, height),
                resample=Image.Resampling.NEAREST,
            )
            mask_bool = np.asarray(resized) > 127

        combined |= mask_bool

    return combined


def extract_mask_from_result(
    result: Any,
    class_name: str,
    threshold: float = DEFAULT_MASK_THRESHOLD,
) -> np.ndarray:
    """Adapter that extracts a combined class mask from a YOLO segmentation result object."""
    masks = getattr(result, "masks", None)
    masks_data = getattr(masks, "data", None) if masks is not None else None
    summary_items = result.summary() if callable(getattr(result, "summary", None)) else []
    return combine_class_mask(result.orig_shape, summary_items, masks_data, class_name, threshold)


def calculate_coverage(mask: np.ndarray) -> float:
    """Return the percentage of True pixels in a 2D boolean mask (0.0 to 100.0)."""
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D mask array, got shape {array.shape}.")
    if array.size == 0:
        return 0.0
    return float(array.astype(bool).mean() * 100.0)


def _to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert a PIL image or NumPy array into a contiguous uint8 RGB (H, W, 3) array."""
    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        rgb = np.asarray(image)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected an RGB image array with shape (H, W, 3), got {rgb.shape}.")
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def apply_effect(
    image: Image.Image | np.ndarray,
    mask: np.ndarray,
    effect: str,
) -> Image.Image:
    """Render the selected segmentation effect and return a PIL image."""
    if effect not in EFFECTS:
        raise ValueError(f"Unsupported effect {effect!r}. Choose one of: {', '.join(EFFECTS)}.")

    rgb = _to_rgb_array(image)
    mask_array = np.asarray(mask)
    if mask_array.ndim != 2 or mask_array.shape != rgb.shape[:2]:
        raise ValueError(
            f"Mask shape {mask_array.shape} does not match image shape {rgb.shape[:2]}."
        )
    mask_bool = mask_array.astype(bool)

    if effect == EFFECT_COLOR_POP:
        rgb_float = rgb.astype(np.float32)
        luminance = (
            0.299 * rgb_float[..., 0]
            + 0.587 * rgb_float[..., 1]
            + 0.114 * rgb_float[..., 2]
        )
        gray = np.clip(np.rint(luminance), 0, 255).astype(np.uint8)
        output = np.stack([gray, gray, gray], axis=2)
        output[mask_bool] = rgb[mask_bool]
        return Image.fromarray(output, mode="RGB")

    if effect == EFFECT_WHITE_BG:
        output = np.full_like(rgb, 255, dtype=np.uint8)
        output[mask_bool] = rgb[mask_bool]
        return Image.fromarray(output, mode="RGB")

    rgba = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = np.where(mask_bool, 255, 0).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def encode_png(image: Image.Image) -> bytes:
    """Encode a PIL image to PNG bytes, preserving RGB or RGBA channels."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def render_mask_preview(mask: np.ndarray) -> Image.Image:
    """Convert a 2D boolean mask into a grayscale PIL preview image."""
    mask_array = np.asarray(mask)
    if mask_array.ndim != 2:
        raise ValueError(f"Expected a 2D mask array, got shape {mask_array.shape}.")
    return Image.fromarray(mask_array.astype(bool).astype(np.uint8) * 255, mode="L")


def build_output_filename(class_name: str, effect: str) -> str:
    """Build a filesystem-safe PNG download filename from class name and effect."""
    def _slug(text: str) -> str:
        cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
        return cleaned

    parts = [part for part in (_slug(class_name), _slug(effect)) if part]
    if not parts:
        return "segmented_image.png"
    return f"{'_'.join(parts)}.png"
