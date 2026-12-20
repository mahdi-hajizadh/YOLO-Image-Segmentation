"""Unit tests for the pure segmentation logic module."""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from segmentation import (
    EFFECT_COLOR_POP,
    EFFECT_TRANSPARENT_BG,
    EFFECT_WHITE_BG,
    InvalidImageError,
    apply_effect,
    build_output_filename,
    calculate_coverage,
    combine_class_mask,
    compute_image_key,
    count_class_instances,
    encode_png,
    extract_class_names,
    extract_mask_from_result,
    load_uploaded_image,
    render_mask_preview,
)


def _make_image_bytes(size: tuple[int, int] = (4, 4), fmt: str = "PNG", color=(200, 50, 50)) -> bytes:
    image = Image.new("RGB", size, color=color)
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


class _FakeUpload:
    def __init__(self, data: bytes, name: str = "sample.png") -> None:
        self._data = data
        self.name = name

    def getvalue(self) -> bytes:
        return self._data


class _FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array


def test_load_uploaded_image_valid_png_and_jpeg() -> None:
    png_bytes = _make_image_bytes((12, 8), "PNG", (10, 20, 30))
    image, raw = load_uploaded_image(_FakeUpload(png_bytes, "photo.png"))
    assert image.size == (12, 8)
    assert image.mode == "RGB"
    assert raw == png_bytes

    jpg_bytes = _make_image_bytes((10, 6), "JPEG", (120, 80, 40))
    image_jpg, raw_jpg = load_uploaded_image(_FakeUpload(jpg_bytes, "photo.JPG"))
    assert image_jpg.size == (10, 6)
    assert image_jpg.mode == "RGB"
    assert raw_jpg == jpg_bytes


def test_load_uploaded_image_supports_file_like_read() -> None:
    buf = io.BytesIO(_make_image_bytes((6, 5), "PNG"))
    buf.name = "stream.png"
    buf.seek(10)
    image, _ = load_uploaded_image(buf)
    assert image.size == (6, 5)


def test_load_uploaded_image_applies_exif_orientation() -> None:
    img = Image.new("RGB", (6, 2), color=(255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees clockwise.
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", exif=exif)

    loaded, _ = load_uploaded_image(_FakeUpload(buffer.getvalue(), "rotated.jpg"))
    assert loaded.size == (2, 6)


def test_load_uploaded_image_rejects_invalid_inputs() -> None:
    with pytest.raises(InvalidImageError, match="No image"):
        load_uploaded_image(None)

    with pytest.raises(InvalidImageError, match="empty"):
        load_uploaded_image(_FakeUpload(b"", "empty.png"))

    with pytest.raises(InvalidImageError, match="maximum upload size"):
        load_uploaded_image(_FakeUpload(_make_image_bytes(), "big.png"), max_bytes=10)

    with pytest.raises(InvalidImageError, match="extension"):
        load_uploaded_image(_FakeUpload(_make_image_bytes(), "anim.gif"))

    with pytest.raises(InvalidImageError, match="Unsupported image format"):
        webp_buf = io.BytesIO()
        Image.new("RGB", (4, 4)).save(webp_buf, format="WEBP")
        load_uploaded_image(_FakeUpload(webp_buf.getvalue(), "renamed.png"))

    with pytest.raises(InvalidImageError, match="Could not decode"):
        load_uploaded_image(_FakeUpload(b"not-an-image", "broken.jpg"))

    with pytest.raises(InvalidImageError, match="megapixels"):
        load_uploaded_image(_FakeUpload(_make_image_bytes((20, 20), "PNG"), "large.png"), max_pixels=100)


def test_compute_image_key_is_deterministic_and_sensitive() -> None:
    a = compute_image_key(b"image-a")
    assert a == compute_image_key(b"image-a")
    assert a != compute_image_key(b"image-b")
    assert len(a) == 64


def test_extract_class_names_and_instance_count() -> None:
    summary = [
        {"name": "person"},
        {"name": "car"},
        {"name": "person"},
        {"name": ""},
        {},
    ]
    assert extract_class_names(summary) == ["car", "person"]
    assert count_class_instances(summary, "person") == 2
    assert count_class_instances(summary, "bus") == 0


def test_combine_class_mask_merges_multiple_instances_and_ignores_others() -> None:
    summary = [{"name": "person"}, {"name": "car"}, {"name": "person"}]
    m0 = np.array([[0.9, 0.1], [0.0, 0.2]], dtype=np.float32)
    m1 = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    m2 = np.array([[0.0, 0.0], [0.8, 0.5]], dtype=np.float32)

    combined = combine_class_mask((2, 2), summary, [m0, m1, m2], "person", threshold=0.5)
    expected = np.array([[True, False], [True, False]])
    assert combined.dtype == bool
    np.testing.assert_array_equal(combined, expected)


def test_combine_class_mask_supports_bool_masks_and_tensor_wrappers() -> None:
    summary = [{"name": "cat"}]
    mask = np.array([[True, False], [False, True]], dtype=bool)
    combined = combine_class_mask((2, 2), summary, [_FakeTensor(mask)], "cat")
    np.testing.assert_array_equal(combined, mask)


def test_combine_class_mask_resizes_mismatched_mask_shape() -> None:
    summary = [{"name": "dog"}]
    small_mask = np.array([[1.0, 0.0]], dtype=np.float32)
    combined = combine_class_mask((2, 4), summary, [small_mask], "dog")
    assert combined.shape == (2, 4)
    assert combined[:, :2].all()
    assert not combined[:, 2:].any()


def test_combine_class_mask_edge_cases() -> None:
    assert not combine_class_mask((3, 3), [], None, "person").any()
    assert not combine_class_mask((3, 3), [{"name": "person"}], [], "person").any()
    assert not combine_class_mask((3, 3), [{"name": "car"}], [np.ones((3, 3))], "person").any()
    assert combine_class_mask((0, 0), [{"name": "person"}], [np.ones((0, 0))], "person").shape == (0, 0)

    with pytest.raises(ValueError, match="threshold"):
        combine_class_mask((2, 2), [], None, "person", threshold=1.5)


def test_extract_mask_from_result_adapter() -> None:
    result = SimpleNamespace(
        orig_shape=(2, 2),
        masks=SimpleNamespace(data=[_FakeTensor(np.array([[1.0, 0.0], [0.0, 1.0]]))]),
        summary=lambda: [{"name": "bicycle"}],
    )
    mask = extract_mask_from_result(result, "bicycle")
    np.testing.assert_array_equal(mask, np.array([[True, False], [False, True]]))


def test_calculate_coverage() -> None:
    assert calculate_coverage(np.zeros((4, 4), dtype=bool)) == 0.0
    assert calculate_coverage(np.ones((4, 4), dtype=bool)) == 100.0
    assert calculate_coverage(np.array([[True, False], [False, False]])) == 25.0
    assert calculate_coverage(np.zeros((0, 0), dtype=bool)) == 0.0

    with pytest.raises(ValueError, match="2D mask"):
        calculate_coverage(np.ones((2, 2, 1), dtype=bool))


def test_apply_effect_color_pop() -> None:
    pixels = np.array(
        [
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [100, 100, 100]],
        ],
        dtype=np.uint8,
    )
    mask = np.array([[True, False], [False, False]])

    result = apply_effect(pixels, mask, EFFECT_COLOR_POP)
    out = np.asarray(result)

    assert result.mode == "RGB"
    np.testing.assert_array_equal(out[0, 0], [255, 0, 0])
    # Unmasked pixels must be grayscale (R == G == B).
    assert out[0, 1, 0] == out[0, 1, 1] == out[0, 1, 2]
    assert out[1, 0, 0] == out[1, 0, 1] == out[1, 0, 2]
    np.testing.assert_array_equal(out[1, 1], [100, 100, 100])


def test_apply_effect_white_background() -> None:
    image = Image.new("RGB", (2, 2), color=(12, 34, 56))
    mask = np.array([[True, False], [False, True]])

    result = apply_effect(image, mask, EFFECT_WHITE_BG)
    out = np.asarray(result)

    assert result.mode == "RGB"
    np.testing.assert_array_equal(out[0, 0], [12, 34, 56])
    np.testing.assert_array_equal(out[1, 1], [12, 34, 56])
    np.testing.assert_array_equal(out[0, 1], [255, 255, 255])
    np.testing.assert_array_equal(out[1, 0], [255, 255, 255])


def test_apply_effect_transparent_background_rgba() -> None:
    image = Image.new("RGB", (2, 2), color=(40, 80, 120))
    mask = np.array([[True, False], [False, True]])

    result = apply_effect(image, mask, EFFECT_TRANSPARENT_BG)
    out = np.asarray(result)

    assert result.mode == "RGBA"
    assert out.shape == (2, 2, 4)
    np.testing.assert_array_equal(out[0, 0], [40, 80, 120, 255])
    np.testing.assert_array_equal(out[1, 1], [40, 80, 120, 255])
    np.testing.assert_array_equal(out[0, 1], [40, 80, 120, 0])
    np.testing.assert_array_equal(out[1, 0], [40, 80, 120, 0])


def test_apply_effect_rejects_invalid_effect_or_mask_shape() -> None:
    image = Image.new("RGB", (2, 2))
    mask = np.ones((2, 2), dtype=bool)

    with pytest.raises(ValueError, match="Unsupported effect"):
        apply_effect(image, mask, "Sepia")

    with pytest.raises(ValueError, match="does not match"):
        apply_effect(image, np.ones((3, 2), dtype=bool), EFFECT_WHITE_BG)


def test_encode_png_preserves_rgb_and_rgba() -> None:
    rgb = Image.new("RGB", (3, 3), color=(10, 20, 30))
    decoded_rgb = Image.open(io.BytesIO(encode_png(rgb)))
    assert decoded_rgb.format == "PNG"
    assert decoded_rgb.mode == "RGB"
    assert decoded_rgb.size == (3, 3)

    rgba = Image.new("RGBA", (3, 3), color=(10, 20, 30, 0))
    decoded_rgba = Image.open(io.BytesIO(encode_png(rgba)))
    assert decoded_rgba.format == "PNG"
    assert decoded_rgba.mode == "RGBA"
    assert decoded_rgba.getpixel((0, 0)) == (10, 20, 30, 0)


def test_render_mask_preview_and_output_filename() -> None:
    preview = render_mask_preview(np.array([[True, False], [False, True]]))
    assert preview.mode == "L"
    assert preview.getpixel((0, 0)) == 255
    assert preview.getpixel((1, 0)) == 0

    assert (
        build_output_filename("person", EFFECT_TRANSPARENT_BG)
        == "person_transparent_background.png"
    )
    assert build_output_filename("traffic light", EFFECT_COLOR_POP) == "traffic_light_keep_in_colour.png"
    assert build_output_filename("!!!", "") == "segmented_image.png"
