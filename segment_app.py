"""Streamlit web application for interactive image segmentation with YOLO26."""

from __future__ import annotations

import numpy as np
import streamlit as st
from PIL import Image

from segmentation import (
    DEFAULT_MASK_THRESHOLD,
    EFFECT_COLOR_POP,
    EFFECT_TRANSPARENT_BG,
    EFFECT_WHITE_BG,
    EFFECTS,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_MB,
    InvalidImageError,
    apply_effect,
    build_output_filename,
    calculate_coverage,
    combine_class_mask,
    compute_image_key,
    count_class_instances,
    encode_png,
    extract_class_names,
    load_uploaded_image,
    render_mask_preview,
)

MODEL_WEIGHTS = "yolo26n-seg.pt"

PRESETS = {
    "Custom": {"preferred_class": None, "effect": EFFECT_COLOR_POP},
    "Color Pop": {"preferred_class": None, "effect": EFFECT_COLOR_POP},
    "Profile Cutout (White BG)": {"preferred_class": "person", "effect": EFFECT_WHITE_BG},
    "Transparent Cutout (RGBA)": {"preferred_class": "person", "effect": EFFECT_TRANSPARENT_BG},
    "Object Coverage": {"preferred_class": "car", "effect": EFFECT_COLOR_POP},
}


@st.cache_resource
def load_model():
    """Load and cache the YOLO segmentation model across Streamlit reruns."""
    from ultralytics import YOLO

    return YOLO(MODEL_WEIGHTS)


def _clear_cache() -> None:
    for key in (
        "seg_image_key",
        "seg_orig_shape",
        "seg_summary",
        "seg_masks",
        "seg_overlay",
        "seg_class_names",
        "seg_last_preset",
    ):
        st.session_state.pop(key, None)


def _run_segmentation(photo: Image.Image, image_key: str) -> None:
    """Run YOLO segmentation once per unique uploaded image and cache outputs in session state."""
    try:
        model = load_model()
    except Exception as exc:
        st.error(f"Failed to load segmentation model ({MODEL_WEIGHTS}): {exc}")
        st.stop()

    with st.spinner("Segmenting objects..."):
        result = model(photo, retina_masks=True, verbose=False)[0].cpu()

    summary_items = list(result.summary())
    masks_data = None
    if result.masks is not None and len(result.masks.data) > 0:
        masks_data = result.masks.data.cpu().numpy() > DEFAULT_MASK_THRESHOLD

    overlay_image = result.plot(pil=True)
    if not isinstance(overlay_image, Image.Image):
        overlay_image = Image.fromarray(np.asarray(overlay_image))

    st.session_state["seg_image_key"] = image_key
    st.session_state["seg_orig_shape"] = (photo.height, photo.width)
    st.session_state["seg_summary"] = summary_items
    st.session_state["seg_masks"] = masks_data
    st.session_state["seg_overlay"] = overlay_image
    st.session_state["seg_class_names"] = extract_class_names(summary_items)


def _apply_preset_defaults(preset_name: str, class_names: list[str]) -> None:
    """Update class/effect widget defaults when the user picks a different preset."""
    if st.session_state.get("seg_last_preset") == preset_name:
        return

    preset = PRESETS[preset_name]
    if preset_name != "Custom":
        preferred = preset["preferred_class"]
        if preferred and preferred in class_names:
            st.session_state["seg_selected_class"] = preferred
        elif st.session_state.get("seg_selected_class") not in class_names:
            st.session_state["seg_selected_class"] = class_names[0]
        st.session_state["seg_selected_effect"] = preset["effect"]

    st.session_state["seg_last_preset"] = preset_name


def main() -> None:
    st.set_page_config(page_title="YOLO Image Segmentation", layout="wide")
    st.title("YOLO Image Segmentation")
    st.caption(
        "Segment detected objects for color pop, white background cutouts, "
        "transparent RGBA PNGs, and pixel coverage analysis."
    )

    uploaded = st.file_uploader(
        f"Upload a JPEG or PNG image (max {MAX_UPLOAD_MB} MB, "
        f"{MAX_IMAGE_PIXELS / 1_000_000:g} MP)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded is None:
        _clear_cache()
        st.info("Upload a JPEG or PNG photo to begin segmenting objects.")
        st.stop()

    try:
        photo, raw_bytes = load_uploaded_image(uploaded)
    except InvalidImageError as exc:
        _clear_cache()
        st.error(str(exc))
        st.stop()

    image_key = compute_image_key(raw_bytes)
    if st.session_state.get("seg_image_key") != image_key:
        _clear_cache()
        _run_segmentation(photo, image_key)

    class_names: list[str] = st.session_state["seg_class_names"]
    summary_items = st.session_state["seg_summary"]
    masks_data = st.session_state["seg_masks"]
    orig_shape = st.session_state["seg_orig_shape"]
    overlay_image: Image.Image = st.session_state["seg_overlay"]

    if masks_data is None or not class_names:
        st.info("No segmented objects were detected in this image. Try another photo.")
        st.image(photo, caption="Original photo", use_container_width=True)
        st.stop()

    preset_name = st.selectbox("Preset", options=list(PRESETS.keys()), index=0)
    _apply_preset_defaults(preset_name, class_names)

    if st.session_state.get("seg_selected_class") not in class_names:
        st.session_state["seg_selected_class"] = class_names[0]
    if st.session_state.get("seg_selected_effect") not in EFFECTS:
        st.session_state["seg_selected_effect"] = EFFECT_COLOR_POP

    controls_left, controls_right = st.columns(2)
    selected_class = controls_left.selectbox(
        "Target object class",
        options=class_names,
        key="seg_selected_class",
    )
    selected_effect = controls_right.radio(
        "Effect",
        options=EFFECTS,
        horizontal=True,
        key="seg_selected_effect",
    )

    mask = combine_class_mask(orig_shape, summary_items, masks_data, selected_class)
    output_image = apply_effect(photo, mask, selected_effect)
    coverage = calculate_coverage(mask)
    instance_count = count_class_instances(summary_items, selected_class)

    metric_left, metric_right = st.columns(2)
    metric_left.metric(f"{selected_class.capitalize()} coverage", f"{coverage:.1f}%")
    metric_right.metric("Detected instances", str(instance_count))

    left_col, right_col = st.columns(2)
    preview_mode = left_col.radio(
        "Preview",
        options=["Segmentation overlay", "Binary mask"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if preview_mode == "Segmentation overlay":
        left_col.image(overlay_image, caption="Detected object masks", use_container_width=True)
    else:
        left_col.image(
            render_mask_preview(mask),
            caption=f"Combined mask: {selected_class}",
            use_container_width=True,
        )

    right_col.image(output_image, caption=selected_effect, use_container_width=True)

    st.download_button(
        label="Download PNG",
        data=encode_png(output_image),
        file_name=build_output_filename(selected_class, selected_effect),
        mime="image/png",
    )


if __name__ == "__main__":
    main()
