# Changelog

All notable changes to this project will be documented in this file.

## [1.0.0] - 2026-12-20

### Added

- Unified Streamlit segmentation app (`segment_app.py`) supporting Color Pop (`Keep in colour`), white background cutouts, transparent RGBA PNG cutouts, and pixel coverage analysis.
- Pure segmentation logic module (`segmentation.py`) with EXIF-safe JPEG/PNG validation (15 MB and 25 MP limits), class mask combining, effect rendering, coverage calculation, and PNG export.
- Quick presets, binary mask preview toggle, instance count metric, and SHA-256 `st.session_state` caching to avoid re-running YOLO inference when switching classes, presets, or effects.
- Unit test suite (`tests/test_segmentation.py`) and GitHub Actions CI workflow (`.github/workflows/tests.yml`).
