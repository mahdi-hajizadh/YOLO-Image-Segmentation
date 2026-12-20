# Contributing

Thank you for your interest in contributing to **YOLO Image Segmentation**.

## Development Setup

1. Fork the repository and create a feature branch from `main`.
2. Install development dependencies:

   ```bash
   python -m pip install -r requirements-dev.txt
   ```

3. Run the checks before opening a pull request:

   ```bash
   python -m py_compile segment_app.py segmentation.py
   python -m pytest -q
   ```

## Guidelines

- Keep core image processing and validation logic inside `segmentation.py` without importing `streamlit`, `torch`, or `ultralytics`.
- Add unit tests in `tests/test_segmentation.py` for new logic or bug fixes so tests stay fast and independent of model weights.
- Do not commit model weights (`*.pt`, `*.onnx`, `*.engine`) or sample media files.
