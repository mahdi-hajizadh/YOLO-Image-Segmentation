# YOLO Image Segmentation

An interactive image segmentation, color pop, background removal, and object coverage analysis app built with Python, Streamlit, and YOLO26.

## Features

- **Object segmentation**: Upload a JPEG or PNG image (up to 15 MB and 25 megapixels) with EXIF-safe orientation handling and validation.
- **Three rendering effects**:
  - **Keep in colour** (Color Pop): Keeps the selected object class in full color while turning the rest of the image grayscale.
  - **White background**: Isolates the selected object class against a clean white background.
  - **Transparent background**: Exports the selected object class on a transparent RGBA background as PNG.
- **Quick presets**: Switch between *Custom*, *Color Pop*, *Profile Cutout (White BG)*, *Transparent Cutout (RGBA)*, and *Object Coverage*.
- **Side-by-side preview**: Compare the YOLO segmentation overlay (or combined binary mask) alongside the processed result.
- **Coverage analytics**: Displays pixel coverage percentage and instance count for the selected class.
- **Fast reruns**: Model loading uses `@st.cache_resource` and segmentation results are cached in `st.session_state` by SHA-256 image digest, so switching presets, classes, or effects never re-runs inference.
- **PNG download**: Downloads the rendered result directly as an RGB or RGBA PNG with a descriptive filename.

## Project Structure

```text
YOLO-Image-Segmentation/
├── .github/
│   └── workflows/
│       └── tests.yml        # Lightweight CI workflow running pytest
├── .streamlit/
│   └── config.toml          # Streamlit upload size limit (15 MB)
├── tests/
│   └── test_segmentation.py # Unit tests (no torch/YOLO weights required)
├── segmentation.py          # Pure image validation, mask, effect & PNG logic
├── segment_app.py           # Streamlit UI
├── requirements.txt         # Runtime dependencies
├── requirements-dev.txt     # Development & test dependencies
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run the App

```bash
streamlit run segment_app.py
```

On first run, Ultralytics automatically downloads the `yolo26n-seg.pt` weights (ignored by Git).

## Run Tests

The unit tests cover image validation, EXIF orientation, mask extraction/combining, all three rendering effects, coverage calculation, PNG encoding, and edge cases without importing `torch` or `ultralytics`:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## License

Released under the [MIT License](LICENSE).
