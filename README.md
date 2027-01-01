# Stereo2Height

A desktop tool for reconstructing approximate depth maps and heightmaps from autostereograms (Magic Eye images).

## Status

Early development. The first milestone is an interactive prototype for manually exploring the repetition period and disparity range.

## Features planned

- Random-dot and textured autostereogram support.
- Interactive period and disparity controls.
- Depth-map preview with inversion.
- Export to common image formats.

## Requirements

- Python 3.11+
- PySide6
- NumPy
- OpenCV (headless)
- Pillow

## Development

Create and activate a virtual environment, then install the project in editable mode:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Run the application:

```bash
stereo2height
```

Run tests:

```bash
pytest
```

## License

MIT. See [LICENSE](LICENSE).
