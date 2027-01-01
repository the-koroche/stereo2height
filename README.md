# Stereo2Height

A desktop tool for reconstructing approximate depth maps and heightmaps from autostereograms (Magic Eye images).

## Current status

Early experimental implementation. The reconstruction algorithm is a starting point for testing and is not yet a robust decoder for every random-dot or textured autostereogram.

## Current features

- Load PNG, JPEG, BMP, TIFF, and WebP images.
- Adjust the pattern period and disparity range.
- Progressive preview at 1/8, 1/4, 1/2, and full resolution.
- Run processing outside the GUI thread.
- Cancel superseded work when parameters change.
- Export the final full-resolution depth map as PNG.
- Invert depth.

## Processing approach

The current pipeline performs a coarse-to-fine scanline matching pass. Each level uses the previous level's disparity estimate as a local search prior. Matching uses NumPy arrays and OpenCV operations, with row bands processed by a bounded thread pool. The pipeline reports elapsed time for each progressive result.

This is an experimental baseline. Profiling and visual validation against a varied collection of real autostereograms are still required before drawing conclusions about speed or reconstruction quality.

## Requirements

- Python 3.11+
- PySide6
- NumPy
- OpenCV (headless)
- Pillow

## Development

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
