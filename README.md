# Stereo2Height

A desktop tool for reconstructing approximate depth maps and heightmaps from autostereograms (Magic Eye images).

## Current status

Early experimental implementation. The reconstruction algorithm is a starting point for testing and is not yet a robust decoder for every random-dot or textured autostereogram.

## Current features

- Load PNG, JPEG, BMP, TIFF, and WebP images.
- Load video files containing autostereograms.
- Icon-based play/pause, five-second seeking, frame stepping, and playback speeds from −2× to 2× (excluding zero). Reverse playback uses frame-accurate seeking; inter-frame codecs may run more slowly in reverse.
- Decode video on a dedicated thread with a latest-frame mailbox; frames are not queued behind slow processing.
- Adapt reconstruction resolution during playback based on measured processing time. Optionally wait for each frame's full-resolution result before decoding the next frame.
- Adjust the pattern period and disparity range.
- Progressive preview at 1/8, 1/4, 1/2, and full resolution.
- Run processing outside the GUI thread.
- Cancel superseded work when parameters change.
- Export the final full-resolution depth map as PNG.
- Export every source video frame to an MP4 depth video, with selectable 12.5%, 25%, 50%, or 100% output resolution. Export uses the processing settings from the main panel and does not use playback's adaptive resolution. Audio is not included.
- Invert depth.

## Processing architecture

```text
Static image ─┐
              ├─> ReconstructionEngine ─> progressive depth updates
Video frame ──┘

Video file -> VideoReader thread -> latest-frame mailbox -> same engine
```

The `ReconstructionEngine` is source-independent: it accepts an image and an immutable `ReconstructionConfig`, then yields progressive results. Static images and decoded video frames use the same entry point. The engine is stateless; it does not retain previous frames or depth maps, so each request depends only on its input image and settings.

The underlying pipeline performs a coarse-to-fine scanline matching pass. Each level uses the previous level's disparity estimate as a local search prior within that single reconstruction. Matching uses NumPy arrays and OpenCV operations, with row bands processed by a bounded thread pool. The pipeline reports elapsed time for each progressive result. During video playback, the maximum processing scale can be capped at 1/8, 1/4, 1/2, or full resolution. An adaptive controller lowers the cap when processing exceeds the playback frame budget and raises it gradually when sufficient headroom is available. Pausing or seeking requests full resolution. Playback speed affects frame pacing, not reconstruction parameters.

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
