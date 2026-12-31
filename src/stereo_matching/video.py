"""
Video and streaming stereo inference.

VideoStream       — frames from a video file, webcam or frame glob
StereoVideoStream — synchronized pairs from two sources, or one side-by-side /
                    top-and-bottom packed source
process_video     — run a pipeline over stereo video and write a disparity video
"""

from __future__ import annotations

import glob as _glob
import logging
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union

import cv2
import numpy as np
from tqdm import tqdm

from .processing_utils import StereoProcessor

logger = logging.getLogger(__name__)

Source = Union[str, int]
StereoSource = Union[Source, Tuple[Source, Source]]

_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".flv", ".wmv"}


class VideoStream:
    """Iterable wrapper over a video source.

    Yields ``(frame_rgb, metadata)`` tuples where ``frame_rgb`` is an
    ``(H, W, 3)`` uint8 RGB array and ``metadata`` is a dict with keys:
    ``frame_index``, ``timestamp_seconds``, ``fps``.

    Supports three source types:

    - **int** — webcam device index (e.g., ``0`` for the default camera).
    - **str (video file)** — path to a video file (.mp4, .avi, .mov, …).
    - **str (glob pattern)** — a pattern like ``"frames/*.png"``; matched
      files are sorted alphabetically and treated as sequential frames.

    Args:
        source: Video source (int, file path, or glob pattern).
        batch_size: Unused internally; stored for use by callers.
        temporal_smoothing: EMA coefficient for smoothing disparity across frames.
            0.0 = disabled, 0.9 = heavy smoothing.

    Example::

        stream = VideoStream("video.mp4")
        for frame_rgb, meta in stream:
            print(meta["frame_index"], frame_rgb.shape)
        stream.close()

        # Or as a context manager:
        with VideoStream("frames/*.png") as stream:
            for frame_rgb, meta in stream:
                ...
    """

    def __init__(
        self,
        source: Union[str, int],
        batch_size: int = 1,
        temporal_smoothing: float = 0.0,
    ) -> None:
        self.source = source
        self.batch_size = batch_size
        self.temporal_smoothing = temporal_smoothing

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_paths: Optional[list] = None
        self._prev: Optional[np.ndarray] = None

        self._open_source()

    def _open_source(self) -> None:
        """Detect source type and open it."""
        if isinstance(self.source, int):
            self._cap = cv2.VideoCapture(self.source)
            if not self._cap.isOpened():
                raise RuntimeError(f"Could not open webcam device {self.source}")
            return

        if isinstance(self.source, str):
            suffix = Path(self.source).suffix.lower()
            if suffix in _VIDEO_EXTENSIONS:
                self._cap = cv2.VideoCapture(self.source)
                if not self._cap.isOpened():
                    raise FileNotFoundError(
                        f"Could not open video file: {self.source!r}"
                    )
                return

            # Must contain a glob wildcard to be treated as a frame pattern
            if "*" not in self.source and "?" not in self.source:
                raise ValueError(
                    f"source string has an unrecognised extension ({suffix!r}) and contains "
                    "no glob wildcards. Expected a video file path, webcam index, or glob "
                    f"pattern (e.g. 'frames/*.png'). Got: {self.source!r}"
                )
            matched = sorted(_glob.glob(self.source))
            if not matched:
                raise FileNotFoundError(
                    f"No files matched glob pattern: {self.source!r}"
                )
            self._frame_paths = matched
            return

        raise ValueError(
            f"source must be an int (webcam), a video file path, or a glob pattern. Got: {self.source!r}"
        )

    def __iter__(self) -> Iterator[Tuple[np.ndarray, dict]]:
        """Yield ``(frame_rgb, metadata)`` for each frame."""
        self._prev = None  # reset EMA state at start of each iteration

        if self._cap is not None:
            fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_index = 0
            while True:
                ret, frame_bgr = self._cap.read()
                if not ret:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                metadata = {
                    "frame_index": frame_index,
                    "timestamp_seconds": round(frame_index / fps, 4),
                    "fps": fps,
                }
                yield frame_rgb, metadata
                frame_index += 1
        else:
            # Glob-based frame list — derive FPS from count (assume 30 fps)
            fps = 30.0
            assert self._frame_paths is not None
            for frame_index, path in enumerate(self._frame_paths):
                image = cv2.imread(path)
                if image is None:
                    logger.warning("Could not read frame: %s — skipping.", path)
                    continue
                frame_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                metadata = {
                    "frame_index": frame_index,
                    "timestamp_seconds": round(frame_index / fps, 4),
                    "fps": fps,
                }
                yield frame_rgb, metadata

    def _temporal_filter(self, values: np.ndarray, alpha: float) -> np.ndarray:
        """``alpha * previous + (1 - alpha) * current``; a no-op on the first frame."""
        if alpha != 0.0 and self._prev is not None:
            values = alpha * self._prev + (1.0 - alpha) * values
        self._prev = values
        return values

    def close(self) -> None:
        """Release the VideoCapture handle if open."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoStream":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @property
    def fps(self) -> float:
        """Frames per second of the source (30.0 for glob sources)."""
        if self._cap is not None:
            return self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        return 30.0

    @property
    def total_frames(self) -> Optional[int]:
        """Total frame count, or ``None`` for live webcam sources."""
        if self._cap is not None:
            count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            return count if count > 0 else None
        if self._frame_paths is not None:
            return len(self._frame_paths)
        return None


_STEREO_LAYOUTS = ("sbs", "tab")


def split_stereo_frame(frame: np.ndarray, layout: str) -> Tuple[np.ndarray, np.ndarray]:
    """Split a packed stereo frame into ``(left, right)``.

    ``layout="sbs"``: left | right side by side. ``layout="tab"``: left above
    right. An odd trailing row/column is dropped so both views match.
    """
    if layout not in _STEREO_LAYOUTS:
        raise ValueError(f"layout must be one of {_STEREO_LAYOUTS}, got {layout!r}.")
    h, w = frame.shape[:2]
    if layout == "sbs":
        half = w // 2
        return frame[:, :half], frame[:, half : 2 * half]
    half = h // 2
    return frame[:half], frame[half : 2 * half]


class StereoVideoStream:
    """Iterable over stereo frame pairs, from two sources or one packed source.

    Yields ``((left_rgb, right_rgb), metadata)``, with the same metadata keys
    as :class:`VideoStream` (taken from the left source).

    Two ways to provide the views:

    - ``source=(left, right)`` — two synchronized sources, each anything
      :class:`VideoStream` accepts (video files, webcam indices or frame
      globs). Iteration stops at the shorter one.
    - ``source=video, layout="sbs"`` (left | right, side by side) or
      ``layout="tab"`` (left above right) — one source with both views packed
      into each frame, as many stereo cameras record.

    Example::

        with StereoVideoStream(("left.mp4", "right.mp4")) as stream:
            for (left, right), meta in stream:
                ...
    """

    def __init__(
        self,
        source: StereoSource,
        layout: Optional[str] = None,
        batch_size: int = 1,
        temporal_smoothing: float = 0.0,
    ) -> None:
        self.source = source
        self.layout = layout
        self.batch_size = batch_size
        self.temporal_smoothing = temporal_smoothing
        self._prev: Optional[np.ndarray] = None

        if isinstance(source, tuple):
            if len(source) != 2:
                raise ValueError(
                    f"Stereo source tuple must be (left, right), got {len(source)} items."
                )
            if layout is not None:
                raise ValueError(
                    "Pass either a (left, right) source tuple or a single packed "
                    "source with layout='sbs'/'tab', not both."
                )
            self._left = VideoStream(source[0])
            try:
                self._right: Optional[VideoStream] = VideoStream(source[1])
            except Exception:
                self._left.close()
                raise
        else:
            if layout not in _STEREO_LAYOUTS:
                raise ValueError(
                    "A single stereo source needs layout='sbs' (side by side) or "
                    "'tab' (top and bottom); for two separate sources pass a "
                    f"(left, right) tuple. Got layout={layout!r}."
                )
            self._left = VideoStream(source)
            self._right = None

    def __iter__(self) -> Iterator[Tuple[Tuple[np.ndarray, np.ndarray], dict]]:
        self._prev = None
        if self._right is None:
            for frame, meta in self._left:
                assert self.layout is not None
                yield split_stereo_frame(frame, self.layout), meta
            return
        right_iter = iter(self._right)
        for left, meta in self._left:
            right = next(right_iter, None)
            if right is None:
                logger.warning(
                    "Right source ended before the left one at frame %d; stopping.",
                    meta["frame_index"],
                )
                return
            right_frame = right[0]
            if right_frame.shape != left.shape:
                raise ValueError(
                    f"Left and right frames differ in size at frame "
                    f"{meta['frame_index']}: {left.shape[:2]} vs {right_frame.shape[:2]}."
                )
            yield (left, right_frame), meta

    def _temporal_filter(self, values: np.ndarray, alpha: float) -> np.ndarray:
        """Same smoothing as :meth:`VideoStream._temporal_filter`."""
        if alpha != 0.0 and self._prev is not None:
            values = alpha * self._prev + (1.0 - alpha) * values
        self._prev = values
        return values

    def close(self) -> None:
        self._left.close()
        if self._right is not None:
            self._right.close()

    def __enter__(self) -> "StereoVideoStream":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @property
    def fps(self) -> float:
        return self._left.fps

    @property
    def total_frames(self) -> Optional[int]:
        counts = [s.total_frames for s in (self._left, self._right) if s is not None]
        known = [c for c in counts if c is not None]
        return min(known) if len(known) == len(counts) else None


def process_video(
    pipeline,
    input_path: StereoSource,
    output_path: str,
    colormap: str = "turbo",
    side_by_side: bool = True,
    fps: Optional[float] = None,
    temporal_smoothing: float = 0.0,
    stereo_layout: Optional[str] = None,
    max_frames: Optional[int] = None,
) -> int:
    """Run stereo matching on every frame pair and write a disparity video.

    Args:
        pipeline: A :class:`~stereo_matching.StereoPipeline`.
        input_path: ``(left, right)`` sources, or one packed source with
            ``stereo_layout``. A source is a video file, webcam index or frame
            glob.
        output_path: ``.mp4`` or ``.avi`` file to write.
        colormap: Matplotlib colormap for disparity.
        side_by_side: Write the left view next to the disparity.
        fps: Output frame rate; defaults to the input's.
        temporal_smoothing: EMA weight of the previous frame, in ``[0, 1)``.
        stereo_layout: ``"sbs"`` or ``"tab"`` for a packed source.
        max_frames: Stop after this many pairs (useful for live cameras).

    Returns:
        Number of frames written.
    """
    if not 0.0 <= temporal_smoothing < 1.0:
        raise ValueError(
            f"temporal_smoothing must be in [0, 1), got {temporal_smoothing}"
        )
    written = 0
    writer = None
    with StereoVideoStream(input_path, layout=stereo_layout) as stream:
        total = stream.total_frames
        if max_frames is not None:
            total = max_frames if total is None else min(total, max_frames)
        try:
            for (left, right), _meta in tqdm(stream, total=total, unit="frame"):
                if max_frames is not None and written >= max_frames:
                    break
                result = pipeline(left, right, colorize=False)
                disparity = stream._temporal_filter(
                    result.disparity, temporal_smoothing
                )
                colored = StereoProcessor._colorize(disparity, colormap)
                frame = (
                    np.concatenate([left, colored], axis=1) if side_by_side else colored
                )
                if writer is None:
                    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                    codec = "MJPG" if output_path.lower().endswith(".avi") else "mp4v"
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(
                        output_path,
                        cv2.VideoWriter.fourcc(*codec),
                        fps or stream.fps,
                        size,
                    )
                    if not writer.isOpened():
                        raise RuntimeError(
                            f"Could not open video writer for {output_path!r}"
                        )
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                written += 1
        finally:
            if writer is not None:
                writer.release()

    if written == 0:
        raise RuntimeError("No frame pairs could be read from the input.")
    logger.info("Wrote %d frames to %s", written, output_path)
    return written
