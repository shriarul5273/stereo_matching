"""Rotating 3D surface of a disparity map, as GIF or MP4."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

from .display import Disparity, _disparity


def animate_3d(
    image: np.ndarray,
    result: Disparity,
    output_path: str,
    frames: int = 60,
    elevation: float = 60.0,
    fps: int = 15,
) -> None:
    """Animate the disparity surface textured with the left image.

    Larger disparity (nearer) is drawn higher. ``.gif`` needs no system tools;
    ``.mp4`` needs ``ffmpeg``. The surface is downsampled to about 128 cells.
    """
    extension = Path(output_path).suffix.lower()
    if extension not in (".gif", ".mp4"):
        raise ValueError(f"output_path must end in .gif or .mp4, got {extension!r}")

    disparity = _disparity(result)
    step = max(1, max(disparity.shape) // 128)
    surface = disparity[::step, ::step]
    colors = image[::step, ::step].astype(np.float32) / 255.0
    x, y = np.meshgrid(np.arange(surface.shape[1]), np.arange(surface.shape[0])[::-1])

    figure = plt.figure(figsize=(8, 6))
    axis = figure.add_subplot(111, projection="3d")
    artist = axis.plot_surface(
        x,
        y,
        surface,
        facecolors=colors[:-1, :-1],
        rstride=1,
        cstride=1,
        shade=False,
        antialiased=False,
    )
    axis.set_axis_off()

    def _update(frame):
        axis.view_init(
            elev=elevation, azim=-90 + 30 * np.sin(2 * np.pi * frame / frames)
        )
        return (artist,)

    animation = FuncAnimation(figure, _update, frames=frames, interval=1000 // fps)
    writer = PillowWriter(fps=fps) if extension == ".gif" else FFMpegWriter(fps=fps)
    animation.save(output_path, writer=writer)
    plt.close(figure)
