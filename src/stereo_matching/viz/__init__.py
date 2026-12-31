"""
Visualization for stereo results.

Usage::

    from stereo_matching import viz

    viz.show_disparity(result, save="disparity.png")
    viz.compare_disparities([a, b], labels=["RAFT", "IGEV"], save="compare.png")
    viz.plot_error_map(result, ground_truth, save="error.png")
    viz.create_anaglyph(left, right)
    viz.overlay_disparity(left, result)
    viz.animate_3d(left, result, "scene.gif")
    viz.point_cloud(result, image=left, focal_length=721.5, baseline=0.54,
                    backend="none", save_ply="scene.ply")

The interactive ``open3d`` point-cloud viewer needs
``pip install "stereo_matching[viz]"``; everything else works without it.
"""

from .animate import animate_3d
from .cloud import point_cloud
from .composite import create_anaglyph, overlay_disparity
from .display import compare_disparities, show_disparity
from .error import plot_error_map

__all__ = [
    "animate_3d",
    "compare_disparities",
    "create_anaglyph",
    "overlay_disparity",
    "plot_error_map",
    "point_cloud",
    "show_disparity",
]
