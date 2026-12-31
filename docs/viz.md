# Visualization

```python
from stereo_matching import viz
```

| Function | Output |
|---|---|
| `show_disparity(result, save=None)` | One disparity map |
| `compare_disparities(results, labels, save=None)` | Several maps on one colour scale |
| `plot_error_map(prediction, ground_truth, valid_mask=None, save=None)` | Error heatmap in pixels |
| `overlay_disparity(left, result, alpha=0.5)` | Array: disparity over the left view |
| `create_anaglyph(left, right)` | Array: red-cyan image of the pair |
| `animate_3d(left, result, "out.gif")` | Rotating surface; `.mp4` needs `ffmpeg` |
| `point_cloud(result, ...)` | Interactive view, PLY or GLB |

`result` is a `StereoOutput` or, except for `point_cloud`, an `(H, W)` array.
Functions with `save` show a window when it is omitted.

## Point clouds

```python
viz.point_cloud(
    result,
    image=left,
    focal_length=721.5,
    baseline=0.54,
    backend="none",
    save_ply="scene.ply",
    save_glb="scene.glb",
)
```

Without a focal length and baseline the cloud has no metric scale. The default
`open3d` viewer needs `pip install "stereo_matching[viz]"`; the `matplotlib`
and `none` backends do not.
