import matplotlib
import numpy as np
import pytest

from stereo_matching import StereoOutput, viz

matplotlib.use("Agg")


@pytest.fixture
def result():
    return StereoOutput(disparity=np.tile(np.arange(1, 33, dtype=np.float32), (24, 1)))


@pytest.fixture
def image():
    return np.random.default_rng(0).integers(0, 255, (24, 32, 3), dtype=np.uint8)


def test_figures(result, tmp_path):
    viz.show_disparity(result, title="t", save=str(tmp_path / "a.png"))
    viz.compare_disparities(
        [result, result.disparity], ["a", "b"], save=str(tmp_path / "b.png")
    )
    viz.plot_error_map(result, result.disparity + 1, save=str(tmp_path / "c.png"))
    assert all(
        (tmp_path / name).stat().st_size > 0 for name in ("a.png", "b.png", "c.png")
    )


def test_composites(result, image):
    anaglyph = viz.create_anaglyph(image, image[:, ::-1])
    assert np.array_equal(anaglyph[..., 0], image[..., 0])
    assert np.array_equal(anaglyph[..., 1], image[:, ::-1, 1])
    assert viz.overlay_disparity(image, result).shape == image.shape


def test_animation(result, image, tmp_path):
    viz.animate_3d(image, result, str(tmp_path / "a.gif"), frames=2)
    assert (tmp_path / "a.gif").stat().st_size > 0
    with pytest.raises(ValueError):
        viz.animate_3d(image, result, "a.png")


@pytest.mark.parametrize("scale", [{}, {"focal_length": 100.0, "baseline": 0.5}])
def test_point_cloud_files(result, tmp_path, scale):
    ply, glb = tmp_path / "a.ply", tmp_path / "a.glb"
    kwargs = dict(backend="none", save_ply=str(ply), save_glb=str(glb), **scale)
    if scale:
        viz.point_cloud(result, **kwargs)
    else:
        with pytest.warns(UserWarning):
            viz.point_cloud(result, **kwargs)
    assert ply.read_bytes().startswith(b"ply")
    assert glb.read_bytes().startswith(b"glTF")
