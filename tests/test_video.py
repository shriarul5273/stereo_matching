import cv2
import numpy as np
import pytest

from stereo_matching import (
    StereoPipeline,
    StereoProcessor,
    StereoVideoStream,
    cli,
    process_video,
)


def _frames(folder, count=3, size=(32, 64)):
    folder.mkdir(exist_ok=True)
    for index in range(count):
        cv2.imwrite(
            str(folder / f"{index}.png"), np.full((*size, 3), 40 * index, np.uint8)
        )
    return str(folder / "*.png")


def test_two_sources_and_packed_source(tmp_path):
    left, right = _frames(tmp_path / "left"), _frames(tmp_path / "right", count=2)
    with StereoVideoStream((left, right)) as stream:
        assert stream.total_frames == 2
        assert len(list(stream)) == 2
    with StereoVideoStream(left, layout="sbs") as stream:
        (view_left, view_right), _ = next(iter(stream))
        assert view_left.shape == view_right.shape == (32, 32, 3)
    with pytest.raises(ValueError, match="layout"):
        StereoVideoStream(left)


def test_process_video(tiny_model, tmp_path):
    left, right = _frames(tmp_path / "left"), _frames(tmp_path / "right")
    pipe = StereoPipeline(tiny_model, StereoProcessor(tiny_model.config), device="cpu")
    output = tmp_path / "out.mp4"
    assert process_video(pipe, (left, right), str(output), temporal_smoothing=0.5) == 3
    assert output.stat().st_size > 0


def test_cli_video(tiny_model, tmp_path, monkeypatch):
    left = _frames(tmp_path / "packed")
    monkeypatch.setattr(cli, "_load_model", lambda args: tiny_model)
    output = tmp_path / "out.avi"
    code = cli.main(
        [
            "--device",
            "cpu",
            "video",
            "--model",
            "raft-stereo",
            "--input",
            left,
            "--layout",
            "tab",
            "--output",
            str(output),
            "--max-frames",
            "1",
        ]
    )
    assert code == 0 and output.exists()
